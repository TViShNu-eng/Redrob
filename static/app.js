/* Redrob AI — Candidate Ranker frontend */

let _csv = '';
let _rows = [];

// ── Animate counters ────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.counter').forEach(el => {
    const target = parseInt(el.dataset.target, 10);
    let n = 0;
    const step = Math.ceil(target / 55);
    const id = setInterval(() => {
      n = Math.min(n + step, target);
      el.textContent = n.toLocaleString();
      if (n >= target) clearInterval(id);
    }, 16);
  });
});

// ── File upload ─────────────────────────────────────────────────
function fileSelected(input) {
  const f = input.files[0];
  if (!f) return;
  setUploadLabel(`✓ ${f.name}`);
  const reader = new FileReader();
  reader.onload = e => runRank(e.target.result);
  reader.readAsText(f);
}
function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('upload-zone').classList.add('drag-over');
}
function handleDrop(e) {
  e.preventDefault();
  document.getElementById('upload-zone').classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (!f) return;
  setUploadLabel(`✓ ${f.name}`);
  const r = new FileReader();
  r.onload = ev => runRank(ev.target.result);
  r.readAsText(f);
}
function setUploadLabel(txt) {
  const el = document.querySelector('#upload-zone .upload-text');
  if (el) el.textContent = txt;
}

// ── Demo ────────────────────────────────────────────────────────
async function loadDemo() {
  showStatus('Loading 50 sample candidates...');
  try {
    const r = await fetch('/api/demo');
    const d = await r.json();
    if (d.error) { showStatus(d.error, true); return; }
    render(d.results, d.stats, null);
    hideStatus();
  } catch (e) { showStatus('Failed: ' + e.message, true); }
}

// ── Upload & rank ───────────────────────────────────────────────
async function runRank(jsonlText) {
  const lines = jsonlText.trim().split('\n').filter(l => l.trim());
  if (lines.length > 100) {
    showStatus(`${lines.length} candidates found — sandbox limit is 100.`, true); return;
  }
  showStatus(`Ranking ${lines.length} candidates...`);
  try {
    const r = await fetch('/api/rank', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonl: jsonlText }),
    });
    const d = await r.json();
    if (!r.ok || d.error) { showStatus('Error: ' + (d.error || 'Unknown'), true); return; }
    render(d.results, d.stats, d.csv);
    hideStatus();
  } catch (e) { showStatus('Request failed: ' + e.message, true); }
}

// ── Render results ──────────────────────────────────────────────
function render(results, stats, csv) {
  _rows = results;
  if (csv) {
    _csv = csv;
    document.getElementById('dl-btn').style.display = 'inline-flex';
    document.getElementById('dl-btn-2').style.display = 'inline-flex';
  }

  // Header
  document.getElementById('results-title').textContent =
    `Top ${results.length} candidates`;
  document.getElementById('results-meta').textContent =
    `From ${stats.total_input} input · ${stats.elapsed_ms}ms · ${stats.n_flagged} flagged`;

  // Mini stats
  document.getElementById('mini-stats').innerHTML = `
    <div class="ms"><div class="ms-n">${results.length}</div><div class="ms-l">Ranked</div></div>
    <div class="ms"><div class="ms-n">${stats.total_input}</div><div class="ms-l">Input</div></div>
    <div class="ms"><div class="ms-n" style="color:var(--yellow)">${stats.n_flagged}</div><div class="ms-l">Flagged</div></div>
    <div class="ms"><div class="ms-n" style="color:var(--green)">${stats.elapsed_ms}ms</div><div class="ms-l">Time</div></div>
    <div class="ms"><div class="ms-n">${stats.score_max}</div><div class="ms-l">Best score</div></div>
    <div class="ms"><div class="ms-n">${stats.score_min}</div><div class="ms-l">Last score</div></div>
  `;

  // Table
  const tbody = document.getElementById('tbl-body');
  tbody.innerHTML = '';
  results.forEach((r, i) => tbody.appendChild(makeRow(r, i)));

  document.getElementById('results-wrap').style.display = 'block';
  document.getElementById('results-wrap').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function makeRow(r, idx) {
  const tr = document.createElement('tr');
  const s = r.signals, f = r.flags;

  const rankCls = r.rank <= 3 ? 'rb-gold' : r.rank <= 10 ? 'rb-silver' : 'rb-rest';
  const scoreColor = r.score >= 0.65 ? 'var(--green)' : r.score >= 0.45 ? 'var(--blue)' : r.score >= 0.25 ? 'var(--yellow)' : 'var(--text-3)';

  const careerPct = Math.min(100, s.career_fit);
  const mlPct     = Math.min(100, s.applied_ml);
  const behavPct  = Math.min(100, s.behavioral);
  const locPct    = Math.min(100, s.location);

  const flagHtml = buildFlags(f);

  tr.innerHTML = `
    <td><span class="rank-b ${rankCls}">${r.rank}</span></td>
    <td>
      <div class="c-title">${esc(r.title)}</div>
      <div class="c-co">${esc(r.company)}</div>
      <div class="c-loc">${esc(r.location || r.country)}${r.years_exp ? ' · ' + r.years_exp + 'yr' : ''}</div>
    </td>
    <td class="score-cell">
      <div class="score-n" style="color:${scoreColor}">${r.score_pct}%</div>
      <div class="sbar"><div class="sbar-f" style="width:${r.score_pct}%;background:${scoreColor}"></div></div>
    </td>
    <td>
      <div class="sig-row">
        <span class="sig-lbl">Career</span>
        <div class="sig-bar"><div class="sig-bar-f" style="width:${careerPct}%;background:var(--blue)"></div></div>
        <span class="sig-val">${s.career_fit}</span>
      </div>
      <div class="sig-row">
        <span class="sig-lbl">Applied ML</span>
        <div class="sig-bar"><div class="sig-bar-f" style="width:${mlPct}%;background:var(--purple)"></div></div>
        <span class="sig-val">${s.applied_ml}</span>
      </div>
      <div class="sig-row">
        <span class="sig-lbl">Skill trust</span>
        <div class="sig-bar"><div class="sig-bar-f" style="width:${s.skill_trust}%;background:var(--cyan)"></div></div>
        <span class="sig-val">${s.skill_trust}%</span>
      </div>
    </td>
    <td>
      <div class="sig-row">
        <span class="sig-lbl">Behavioral</span>
        <div class="sig-bar"><div class="sig-bar-f" style="width:${behavPct}%;background:var(--green)"></div></div>
        <span class="sig-val">${s.behavioral}%</span>
      </div>
      <div class="sig-row">
        <span class="sig-lbl">Location</span>
        <div class="sig-bar"><div class="sig-bar-f" style="width:${locPct}%;background:var(--yellow)"></div></div>
        <span class="sig-val">${s.location}%</span>
      </div>
    </td>
    <td>${flagHtml || '<span class="fc-ok">✓ none</span>'}</td>
    <td><div class="reasoning-cell">${esc(r.reasoning)}</div></td>
    <td><button class="btn-detail" onclick="openModal(${idx})">Details</button></td>
  `;
  return tr;
}

function buildFlags(f) {
  const parts = [];
  if (f.pure_research)    parts.push('<span class="fc fc-r">Research</span>');
  if (f.llm_only)         parts.push('<span class="fc fc-o">LLM-only</span>');
  if (f.arch_drift)       parts.push('<span class="fc fc-y">Arch drift</span>');
  if (f.domain_mismatch)  parts.push('<span class="fc fc-p">Domain ✗</span>');
  if (f.all_services)     parts.push('<span class="fc fc-b">Services</span>');
  if (f.skill_gap)        parts.push('<span class="fc fc-y">Skill gap</span>');
  if (f.honeypot)         parts.push('<span class="fc fc-r">Honeypot!</span>');
  return '<div class="flag-chips">' + parts.join('') + '</div>';
}

// ── Modal ───────────────────────────────────────────────────────
function openModal(idx) {
  const r = _rows[idx];
  if (!r) return;
  document.getElementById('modal-body').innerHTML = buildModal(r);
  document.getElementById('overlay').classList.add('open');
}
function closeModal() {
  document.getElementById('overlay').classList.remove('open');
}
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });

function buildModal(r) {
  const s = r.signals, f = r.flags;

  const bks = [
    { label: 'Career Narrative Fit',  val: s.career_fit,    max: 100, color: 'var(--blue)',   suffix: '/100', note: 'Keyword density in career descriptions (not skills list)' },
    { label: 'Applied ML Signal',     val: s.applied_ml,    max: 100, color: 'var(--purple)', suffix: '/100', note: 'Retrieval / embedding / search hits in work history' },
    { label: 'Skill Credibility',     val: s.skill_trust,   max: 100, color: 'var(--cyan)',   suffix: '%',    note: 'Trust-weighted: proficiency × duration × endorsements' },
    { label: 'Experience Quality',    val: s.experience,    max: 100, color: 'var(--green)',  suffix: '/100', note: '5–9yr ideal, decays outside range' },
    { label: 'Behavioral Availability',val: s.behavioral,  max: 100, color: 'var(--green)',  suffix: '%',    note: 'Recency decay (60d half-life) + response + completion' },
    { label: 'Location Match',        val: s.location,      max: 100, color: 'var(--yellow)', suffix: '%',    note: 'India / Pune / Noida preferred; not zeroed outside' },
    { label: 'TF-IDF Semantic',       val: s.tfidf,         max: 100, color: 'var(--orange)', suffix: '%',    note: 'Cosine similarity to JD query on career text only' },
    { label: 'Product Company Ratio', val: s.product_ratio, max: 100, color: 'var(--blue)',   suffix: '%',    note: 'Fraction of career at product vs services companies' },
  ];

  const bkHtml = bks.map(b => `
    <div class="bk-item">
      <div class="bk-label">${b.label}</div>
      <div class="bk-row">
        <span class="bk-n" style="color:${b.color}">${b.val}${b.suffix}</span>
        <div class="bk-bar"><div class="bk-bar-f" style="width:${Math.min(100,b.val)}%;background:${b.color}"></div></div>
      </div>
      <div class="bk-note">${b.note}</div>
    </div>
  `).join('');

  const flagHtml = buildFlags(f) || '<span style="color:var(--green);font-size:12px">✓ No disqualifier flags active</span>';

  const meta = [
    `Last active: ${s.last_active_days}d ago`,
    `Notice: ${s.notice_days}d`,
    `Retrieval hits: ${s.retrieval_hits}`,
    `ML hits: ${s.ml_hits}`,
    `GitHub: ${s.github > 0 ? s.github + '/100' : 'N/A'}`,
  ];

  return `
    <div class="modal-rank">Rank #${r.rank} · ${r.candidate_id}</div>
    <div class="modal-title">${esc(r.title)}</div>
    <div class="modal-co">${esc(r.company)} · ${esc(r.location || r.country)} · ${r.years_exp}yr</div>

    <div class="modal-sec">
      <div class="modal-sec-label">Score Breakdown</div>
      <div class="bk-grid">${bkHtml}</div>
    </div>

    <div class="modal-sec">
      <div class="modal-sec-label">Disqualifier Flags</div>
      ${flagHtml}
    </div>

    <div class="modal-sec">
      <div class="modal-sec-label">Candidate Signals</div>
      <div class="modal-meta-list">${meta.map(m => `<span class="mm">${m}</span>`).join('')}</div>
    </div>

    <div class="modal-sec">
      <div class="modal-sec-label">Reasoning</div>
      <div class="modal-reasoning">${esc(r.reasoning)}</div>
    </div>

    <div class="modal-sec">
      <div class="modal-sec-label">Formula</div>
      <pre class="formula">score = (career×0.45 + applied_ml×0.12 + skills×0.07 + tfidf×0.06
       + experience×0.05 + education×0.02 + behavioral×0.14
       + location×0.04 + ext_validation×0.03 + product_ratio×0.02)
     × disqualifier_multipliers

Result: ${r.score} (${r.score_pct}%)</pre>
    </div>
  `;
}

// ── CSV download ────────────────────────────────────────────────
function downloadCSV() {
  if (!_csv) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([_csv], { type: 'text/csv' }));
  a.download = 'ranked_candidates.csv';
  a.click();
}

// ── Status helpers ──────────────────────────────────────────────
function showStatus(msg, isErr = false) {
  const bar = document.getElementById('status-bar');
  const msgEl = document.getElementById('status-msg');
  const spinner = document.getElementById('spinner');
  bar.classList.add('visible');
  msgEl.textContent = msg;
  msgEl.className = 'status-msg' + (isErr ? ' err' : '');
  spinner.style.display = isErr ? 'none' : 'block';
}
function hideStatus() {
  document.getElementById('status-bar').classList.remove('visible');
}

// ── Escape HTML ─────────────────────────────────────────────────
function esc(s) {
  return String(s || '')
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
