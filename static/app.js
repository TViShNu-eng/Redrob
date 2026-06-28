/* Redrob AI — Candidate Ranker — app.js */

'use strict';

let _csv  = '';
let _rows = [];

// ── Theme ─────────────────────────────────────────────────────────
(function initTheme() {
  const saved = localStorage.getItem('redrob-theme') || 'dark';
  applyTheme(saved, false);
})();

function applyTheme(t, save) {
  document.documentElement.setAttribute('data-theme', t);
  const icon = document.getElementById('theme-icon');
  if (icon) icon.textContent = t === 'dark' ? '☀️' : '🌙';
  if (save) localStorage.setItem('redrob-theme', t);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme');
  applyTheme(cur === 'dark' ? 'light' : 'dark', true);
}

// ── Counter animation ─────────────────────────────────────────────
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

  const ta = document.getElementById('jsonl-paste');
  if (ta) ta.addEventListener('input', updatePasteHint);
});

// ── Tab switching ─────────────────────────────────────────────────
function switchTab(name) {
  ['paste', 'file'].forEach(t => {
    document.getElementById('tab-' + t).classList.toggle('active', t === name);
    document.getElementById('content-' + t).classList.toggle('hidden', t !== name);
  });
}

// ── Paste hint ────────────────────────────────────────────────────
function updatePasteHint() {
  const ta = document.getElementById('jsonl-paste');
  const hint = document.getElementById('paste-hint');
  if (!ta || !hint) return;
  const lines = ta.value.trim() ? ta.value.trim().split('\n').filter(l => l.trim()).length : 0;
  hint.textContent = lines ? `${lines} line${lines !== 1 ? 's' : ''} detected` : '0 lines detected';
  hint.style.color = lines > 100 ? 'var(--red)' : 'var(--text-3)';
}

// ── Run from paste ────────────────────────────────────────────────
function runFromPaste() {
  const ta = document.getElementById('jsonl-paste');
  if (!ta || !ta.value.trim()) {
    showStatus('Please paste JSONL data first.', true); return;
  }
  runRank(ta.value.trim());
}

// ── File upload ───────────────────────────────────────────────────
function fileSelected(input) {
  const f = input.files[0];
  if (!f) return;
  document.getElementById('upload-text').textContent = '✓ ' + f.name;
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
  document.getElementById('upload-text').textContent = '✓ ' + f.name;
  const reader = new FileReader();
  reader.onload = ev => runRank(ev.target.result);
  reader.readAsText(f);
}

// ── Demo ──────────────────────────────────────────────────────────
async function loadDemo() {
  showStatus('Loading 50 sample candidates...');
  try {
    const r = await fetch('/api/demo');
    const d = await r.json();
    if (d.error) { showStatus(d.error, true); return; }
    render(d.results, d.stats, null, 'Demo — 50 sample candidates');
    hideStatus();
  } catch (e) {
    showStatus('Failed: ' + e.message, true);
  }
}

// ── Upload & rank ─────────────────────────────────────────────────
async function runRank(jsonlText) {
  const lines = jsonlText.trim().split('\n').filter(l => l.trim());
  if (!lines.length) { showStatus('No valid lines found.', true); return; }
  if (lines.length > 100) {
    showStatus(`${lines.length} candidates — sandbox limit is 100.`, true); return;
  }
  showStatus(`Ranking ${lines.length} candidate${lines.length !== 1 ? 's' : ''}...`);
  try {
    const r = await fetch('/api/rank', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonl: jsonlText }),
    });
    const d = await r.json();
    if (!r.ok || d.error) { showStatus('Error: ' + (d.error || 'Unknown'), true); return; }
    render(d.results, d.stats, d.csv, `Uploaded — ${lines.length} candidates`);
    hideStatus();
  } catch (e) { showStatus('Request failed: ' + e.message, true); }
}

// ── Render results ────────────────────────────────────────────────
function render(results, stats, csv, sourceLabel) {
  _rows = results;
  _csv  = csv || '';

  const showDl = !!csv;
  document.getElementById('dl-btn').style.display   = showDl ? 'inline-flex' : 'none';
  document.getElementById('dl-btn-2').style.display = showDl ? 'inline-flex' : 'none';

  document.getElementById('results-title').textContent =
    `Top ${results.length} candidates`;
  document.getElementById('results-meta').textContent =
    `${sourceLabel || ''} · ${stats.elapsed_ms}ms · ${stats.n_flagged} flagged`;

  // Clear search
  const si = document.getElementById('search-input');
  if (si) si.value = '';

  // Stats strip
  document.getElementById('stats-strip').innerHTML = `
    <div class="ss-card"><div class="ss-val">${results.length}</div><div class="ss-lbl">Ranked</div></div>
    <div class="ss-card"><div class="ss-val">${stats.total_input}</div><div class="ss-lbl">Input</div></div>
    <div class="ss-card"><div class="ss-val" style="color:var(--yellow)">${stats.n_flagged}</div><div class="ss-lbl">Flagged</div></div>
    <div class="ss-card"><div class="ss-val" style="color:var(--green)">${stats.elapsed_ms}ms</div><div class="ss-lbl">Time</div></div>
    <div class="ss-card"><div class="ss-val">${stats.score_max}</div><div class="ss-lbl">Best score</div></div>
    <div class="ss-card"><div class="ss-val">${stats.score_min}</div><div class="ss-lbl">Last score</div></div>
  `;

  // Score distribution chart
  renderChart(results);

  // Table
  const tbody = document.getElementById('results-tbody');
  tbody.innerHTML = '';
  results.forEach((r, i) => tbody.appendChild(makeRow(r, i)));

  const sec = document.getElementById('results-section');
  sec.style.display = 'block';
  sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ── Score distribution chart ──────────────────────────────────────
function renderChart(results) {
  const wrap = document.getElementById('score-chart-wrap');
  const container = document.getElementById('chart-bars');
  if (!wrap || !container || !results.length) return;

  // Buckets: 0-10%, 10-20%, ..., 90-100%
  const buckets = Array(10).fill(0);
  results.forEach(r => {
    const idx = Math.min(9, Math.floor(r.score_pct / 10));
    buckets[idx]++;
  });

  const maxCount = Math.max(...buckets, 1);

  const colors = [
    '#ef4444','#f97316','#eab308','#eab308','#3b82f6',
    '#3b82f6','#22c55e','#22c55e','#22c55e','#22c55e'
  ];

  container.innerHTML = buckets.map((count, i) => {
    const pct   = Math.round((count / maxCount) * 100);
    const label = (i * 10) + '–' + (i * 10 + 10) + '%';
    return `
      <div class="chart-col">
        <div class="chart-count">${count || ''}</div>
        <div class="chart-bar-track">
          <div class="chart-bar" style="height:${pct}%;background:${colors[i]};opacity:${count ? 0.8 : 0.15}"></div>
        </div>
        <div class="chart-label">${label}</div>
      </div>
    `;
  }).join('');

  wrap.style.display = 'block';
}

// ── Table row ─────────────────────────────────────────────────────
function makeRow(r, idx) {
  const tr = document.createElement('tr');
  tr.dataset.idx = idx;
  tr.dataset.searchText = [
    r.candidate_id, r.title, r.company, r.location, r.country, r.reasoning
  ].join(' ').toLowerCase();

  const s = r.signals, f = r.flags;
  const rb = r.rank <= 3 ? 'rb-gold' : r.rank <= 10 ? 'rb-silver' : 'rb-rest';
  const sc = r.score >= 0.65 ? 'var(--green)' :
             r.score >= 0.45 ? 'var(--blue)'  :
             r.score >= 0.25 ? 'var(--yellow)': 'var(--text-3)';

  tr.innerHTML = `
    <td><span class="rank-badge ${rb}">${r.rank}</span></td>
    <td>
      <div class="c-id">${esc(r.candidate_id)}</div>
      <div class="c-name">${esc(r.title)}</div>
      <div class="c-co">${esc(r.company)}</div>
      <div class="c-loc">${esc(r.location || r.country)}${r.years_exp ? ' · ' + r.years_exp + 'yr' : ''}</div>
    </td>
    <td class="score-cell">
      <div class="score-val" style="color:${sc}">${r.score_pct}%</div>
      <div class="score-bar"><div class="score-fill" style="width:${r.score_pct}%;background:${sc}"></div></div>
    </td>
    <td>
      <div class="sig-row">
        <span class="sig-lbl">Career</span>
        <div class="sig-bar"><div class="sig-fill" style="width:${Math.min(100,s.career_fit)}%;background:#3b82f6"></div></div>
        <span class="sig-val">${s.career_fit}</span>
      </div>
      <div class="sig-row">
        <span class="sig-lbl">Applied ML</span>
        <div class="sig-bar"><div class="sig-fill" style="width:${Math.min(100,s.applied_ml)}%;background:#a855f7"></div></div>
        <span class="sig-val">${s.applied_ml}</span>
      </div>
      <div class="sig-row">
        <span class="sig-lbl">Skill trust</span>
        <div class="sig-bar"><div class="sig-fill" style="width:${s.skill_trust}%;background:#06b6d4"></div></div>
        <span class="sig-val">${s.skill_trust}%</span>
      </div>
    </td>
    <td>
      <div class="sig-row">
        <span class="sig-lbl">Behavioral</span>
        <div class="sig-bar"><div class="sig-fill" style="width:${Math.min(100,s.behavioral)}%;background:#22c55e"></div></div>
        <span class="sig-val">${s.behavioral}%</span>
      </div>
      <div class="sig-row">
        <span class="sig-lbl">Location</span>
        <div class="sig-bar"><div class="sig-fill" style="width:${Math.min(100,s.location)}%;background:#eab308"></div></div>
        <span class="sig-val">${s.location}%</span>
      </div>
    </td>
    <td>${buildFlags(f) || '<span class="fc-ok">✓ none</span>'}</td>
    <td><div class="reasoning-cell">${esc(r.reasoning)}</div></td>
    <td><button class="btn-detail" onclick="openModal(${idx})">Details</button></td>
  `;
  return tr;
}

// ── Flag chips ────────────────────────────────────────────────────
function buildFlags(f) {
  const chips = [];
  if (f.pure_research)   chips.push('<span class="fc fc-red">Research</span>');
  if (f.llm_only)        chips.push('<span class="fc fc-orange">LLM-only</span>');
  if (f.arch_drift)      chips.push('<span class="fc fc-yellow">Arch drift</span>');
  if (f.domain_mismatch) chips.push('<span class="fc fc-purple">Domain ✗</span>');
  if (f.all_services)    chips.push('<span class="fc fc-blue">Services</span>');
  if (f.skill_gap)       chips.push('<span class="fc fc-yellow">Skill gap</span>');
  if (f.honeypot)        chips.push('<span class="fc fc-red">Honeypot!</span>');
  return chips.length ? '<div class="flag-wrap">' + chips.join('') + '</div>' : '';
}

// ── Candidate search ──────────────────────────────────────────────
function filterResults(query) {
  const q = query.toLowerCase().trim();
  const rows = document.querySelectorAll('#results-tbody tr');
  let visible = 0;
  rows.forEach(tr => {
    const match = !q || (tr.dataset.searchText || '').includes(q);
    tr.classList.toggle('filtered-out', !match);
    if (match) visible++;
  });
  const noRes = document.getElementById('no-results');
  if (noRes) noRes.style.display = visible === 0 ? 'flex' : 'none';
}

// ── Modal ─────────────────────────────────────────────────────────
function openModal(idx) {
  const r = _rows[idx];
  if (!r) return;
  document.getElementById('modal-body').innerHTML = buildModal(r);
  document.getElementById('overlay').classList.add('open');
  document.body.style.overflow = 'hidden';
}

function closeModal() {
  document.getElementById('overlay').classList.remove('open');
  document.body.style.overflow = '';
}

document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });

function buildModal(r) {
  const s = r.signals, f = r.flags;
  const bks = [
    { label: 'Career Narrative Fit',   val: s.career_fit,    color: '#3b82f6', suffix: '/100', note: 'Keyword density in career descriptions (not skills list)' },
    { label: 'Applied ML Signal',      val: s.applied_ml,    color: '#a855f7', suffix: '/100', note: 'Retrieval / embedding / search hits in work history' },
    { label: 'Skill Credibility',      val: s.skill_trust,   color: '#06b6d4', suffix: '%',    note: 'Trust-weighted: proficiency × duration × endorsements' },
    { label: 'Experience Quality',     val: s.experience,    color: '#22c55e', suffix: '/100', note: '5–9yr ideal, decays outside range' },
    { label: 'Behavioral Avail.',      val: s.behavioral,    color: '#22c55e', suffix: '%',    note: 'Recency decay (60d half-life) + response + completion' },
    { label: 'Location Match',         val: s.location,      color: '#eab308', suffix: '%',    note: 'India / Pune / Noida preferred; soft adjustment' },
    { label: 'TF-IDF Semantic',        val: s.tfidf,         color: '#f97316', suffix: '%',    note: 'Cosine similarity to JD query on career text only' },
    { label: 'Product Co. Ratio',      val: s.product_ratio, color: '#3b82f6', suffix: '%',    note: 'Fraction of career at product vs services companies' },
  ];

  const bkHtml = bks.map(b => `
    <div class="bk-card">
      <div class="bk-lbl">${b.label}</div>
      <div class="bk-row">
        <span class="bk-val" style="color:${b.color}">${b.val}${b.suffix}</span>
        <div class="bk-track"><div class="bk-fill" style="width:${Math.min(100,b.val)}%;background:${b.color}"></div></div>
      </div>
      <div class="bk-note">${b.note}</div>
    </div>
  `).join('');

  const flagHtml = buildFlags(f) ||
    '<span style="color:var(--green);font-size:12px">✓ No disqualifier flags active</span>';

  const meta = [
    `Last active: ${s.last_active_days}d ago`,
    `Notice: ${s.notice_days}d`,
    `Retrieval hits: ${s.retrieval_hits}`,
    `ML hits: ${s.ml_hits}`,
    `GitHub: ${s.github > 0 ? s.github + '/100' : 'N/A'}`,
  ];

  return `
    <div class="modal-rank-tag">
      Rank #${r.rank}
      <span class="modal-id">${esc(r.candidate_id)}</span>
    </div>
    <div class="modal-title">${esc(r.title)}</div>
    <div class="modal-sub">${esc(r.company)} · ${esc(r.location || r.country)} · ${r.years_exp}yr</div>

    <div class="modal-section">
      <div class="modal-section-label">Score Breakdown</div>
      <div class="bk-grid">${bkHtml}</div>
    </div>

    <div class="modal-section">
      <div class="modal-section-label">Disqualifier Flags</div>
      ${flagHtml}
    </div>

    <div class="modal-section">
      <div class="modal-section-label">Candidate Signals</div>
      <div class="modal-meta">${meta.map(m => `<span class="meta-chip">${m}</span>`).join('')}</div>
    </div>

    <div class="modal-section">
      <div class="modal-section-label">Reasoning</div>
      <div class="modal-reasoning">${esc(r.reasoning)}</div>
    </div>

    <div class="modal-section">
      <div class="modal-section-label">Formula</div>
      <pre class="formula-block">score = (career×0.45 + applied_ml×0.12 + skills×0.07 + tfidf×0.06
       + experience×0.05 + education×0.02 + behavioral×0.14
       + location×0.04 + ext_validation×0.03 + product_ratio×0.02)
     × disqualifier_multipliers

Result: ${r.score} (${r.score_pct}%)</pre>
    </div>
  `;
}

// ── CSV download ──────────────────────────────────────────────────
function downloadCSV() {
  if (!_csv) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([_csv], { type: 'text/csv' }));
  a.download = 'ranked_candidates.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

// ── Status ────────────────────────────────────────────────────────
function showStatus(msg, isErr = false) {
  const bar = document.getElementById('status-bar');
  const msgEl = document.getElementById('status-msg');
  const spin  = document.getElementById('spinner');
  bar.classList.toggle('err', isErr);
  bar.classList.add('visible');
  msgEl.textContent = msg;
  spin.style.display = isErr ? 'none' : 'block';
}

function hideStatus() {
  document.getElementById('status-bar').classList.remove('visible', 'err');
}

// ── HTML escape ───────────────────────────────────────────────────
function esc(s) {
  return String(s || '')
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
