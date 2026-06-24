/* ============================================================
   Redrob AI — Candidate Ranker Frontend JS
   ============================================================ */

let _csvData = '';
let _resultsData = [];

// ---- Animate stat counters on load ----
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.counter').forEach(el => {
    const target = parseInt(el.dataset.target, 10);
    let current = 0;
    const step = Math.ceil(target / 60);
    const interval = setInterval(() => {
      current = Math.min(current + step, target);
      el.textContent = current.toLocaleString();
      if (current >= target) clearInterval(interval);
    }, 16);
  });
});

// ---- File upload handlers ----
function fileSelected(input) {
  const file = input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    setUploadLabel(`✓ ${file.name} loaded`);
    runRankingWithData(e.target.result);
  };
  reader.readAsText(file);
}

function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('upload-area').classList.add('drag-over');
}

function handleDrop(e) {
  e.preventDefault();
  document.getElementById('upload-area').classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (!file) return;
  setUploadLabel(`✓ ${file.name} loaded`);
  const reader = new FileReader();
  reader.onload = ev => runRankingWithData(ev.target.result);
  reader.readAsText(file);
}

function setUploadLabel(text) {
  const area = document.getElementById('upload-area');
  const p = area.querySelector('.upload-label');
  if (p) p.textContent = text;
}

// ---- Load pre-computed demo ----
async function loadDemo() {
  setStatus('Loading demo candidates...');
  try {
    const resp = await fetch('/api/demo');
    const data = await resp.json();
    if (data.error) { setStatus('Demo unavailable: ' + data.error, true); return; }
    renderResults(data.results, data.stats, null);
    hideStatus();
  } catch (e) {
    setStatus('Failed to load demo: ' + e.message, true);
  }
}

// ---- Rank uploaded JSONL ----
async function runRankingWithData(jsonlText) {
  const lines = jsonlText.trim().split('\n').filter(l => l.trim());
  if (lines.length > 100) {
    setStatus(`JSONL has ${lines.length} lines. This sandbox accepts ≤100 candidates.`, true);
    return;
  }
  setStatus(`Ranking ${lines.length} candidates...`);
  try {
    const resp = await fetch('/api/rank', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonl: jsonlText }),
    });
    const data = await resp.json();
    if (!resp.ok || data.error) { setStatus('Error: ' + (data.error || 'Unknown error'), true); return; }
    renderResults(data.results, data.stats, data.csv);
    hideStatus();
  } catch (e) {
    setStatus('Request failed: ' + e.message, true);
  }
}

// ---- Render results ----
function renderResults(results, stats, csv) {
  _resultsData = results;
  if (csv) { _csvData = csv; document.getElementById('download-btn').style.display = 'inline-flex'; }

  // Stats row
  const statsEl = document.getElementById('results-stats');
  statsEl.innerHTML = `
    <div class="rs-card"><div class="rs-val">${stats.total_ranked}</div><div class="rs-lbl">Candidates Ranked</div></div>
    <div class="rs-card"><div class="rs-val">${stats.total_input}</div><div class="rs-lbl">Input Candidates</div></div>
    <div class="rs-card"><div class="rs-val" style="color:var(--yellow)">${stats.n_flagged}</div><div class="rs-lbl">Flagged (disqualifiers)</div></div>
    <div class="rs-card"><div class="rs-val" style="color:var(--green)">${stats.elapsed_ms}ms</div><div class="rs-lbl">Ranking Time</div></div>
  `;

  // Table rows
  const tbody = document.getElementById('results-body');
  tbody.innerHTML = '';
  results.forEach(r => {
    const row = buildRow(r);
    tbody.appendChild(row);
  });

  document.getElementById('results-panel').style.display = 'block';
  document.getElementById('results-panel').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function buildRow(r) {
  const tr = document.createElement('tr');
  const score = r.score;
  const pct = r.score_pct;
  const sig = r.signals;
  const flags = r.flags;

  // Rank badge class
  let rankClass = 'rank-rest';
  if (r.rank <= 3) rankClass = 'rank-top3';
  else if (r.rank <= 10) rankClass = 'rank-top10';

  // Score color
  const scoreColor = score >= 0.7 ? 'var(--green)' : score >= 0.5 ? 'var(--blue)' : score >= 0.3 ? 'var(--yellow)' : 'var(--red)';

  // Flags html
  const flagHtml = buildFlagBadges(flags);

  // Signal bars
  const careerPct = Math.min(100, sig.career_fit);
  const behavPct = Math.min(100, sig.behavioral);
  const careerColor = careerPct >= 50 ? 'var(--green)' : careerPct >= 25 ? 'var(--yellow)' : 'var(--red)';
  const behavColor = behavPct >= 60 ? 'var(--green)' : behavPct >= 35 ? 'var(--yellow)' : 'var(--red)';

  tr.innerHTML = `
    <td><span class="rank-badge ${rankClass}">${r.rank}</span></td>
    <td>
      <div class="cand-title">${esc(r.title)}</div>
      <div class="cand-company">${esc(r.company)}</div>
      <div class="cand-location">${esc(r.location || r.country)} · ${r.years_exp}yr</div>
    </td>
    <td>
      <div class="score-wrap">
        <div class="score-num" style="color:${scoreColor}">${pct}%</div>
        <div class="score-bar-bg"><div class="score-bar-fill" style="width:${pct}%;background:${scoreColor}"></div></div>
      </div>
    </td>
    <td>
      <div class="signal-mini">
        <div class="signal-row">
          <span class="signal-label">Career Fit</span>
          <div class="signal-bar-bg"><div class="signal-bar-fill" style="width:${careerPct}%;background:${careerColor}"></div></div>
          <span style="font-size:11px;color:var(--text-muted);font-family:monospace">${sig.career_fit}</span>
        </div>
        <div class="signal-row">
          <span class="signal-label">Applied ML</span>
          <div class="signal-bar-bg"><div class="signal-bar-fill" style="width:${Math.min(100, sig.applied_ml)}%;background:var(--purple)"></div></div>
          <span style="font-size:11px;color:var(--text-muted);font-family:monospace">${sig.applied_ml}</span>
        </div>
        <div class="signal-row">
          <span class="signal-label">Skills Trust</span>
          <div class="signal-bar-bg"><div class="signal-bar-fill" style="width:${sig.skill_trust}%;background:var(--cyan)"></div></div>
          <span style="font-size:11px;color:var(--text-muted);font-family:monospace">${sig.skill_trust}%</span>
        </div>
      </div>
    </td>
    <td>
      <div class="signal-mini">
        <div class="signal-row">
          <span class="signal-label">Behavioral</span>
          <div class="signal-bar-bg"><div class="signal-bar-fill" style="width:${behavPct}%;background:${behavColor}"></div></div>
          <span style="font-size:11px;color:var(--text-muted);font-family:monospace">${sig.behavioral}%</span>
        </div>
        <div class="signal-row">
          <span class="signal-label">Location</span>
          <div class="signal-bar-bg"><div class="signal-bar-fill" style="width:${sig.location}%;background:var(--blue)"></div></div>
          <span style="font-size:11px;color:var(--text-muted);font-family:monospace">${sig.location}%</span>
        </div>
      </div>
    </td>
    <td><div class="flags-cell">${flagHtml || '<span style="font-size:11px;color:var(--green)">✓ None</span>'}</div></td>
    <td><div class="reasoning-text">${esc(r.reasoning)}</div></td>
    <td><button class="btn-detail" onclick="openModal(${r.rank - 1})">Details</button></td>
  `;
  return tr;
}

function buildFlagBadges(flags) {
  const parts = [];
  if (flags.pure_research) parts.push('<span class="flag-pill fp-red">Research</span>');
  if (flags.llm_only)      parts.push('<span class="flag-pill fp-orange">LLM-Only</span>');
  if (flags.arch_drift)    parts.push('<span class="flag-pill fp-yellow">Arch Drift</span>');
  if (flags.domain_mismatch) parts.push('<span class="flag-pill fp-purple">Domain ✗</span>');
  if (flags.all_services)  parts.push('<span class="flag-pill fp-blue">All-Services</span>');
  if (flags.skill_gap)     parts.push('<span class="flag-pill fp-gray">Skill Gap</span>');
  if (flags.honeypot)      parts.push('<span class="flag-pill fp-red">Honeypot⚠</span>');
  return parts.join('');
}

// ---- Modal ----
function openModal(idx) {
  const r = _resultsData[idx];
  if (!r) return;
  document.getElementById('modal-content').innerHTML = buildModalContent(r);
  document.getElementById('modal-overlay').classList.add('open');
}

function closeModal() {
  document.getElementById('modal-overlay').classList.remove('open');
}

document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });

function buildModalContent(r) {
  const sig = r.signals;
  const flags = r.flags;
  const flagHtml = buildFlagBadges(flags);

  const breakdowns = [
    { label: 'Career Narrative Fit', val: sig.career_fit, max: 100, color: 'var(--blue)', suffix: '/100', desc: 'ML/retrieval keywords in career descriptions (not skills list)' },
    { label: 'Applied ML Signal', val: sig.applied_ml, max: 100, color: 'var(--purple)', suffix: '/100', desc: 'Density of retrieval/ranking/embedding keywords in descriptions' },
    { label: 'Skill Credibility', val: sig.skill_trust, max: 100, color: 'var(--cyan)', suffix: '%', desc: 'Trust-weighted skills (proficiency × duration × endorsements)' },
    { label: 'Experience Quality', val: sig.experience, max: 100, color: 'var(--green)', suffix: '/100', desc: 'Years fit (5–9yr ideal), decays outside range' },
    { label: 'Behavioral Availability', val: sig.behavioral, max: 100, color: '#22d3ee', suffix: '%', desc: 'Recency decay + recruiter response + interview completion' },
    { label: 'Location Match', val: sig.location, max: 100, color: 'var(--yellow)', suffix: '%', desc: 'India/Pune/Noida preferred; outside-India not zeroed' },
    { label: 'Semantic Match (TF-IDF)', val: sig.tfidf, max: 100, color: '#f97316', suffix: '%', desc: 'Cosine similarity to JD query on career text only' },
    { label: 'Product Company Ratio', val: sig.product_ratio, max: 100, color: '#10b981', suffix: '%', desc: 'Fraction of career at product vs services companies' },
  ];

  const bHtml = breakdowns.map(b => `
    <div class="breakdown-item">
      <div class="bi-label">${b.label}</div>
      <div class="bi-row">
        <span class="bi-val" style="color:${b.color}">${b.val}${b.suffix}</span>
        <div class="bi-bar-bg"><div class="bi-bar-fill" style="width:${Math.min(100, b.val)}%;background:${b.color}"></div></div>
      </div>
      <div style="font-size:11px;color:var(--text-muted);margin-top:6px">${b.desc}</div>
    </div>
  `).join('');

  const metaItems = [
    `Last active: ${sig.last_active_days} days ago`,
    `Notice period: ${sig.notice_days} days`,
    `Retrieval keyword hits: ${sig.retrieval_hits}`,
    `ML keyword hits: ${sig.ml_hits}`,
    `GitHub activity score: ${sig.github > 0 ? sig.github + '/100' : 'Not linked'}`,
  ];

  return `
    <div class="modal-rank">Rank #${r.rank} · ${r.candidate_id}</div>
    <div class="modal-name">${esc(r.title)}</div>
    <div class="modal-company">${esc(r.company)} · ${esc(r.location || r.country)} · ${r.years_exp}yr experience</div>

    <div class="modal-section">
      <div class="modal-section-title">Score Breakdown</div>
      <div class="breakdown-grid">${bHtml}</div>
    </div>

    <div class="modal-section">
      <div class="modal-section-title">Disqualifier Flags</div>
      <div class="flag-list">${flagHtml || '<span style="color:var(--green);font-size:13px">✓ No disqualifier flags active</span>'}</div>
    </div>

    <div class="modal-section">
      <div class="modal-section-title">Candidate-Specific Signals</div>
      <div style="display:flex;flex-wrap:wrap;gap:8px">
        ${metaItems.map(m => `<span style="font-size:12px;color:var(--text-sub);background:rgba(255,255,255,0.04);border:1px solid var(--border);padding:4px 10px;border-radius:6px">${m}</span>`).join('')}
      </div>
    </div>

    <div class="modal-section">
      <div class="modal-section-title">Reasoning</div>
      <div class="modal-reasoning">${esc(r.reasoning)}</div>
    </div>

    <div class="modal-section">
      <div class="modal-section-title">Composite Score Formula</div>
      <div class="formula-box">
score = (career_fit×0.45 + applied_ml×0.12 + skills×0.07 + tfidf×0.06
       + experience×0.05 + education×0.02 + behavioral×0.14
       + location×0.04 + ext_validation×0.03 + product_ratio×0.02)
     × disqualifier_multipliers × consistency_multiplier

Final score: ${r.score}  (${r.score_pct}%)
      </div>
    </div>
  `;
}

// ---- Download CSV ----
function downloadCSV() {
  if (!_csvData) return;
  const blob = new Blob([_csvData], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'ranked_candidates.csv';
  a.click();
}

// ---- Status helpers ----
function setStatus(msg, isErr) {
  const bar = document.getElementById('status-bar');
  const text = document.getElementById('status-text');
  bar.style.display = 'block';
  text.textContent = msg;
  if (isErr) {
    text.style.color = 'var(--red)';
    document.querySelector('.status-spinner').style.display = 'none';
  } else {
    text.style.color = 'var(--text-sub)';
    document.querySelector('.status-spinner').style.display = 'block';
  }
}

function hideStatus() {
  document.getElementById('status-bar').style.display = 'none';
}

// ---- Escape HTML ----
function esc(s) {
  return String(s || '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
