#!/usr/bin/env python3
"""
app.py — Redrob Candidate Ranker Sandbox (Flask web UI)
Satisfies the "hosted sandbox" requirement from submission_spec.docx §10.5.

Upload a small JSONL sample (≤100 candidates), click Rank, download ranked CSV.
"""

import csv
import io
import json
import os
import sys
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, Response
from flask_cors import CORS

# Add project root to path so we can import rank.py helpers
sys.path.insert(0, str(Path(__file__).parent))
from rank import (
    extract_features, compute_skill_trust_score, compute_composite_score,
    generate_reasoning, build_candidate_text, JD_QUERY,
    REFERENCE_DATE, TOP_FINAL
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# ============================================================================
# HTML TEMPLATE (single-page, functional, no polish needed)
# ============================================================================

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Redrob Candidate Ranker — Sandbox</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #222; }
  h1 { font-size: 1.5em; margin-bottom: 4px; }
  .subtitle { color: #666; margin-bottom: 24px; font-size: 0.9em; }
  .card { border: 1px solid #ddd; border-radius: 6px; padding: 20px; margin-bottom: 20px; }
  label { display: block; font-weight: 600; margin-bottom: 6px; }
  textarea { width: 100%; height: 150px; font-family: monospace; font-size: 0.8em; border: 1px solid #ccc; border-radius: 4px; padding: 8px; box-sizing: border-box; }
  input[type=file] { margin-bottom: 10px; }
  button { background: #0066cc; color: white; border: none; padding: 10px 20px; border-radius: 4px; cursor: pointer; font-size: 1em; }
  button:hover { background: #0055aa; }
  button:disabled { background: #aaa; }
  #status { margin-top: 12px; color: #555; font-size: 0.9em; min-height: 20px; }
  #results { display: none; }
  table { width: 100%; border-collapse: collapse; font-size: 0.82em; }
  th { background: #f0f0f0; text-align: left; padding: 7px 10px; border-bottom: 2px solid #ccc; }
  td { padding: 6px 10px; border-bottom: 1px solid #eee; vertical-align: top; }
  tr:hover td { background: #f9f9f9; }
  .score-cell { font-family: monospace; }
  .reasoning-cell { max-width: 350px; font-size: 0.78em; color: #444; }
  .dl-btn { display: inline-block; margin-top: 12px; background: #28a745; color: white; padding: 8px 16px; border-radius: 4px; text-decoration: none; font-size: 0.9em; }
  .info { background: #f8f9fa; border-left: 3px solid #0066cc; padding: 10px 14px; margin-bottom: 16px; font-size: 0.85em; }
  .warn { color: #c00; font-size: 0.85em; }
</style>
</head>
<body>
<h1>Redrob Intelligent Candidate Ranker</h1>
<p class="subtitle">Sandbox — upload a small JSONL sample (≤100 candidates) to see ranked output.</p>

<div class="info">
  <strong>What this is:</strong> A demo of the ranking pipeline built for the Redrob Hackathon.
  Paste or upload a candidates JSONL (one JSON object per line), click <em>Run Ranking</em>,
  and the pipeline outputs a ranked CSV with reasoning. Same logic as <code>rank.py</code>,
  minus the full-100K TF-IDF pass (unnecessary for ≤100 candidates).
</div>

<div class="card">
  <label for="jsonl-file">Upload candidates JSONL file (≤100 candidates):</label>
  <input type="file" id="jsonl-file" accept=".jsonl,.json,.txt" onchange="fileSelected(this)">
  <br>
  <label for="jsonl-text">Or paste JSONL here:</label>
  <textarea id="jsonl-text" placeholder='{"candidate_id":"CAND_0000001","profile":{...},...}&#10;{"candidate_id":"CAND_0000002",...}'></textarea>
  <br>
  <button id="run-btn" onclick="runRanking()">Run Ranking</button>
  <div id="status"></div>
</div>

<div class="card" id="results">
  <h3 id="results-title">Results</h3>
  <div id="download-row"></div>
  <table id="results-table">
    <thead>
      <tr>
        <th>#</th>
        <th>candidate_id</th>
        <th>score</th>
        <th>title / company</th>
        <th>reasoning</th>
      </tr>
    </thead>
    <tbody id="results-body"></tbody>
  </table>
</div>

<script>
function fileSelected(input) {
  const file = input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => { document.getElementById('jsonl-text').value = e.target.result; };
  reader.readAsText(file);
}

async function runRanking() {
  const text = document.getElementById('jsonl-text').value.trim();
  if (!text) { setStatus('Please upload or paste a JSONL sample first.', true); return; }

  const lines = text.split('\\n').filter(l => l.trim());
  if (lines.length > 100) {
    setStatus(`JSONL has ${lines.length} lines. This sandbox accepts ≤100 candidates.`, true);
    return;
  }
  if (lines.length === 0) { setStatus('No valid JSONL lines found.', true); return; }

  setStatus(`Parsing ${lines.length} candidates...`);
  document.getElementById('run-btn').disabled = true;
  document.getElementById('results').style.display = 'none';

  try {
    const resp = await fetch('/rank', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonl: text })
    });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      setStatus('Error: ' + (data.error || 'Unknown error'), true);
      return;
    }
    renderResults(data.results, data.csv_content, lines.length);
    setStatus(`Ranked ${data.results.length} candidates in ${data.elapsed_ms}ms.`);
  } catch(e) {
    setStatus('Request failed: ' + e.message, true);
  } finally {
    document.getElementById('run-btn').disabled = false;
  }
}

function renderResults(results, csvContent, total) {
  document.getElementById('results-title').textContent =
    `Top ${results.length} of ${total} candidates`;

  const body = document.getElementById('results-body');
  body.innerHTML = '';
  results.forEach(r => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${r.rank}</td>
      <td><code>${r.candidate_id}</code></td>
      <td class="score-cell">${r.score}</td>
      <td>${escHtml(r.title || '')} @ ${escHtml(r.company || '')}</td>
      <td class="reasoning-cell">${escHtml(r.reasoning)}</td>
    `;
    body.appendChild(tr);
  });

  const blob = new Blob([csvContent], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  document.getElementById('download-row').innerHTML =
    `<a class="dl-btn" href="${url}" download="ranked_output.csv">Download CSV</a>`;

  document.getElementById('results').style.display = 'block';
}

function setStatus(msg, isErr) {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className = isErr ? 'warn' : '';
}

function escHtml(s) {
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;');
}
</script>
</body>
</html>
"""


# ============================================================================
# RANKING ENDPOINT
# ============================================================================

def rank_small_sample(candidates: list) -> list:
    """Run the ranking pipeline on a small sample (≤100 candidates)."""
    if not candidates:
        return []

    # Extract features + texts
    records = []
    for cand in candidates:
        cid = cand.get('candidate_id', '')
        if not cid:
            continue
        feat = extract_features(cand)
        feat['skill_trust_score'] = compute_skill_trust_score(cand.get('skills', []))
        text = build_candidate_text(cand)
        records.append((cid, cand, feat, text))

    if not records:
        return []

    # TF-IDF on this small set
    texts = [r[3] for r in records]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        mat = vec.fit_transform(texts)
        jd_vec = vec.transform([JD_QUERY])
        sims = cosine_similarity(jd_vec, mat).flatten()
    except Exception:
        sims = [0.0] * len(records)

    # Score
    scored = []
    for i, (cid, cand, feat, _) in enumerate(records):
        composite = compute_composite_score(feat, tfidf_score=float(sims[i]))
        scored.append((cid, cand, feat, composite))

    scored.sort(key=lambda x: (-x[3], x[0]))

    # Build result rows
    n_out = min(TOP_FINAL, len(scored))
    results = []
    for rank_idx, (cid, cand, feat, score) in enumerate(scored[:n_out], start=1):
        reasoning = generate_reasoning(cand, feat, rank_idx)
        profile = cand.get('profile', {})
        results.append({
            'rank': rank_idx,
            'candidate_id': cid,
            'score': f'{score:.6f}',
            'reasoning': reasoning,
            'title': profile.get('current_title', ''),
            'company': profile.get('current_company', ''),
        })

    return results


# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/rank', methods=['POST'])
def rank_endpoint():
    import time
    t0 = time.time()

    data = request.get_json(force=True)
    if not data or 'jsonl' not in data:
        return jsonify({'error': 'Missing jsonl field'}), 400

    jsonl_text = data['jsonl'].strip()
    lines = [l.strip() for l in jsonl_text.split('\n') if l.strip()]

    if len(lines) > 100:
        return jsonify({'error': f'Too many candidates ({len(lines)}). Limit: 100.'}), 400

    candidates = []
    parse_errors = 0
    for line in lines:
        try:
            cand = json.loads(line)
            candidates.append(cand)
        except json.JSONDecodeError:
            parse_errors += 1

    if not candidates:
        return jsonify({'error': 'No valid JSONL records found.'}), 400

    results = rank_small_sample(candidates)

    # Build CSV
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(['candidate_id', 'rank', 'score', 'reasoning'])
    for r in results:
        writer.writerow([r['candidate_id'], r['rank'], r['score'], r['reasoning']])
    csv_content = csv_buf.getvalue()

    elapsed_ms = int((time.time() - t0) * 1000)

    return jsonify({
        'results': results,
        'csv_content': csv_content,
        'elapsed_ms': elapsed_ms,
        'parse_errors': parse_errors,
        'total_input': len(candidates),
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'reference_date': str(REFERENCE_DATE)})


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Redrob Ranker sandbox on port {port}")
    app.run(host='0.0.0.0', port=port, debug=False)
