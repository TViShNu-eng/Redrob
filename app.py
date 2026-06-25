#!/usr/bin/env python3
"""
app.py — Redrob Intelligent Candidate Ranker  (Professional Demo UI)
Track 1 — India Runs Hackathon by Redrob AI

Sandbox endpoint required by submission_spec.docx §10.5.
Upload ≤100 candidate JSONL → ranked CSV + score breakdown.
"""

import csv
import io
import json
import os
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from flask_cors import CORS

sys.path.insert(0, str(Path(__file__).parent))
from rank import (
    extract_features, compute_skill_trust_score, compute_composite_score,
    generate_reasoning, build_candidate_text, JD_QUERY,
    REFERENCE_DATE, TOP_FINAL, RETRIEVAL_RANKING_KEYWORDS, GENERAL_ML_KEYWORDS,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Pre-load sample demo candidates at startup
# ---------------------------------------------------------------------------
_demo_results_cache = None
_demo_stats_cache = None

SAMPLE_PATH = Path(__file__).parent / "India_runs_data_and_ai_challenge" / "sample_candidates.json"


def _load_demo():
    global _demo_results_cache, _demo_stats_cache
    if not SAMPLE_PATH.exists():
        return
    try:
        with open(SAMPLE_PATH) as f:
            candidates = json.load(f)
        results, stats = _rank_small(candidates)
        _demo_results_cache = results
        _demo_stats_cache = stats
        print(f"[Startup] Pre-ranked {len(candidates)} demo candidates → {len(results)} results")
    except Exception as e:
        print(f"[Startup] Demo pre-load failed: {e}")


# ---------------------------------------------------------------------------
# Core ranking helper
# ---------------------------------------------------------------------------

def _rank_small(candidates: list):
    """Rank ≤100 candidates. Returns (results_list, stats_dict)."""
    t0 = time.time()
    if not candidates:
        return [], {}

    records = []
    for cand in candidates:
        cid = cand.get("candidate_id", "")
        if not cid:
            continue
        feat = extract_features(cand)
        feat["skill_trust_score"] = compute_skill_trust_score(cand.get("skills", []))
        text = build_candidate_text(cand)
        records.append((cid, cand, feat, text))

    if not records:
        return [], {}

    texts = [r[3] for r in records]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        mat = vec.fit_transform(texts)
        jd_vec = vec.transform([JD_QUERY])
        sims = cosine_similarity(jd_vec, mat).flatten()
    except Exception:
        sims = [0.0] * len(records)

    scored = []
    for i, (cid, cand, feat, _) in enumerate(records):
        tfidf_s = float(sims[i])
        composite = compute_composite_score(feat, tfidf_score=tfidf_s)
        scored.append((cid, cand, feat, composite, tfidf_s))

    scored.sort(key=lambda x: (-x[3], x[0]))

    n_out = min(TOP_FINAL, len(scored))
    results = []
    for rank_idx, (cid, cand, feat, score, tfidf_s) in enumerate(scored[:n_out], start=1):
        reasoning = generate_reasoning(cand, feat, rank_idx)
        profile = cand.get("profile", {})
        results.append({
            "rank": rank_idx,
            "candidate_id": cid,
            "score": round(score, 4),
            "score_pct": round(score * 100, 1),
            "reasoning": reasoning,
            "title": profile.get("current_title", ""),
            "company": profile.get("current_company", ""),
            "location": profile.get("location", ""),
            "country": profile.get("country", ""),
            "years_exp": profile.get("years_of_experience", 0),
            # Signal breakdown
            "signals": {
                "career_fit": round(feat.get("career_fit_score", 0), 1),
                "applied_ml": round(feat.get("applied_ml_score", 0), 1),
                "skill_trust": round(feat.get("skill_trust_score", 0) * 100, 1),
                "experience": round(feat.get("exp_score", 0), 1),
                "behavioral": round(feat.get("behavioral_score", 0) * 100, 1),
                "location": round(feat.get("location_score", 0) * 100, 1),
                "tfidf": round(tfidf_s * 100, 1),
                "product_ratio": round(feat.get("product_ratio", 0) * 100, 1),
                "last_active_days": feat.get("last_active_days_ago", 999),
                "notice_days": feat.get("notice_period_days", 60),
                "retrieval_hits": feat.get("retrieval_keyword_hits", 0),
                "ml_hits": feat.get("ml_keyword_hits", 0),
                "github": round(feat.get("github_score", 0), 1),
            },
            # Disqualifier flags
            "flags": {
                "pure_research": feat.get("pure_research_flag", False),
                "llm_only": feat.get("recent_llm_only_flag", False),
                "arch_drift": feat.get("architecture_drift_flag", False),
                "domain_mismatch": feat.get("domain_mismatch_flag", False),
                "all_services": feat.get("all_services_flag", False) and not feat.get("has_prior_product", False),
                "skill_gap": feat.get("skill_career_gap", False),
                "honeypot": feat.get("honeypot_score", 0) > 0.3,
            },
            "has_flags": any([
                feat.get("pure_research_flag", False),
                feat.get("recent_llm_only_flag", False),
                feat.get("architecture_drift_flag", False),
                feat.get("domain_mismatch_flag", False),
                feat.get("all_services_flag", False) and not feat.get("has_prior_product", False),
                feat.get("skill_career_gap", False),
            ]),
        })

    elapsed_ms = int((time.time() - t0) * 1000)
    n_flags = sum(1 for r in results if r["has_flags"])
    stats = {
        "total_input": len(candidates),
        "total_ranked": len(results),
        "elapsed_ms": elapsed_ms,
        "n_flagged": n_flags,
        "score_min": round(min(r["score"] for r in results), 4) if results else 0,
        "score_max": round(max(r["score"] for r in results), 4) if results else 0,
        "reference_date": str(REFERENCE_DATE),
    }
    return results, stats


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/demo")
def demo():
    if _demo_results_cache is None:
        return jsonify({"error": "Demo data not available"}), 503
    return jsonify({"results": _demo_results_cache, "stats": _demo_stats_cache})


@app.route("/api/rank", methods=["POST"])
def rank_endpoint():
    data = request.get_json(force=True)
    if not data or "jsonl" not in data:
        return jsonify({"error": "Missing jsonl field"}), 400

    lines = [l.strip() for l in data["jsonl"].strip().split("\n") if l.strip()]
    if len(lines) > 100:
        return jsonify({"error": f"Too many candidates ({len(lines)}). Limit: 100."}), 400

    candidates, parse_errors = [], 0
    for line in lines:
        try:
            candidates.append(json.loads(line))
        except json.JSONDecodeError:
            parse_errors += 1

    if not candidates:
        return jsonify({"error": "No valid JSONL records found."}), 400

    results, stats = _rank_small(candidates)
    stats["parse_errors"] = parse_errors

    # Build CSV content
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["candidate_id", "rank", "score", "reasoning"])
    for r in results:
        w.writerow([r["candidate_id"], r["rank"], r["score"], r["reasoning"]])

    return jsonify({"results": results, "stats": stats, "csv": buf.getvalue()})


@app.route("/download/template")
def download_template():
    path = Path(__file__).parent / "static" / "template_candidates.jsonl"
    return send_file(path, as_attachment=True, download_name="template_candidates.jsonl",
                     mimetype="application/x-ndjson")


@app.route("/download/schema")
def download_schema():
    schema = {
        "description": "Redrob Candidate Ranker — JSONL schema. One JSON object per line.",
        "candidate_id": "string — unique ID e.g. CAND_0000001",
        "profile": {
            "anonymized_name": "string",
            "headline": "string",
            "summary": "string — used in TF-IDF retrieval",
            "location": "string — city",
            "country": "string",
            "years_of_experience": "number",
            "current_title": "string (required)",
            "current_company": "string",
            "current_company_size": "string e.g. '1001-5000'",
            "current_industry": "string"
        },
        "career_history": [{
            "company": "string",
            "title": "string",
            "start_date": "YYYY-MM-DD",
            "end_date": "YYYY-MM-DD or null if current",
            "duration_months": "number",
            "is_current": "boolean",
            "industry": "string",
            "company_size": "string",
            "description": "string (PRIMARY SIGNAL — write what you actually built)"
        }],
        "education": [{
            "institution": "string",
            "degree": "string",
            "field_of_study": "string",
            "start_year": "number",
            "end_year": "number",
            "grade": "string",
            "tier": "tier_1 | tier_2 | tier_3"
        }],
        "skills": [{
            "name": "string",
            "proficiency": "beginner | intermediate | advanced | expert",
            "endorsements": "number",
            "duration_months": "number"
        }],
        "redrob_signals": {
            "profile_completeness_score": "number 0-100",
            "signup_date": "YYYY-MM-DD",
            "last_active_date": "YYYY-MM-DD — 60-day exponential decay in behavioral score",
            "open_to_work_flag": "boolean — strong availability signal",
            "profile_views_received_30d": "integer — recruiter demand proxy",
            "applications_submitted_30d": "integer — active job-search signal",
            "recruiter_response_rate": "float 0.0-1.0 — responsiveness to outreach",
            "avg_response_time_hours": "float — lower is better (sub-24h = 1.0)",
            "skill_assessment_scores": "object — skill_name: score (0-100), Redrob verified tests",
            "connection_count": "integer — platform connections",
            "endorsements_received": "integer — social proof",
            "notice_period_days": "integer 0-180 — 0-30 days = best, 90+ = penalised",
            "expected_salary_range_inr_lpa": {"min": "number", "max": "number"},
            "preferred_work_mode": "remote | hybrid | onsite | flexible",
            "willing_to_relocate": "boolean — used in location score",
            "github_activity_score": "float -1 to 100 (-1 = no GitHub linked)",
            "search_appearance_30d": "integer — recruiter search visibility",
            "saved_by_recruiters_30d": "integer — recruiters who bookmarked this profile",
            "interview_completion_rate": "float 0.0-1.0 — attendance reliability",
            "offer_acceptance_rate": "float -1 to 1.0 (-1 = no prior offer history)",
            "verified_email": "boolean",
            "verified_phone": "boolean",
            "linkedin_connected": "boolean"
        },
        "notes": [
            "career_history[].description is the most important field — scored at 43% weight",
            "skills[] are NOT used in TF-IDF retrieval to prevent keyword-stuffing",
            "redrob_signals.last_active_date decays with 60-day half-life",
            "redrob_signals.skill_assessment_scores are Redrob-verified (not self-reported)",
            "redrob_signals.saved_by_recruiters_30d + profile_views_received_30d = demand signal",
            "One JSON object per line (JSONL format) — no trailing commas, no wrapping array"
        ]
    }
    buf = io.StringIO()
    json.dump(schema, buf, indent=2)
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.read().encode()),
        as_attachment=True,
        download_name="candidate_schema.json",
        mimetype="application/json"
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok", "demo_ready": _demo_results_cache is not None})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_load_demo()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Redrob Candidate Ranker sandbox → http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
