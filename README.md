# Redrob Intelligent Candidate Ranker

Multi-stage local ML pipeline for the **Redrob Intelligent Candidate Discovery & Ranking Challenge**.
Ranks 100,000 candidates against a Senior AI Engineer JD in under 5 minutes on CPU, no GPU, no network.

---

## Quickstart

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv
```

To run the sandbox web UI:
```bash
python app.py        # opens on http://localhost:5000
```

---

## Architecture

```
candidates.jsonl (100,000 records)
        │
        ▼
[Stage 0] Feature Extraction (streaming parse, never loads all 100k at once)
  - career_fit_score: title + description ML/retrieval keyword density,
    weighted by product-company tenure and recency
  - career_consistency_score: date gap vs stated duration_months cross-check
  - skill_trust_score: proficiency vs duration trust weighting (expert+0 months → red flag)
  - disqualifier flags: pure_research, recent_llm_only, architecture_drift,
    domain_mismatch, all_services_career
  - behavioral signals: recency decay on last_active_date, recruiter_response_rate,
    interview_completion_rate, notice_period, open_to_work_flag
  - location_score: soft boost for India/Pune/Noida; non-India not zeroed
        │
        ▼
[Stage 1] Hard Filters (structural impossibilities only)
  - Eliminates candidates with career_consistency_score > 0.85 honeypot signal
    or expert_zero_count >= 5 (expert proficiency with 0 months on 5+ skills)
  - Does NOT filter on notice period, location, or services-company alone
        │
        ▼
[Stage 2] TF-IDF Retrieval (sklearn, CPU) → top 3,000 shortlist
  - TfidfVectorizer(ngram_range=(1,2), max_features=8000, sublinear_tf=True)
  - Cosine similarity against JD query text
  - Narrows 100K → 3,000 before expensive scoring
        │
        ▼
[Stage 3] Composite Re-ranking on shortlist
  - career_fit (38%) + applied_ml (12%) + skills_trust (8%) + tfidf (10%)
  - behavioral (15%) + experience_quality (6%) + location (4%)
  - education (2%) + external_validation (3%) + product_ratio (2%)
  - Disqualifier flags as multiplicative penalties (not binary filters)
        │
        ▼
[Stage 4] Honeypot / Sanity Check on top 200
  - Logs honeypot rate; warns if > 10% (auto-disqualification threshold)
  - Reports disqualifier flag counts in top-100
        │
        ▼
[Stage 5] Output CSV (top 100, validated format)
  - Deterministic reasoning: pulls actual values (years_exp, title, company,
    specific keywords found in descriptions, notice_period, engagement signal)
  - No LLM calls at reasoning time
```

---

## Why this beats a naive keyword-matching approach

A naive embedding-only or keyword-count approach reproduces the failure in `sample_submission.csv`
(HR Manager and Content Writer in the top 4 due to high AI keyword count in the skills section).

This pipeline avoids that failure because:

1. **Career narrative is the primary signal (38% weight), not the skills list (8%).**
   An "HR Manager" with many AI skills but no ML/retrieval work in their career history
   scores near zero on `career_fit_score`, regardless of skill keywords.

2. **Explicit disqualifier detection as multiplicative penalties:**
   - `pure_research_flag` (0.12×): academic/research-only background with no production evidence
   - `recent_llm_only_flag` (0.30×): AI experience < 14 months, framed only as LangChain/API
   - `architecture_drift_flag` (0.55×): senior title, no coding evidence in recent roles
   - `domain_mismatch_flag` (0.35×): CV/speech/robotics primary without any NLP/IR terms
   - `all_services_flag` (0.65×): entire career at TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini

3. **Behavioral signals modify fit score (15% weight)** — a "perfect on paper" candidate who
   hasn't logged in for 6 months and has 5% recruiter response rate falls in rank.
   The `recency_decay` function (60-day half-life) and `engagement_score` ensure this.

4. **Honeypots are caught by internal consistency** — duration_months vs (end_date - start_date)
   cross-check catches fabricated tenures. `expert_zero_count` catches the "expert at everything
   with 0 months" pattern. No hardcoded blocklist needed.

5. **Skills list uses trust weighting** — `skill_trust_score` penalizes `expert` proficiency
   with near-zero `duration_months`, preventing lazy keyword stuffing from boosting scores.

---

## Scoring weights (inspectable, defensible)

| Component | Weight | Rationale |
|---|---|---|
| career_fit_score | 38% | PRIMARY: title + description ML/retrieval narrative |
| tfidf_retrieval | 10% | Semantic text match to JD |
| behavioral_score | 15% | Recency, engagement, availability |
| applied_ml_score | 12% | Explicit retrieval/ranking keyword density |
| skill_trust_score | 8% | Trust-weighted skills (proficiency × duration) |
| experience_quality | 6% | Years (5–9 ideal) |
| location_score | 4% | Soft: India/Pune/Noida preferred |
| external_validation | 3% | GitHub, papers, talks |
| education_score | 2% | Tier 1/2/3/4 institution |
| product_company_bonus | 2% | Ratio of career at product vs services companies |

---

## Self-validation

Run the official format validator:
```bash
python validate_submission.py submission.csv
```

Expected output: `Submission is valid.`

---

## Compute budget

| Metric | Limit | Actual |
|---|---|---|
| Wall-clock time | ≤ 5 min | **81 seconds** (load+extract 53.7s, TF-IDF 27.4s) |
| RAM | ≤ 16 GB | ~2–3 GB peak |
| GPU | None | None |
| Network calls | None | None |

Pre-computation: **none required**. The pipeline is self-contained in `rank.py`.

---

## File layout

```
rank.py                   # Main ranking pipeline (Stages 0–5)
app.py                    # Flask sandbox web UI
requirements.txt          # Pinned dependencies
README.md                 # This file
submission_metadata.yaml  # Team metadata
submission.csv            # Output (generated by rank.py)
candidates.jsonl          # Input (100K candidates, not in repo)
```

---

## Honeypot self-check results

Logged at Stage 4 output. Expected: 0–2 honeypots in top-100 (well below the 10% = 10 threshold).
Honeypots are caught by date consistency checks and skill proficiency/duration cross-validation,
not by a hardcoded ID list.
