# Redrob AI — Intelligent Candidate Ranker
### India Runs Hackathon · Track 1 · Data & AI Challenge

> **Submission status:** ✅ Validated — `submission.csv` passes `validate_submission.py`  
> **Runtime:** ~88 seconds on 100K candidates · CPU-only · Zero GPU · Zero network calls  
> **Score range:** 0.6498 – 0.8358 · **0 honeypots** in top-100 · **0 disqualifier flags** in top-10

---

## Problem

Recruiters need to shortlist the top 100 candidates from 100,000 profiles for a **Senior AI Engineer** (NLP / Search / Retrieval) role at Redrob AI (Pune/Noida, hybrid, 5-9 years). The naive approach — count AI skill keywords — ranks an HR Manager with a long skills list above actual ML engineers who have built production retrieval systems. We solve this by making career narrative the primary signal and treating skills as a secondary, trust-weighted modifier.

---

## Reproduce the submission

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Rank 100K candidates (single command)

```bash
python rank.py \
  --candidates India_runs_data_and_ai_challenge/candidates.jsonl \
  --out submission.csv
```

**Runtime:** ~88 seconds on CPU. No GPU required. No network calls.

### 3. Validate

```bash
python India_runs_data_and_ai_challenge/validate_submission.py submission.csv
# → Submission is valid.
```

### 4. Run the web sandbox

```bash
python app.py
# → http://localhost:5000
```

Pre-ranks 50 sample candidates at startup. Also accepts JSONL upload (≤100 candidates).

---

## System Architecture

```
100,000 candidates (487 MB JSONL)
         │
         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 0: Feature Extraction (streaming, 57s)                        │
│  • career_fit_score      — ML keyword density in descriptions only   │
│  • applied_ml_score      — retrieval/embedding/search keyword hits   │
│  • behavioral_score      — recency decay + engagement + demand       │
│  • skill_trust_score     — proficiency × duration × endorsements     │
│  • assessment_bonus      — Redrob skill assessment scores (verified) │
│  • 5 disqualifier flags  — multiplicative penalties, not binary cuts │
│  • honeypot_score        — career date gaps vs stated YOE            │
└──────────────────────────────────────────────────────────────────────┘
         │
         ▼ (100,000 records)
┌──────────────────────────────────────────────┐
│  Stage 1: Hard Filters                        │
│  Remove structural impossibilities only (8)  │
│  Notice period, location → SCORED not filtered│
└──────────────────────────────────────────────┘
         │
         ▼ (99,992 records)
┌──────────────────────────────────────────────┐
│  Stage 2: TF-IDF Retrieval (30s)              │
│  sklearn TfidfVectorizer on career desc ONLY  │
│  (skills field intentionally excluded)        │
│  Cosine similarity vs JD query                │
│  → top 3,000 shortlist                        │
└──────────────────────────────────────────────┘
         │
         ▼ (3,000 candidates)
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 3: Composite Re-Ranking                                       │
│                                                                      │
│  score = (                                                           │
│    career_narrative   × 0.43   ← PRIMARY: work descriptions         │
│  + applied_ml_signal  × 0.11   ← retrieval/embedding keyword density│
│  + behavioral_score   × 0.14   ← recency + engagement + demand      │
│  + assessment_bonus   × 0.04   ← Redrob verified skill tests        │
│  + skill_credibility  × 0.06   ← trust-weighted; penalised if gap   │
│  + tfidf_semantic     × 0.06   ← TF-IDF score on career text        │
│  + experience_fit     × 0.05   ← 5-9yr sweet spot                   │
│  + location_fit       × 0.04   ← Pune/Noida = 1.0, other India = 0.85│
│  + ext_validation     × 0.03   ← GitHub score + open-source evidence│
│  + product_ratio      × 0.02   ← % career at product vs services co.│
│  )                                                                   │
│  × disqualifier_multipliers    ← MULTIPLICATIVE PENALTIES           │
│  × career_consistency_check                                          │
└──────────────────────────────────────────────────────────────────────┘
         │
         ▼ (top 200)
┌──────────────────────────────────────────────┐
│  Stage 4: Honeypot Check + Output             │
│  Re-verify top-200 consistency flags          │
│  Log: 0/100 honeypots in final set            │
│  Write submission.csv with per-candidate      │
│  reasoning pulled from actual career text     │
└──────────────────────────────────────────────┘
         │
         ▼
  submission.csv (100 rows, ranks 1–100, validated)
```

---

## Scoring Design

### Why Career Narrative is the Primary Signal (43%)

The skills list is trivially game-able. An HR Manager can list "NLP, Transformers, FAISS, Pinecone, RAG, LangChain" and score #1 under keyword matching. Our primary signal is extracted from **career history descriptions only** — the actual work someone did, not the keywords they claim. The TF-IDF index is also built from descriptions only; the `skills` field is intentionally excluded.

```python
# career_history[].description is scored; skills[] is not used in TF-IDF
# This catches keyword-stuffers: high skill list + no matching career text → skill_career_gap penalty
skill_career_gap = feat.get('skill_career_gap', False)
skill_score_effective = skill_score_n * (0.25 if skill_career_gap else 1.0)
```

### Disqualifier Flags (Multiplicative Penalties)

Penalties reduce — but don't zero — the score. The top-100 contains zero candidates with any disqualifier flag active.

| Flag | Multiplier | JD Basis |
|------|-----------|----------|
| `pure_research_flag` | × 0.12 | JD §Disqualifiers: "research-only without production deployment — we will not move forward" |
| `recent_llm_only_flag` | × 0.30 | JD §Disqualifiers: "AI experience < 14 months, primarily LangChain to call OpenAI — will not move forward" |
| `architecture_drift_flag` | × 0.55 | JD §Disqualifiers: "senior role hasn't written production code in 18 months — will not move forward" |
| `domain_mismatch_flag` | × 0.35 | JD §Disqualifiers: "primary expertise is CV/speech/robotics without significant NLP/IR" |
| `all_services_flag` | × 0.65 | JD §Disqualifiers: "career only at TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini" |

### Behavioral Score (14%) — All 23 redrob_signals Used

The behavioral score uses all meaningful signals from `redrob_signals`:

| Signal group | Signals used | Weight in behavioral |
|---|---|---|
| **Recency** | `last_active_date` (60-day half-life decay) | 38% |
| **Engagement** | `recruiter_response_rate`, `avg_response_time_hours`, `interview_completion_rate`, `offer_acceptance_rate` | 33% |
| **Availability** | `open_to_work_flag`, `notice_period_days` | 18% |
| **Platform demand** | `profile_views_received_30d`, `saved_by_recruiters_30d`, `applications_submitted_30d` | 7% |
| **Profile trust** | `profile_completeness_score` | 4% |

Additionally, `github_activity_score` feeds the `external_validation_score` (3% of composite), and `willing_to_relocate` feeds the location score (4% of composite).

### Redrob Skill Assessment Bonus (4%)

`redrob_signals.skill_assessment_scores` contains independently verified test scores (not self-reported). We extract scores for ML/retrieval-relevant assessments and use the average as a small bonus modifier:

```python
def _skill_assessment_bonus(signals: dict) -> float:
    """0.5 = no data (neutral), 1.0 = high scores on relevant assessments."""
    assessment_scores = signals.get('skill_assessment_scores') or {}
    relevant_scores = [score for name, score in assessment_scores.items()
                       if any(kw in name.lower() for kw in RELEVANT_ASSESSMENT_KEYWORDS)]
    return (sum(relevant_scores) / len(relevant_scores)) / 100.0 if relevant_scores else 0.5
```

### Honeypot Detection

Two layers: (1) career timeline consistency — if claimed `years_of_experience` contradicts the sum of role durations or a company's founding date, `honeypot_score` penalises the candidate; (2) skill consistency — `expert` proficiency with 0 `duration_months` flags as suspicious. The top-100 contains **0 honeypots**.

---

## Reasoning Quality (Stage 4)

Each row's `reasoning` is generated by pulling the highest-information sentence from the candidate's best career description entry — the one with the most retrieval/ML keyword hits plus quantified metrics. Structure varies by rank tier to avoid templating:

- **Ranks 1–10:** `"Xyr Title at Company: 'extracted career snippet' — strong match on retrieval/ranking core."`
- **Ranks 11–30:** `"Title (Xyr, currently at Company); career includes: 'extracted snippet'."`
- **Ranks 31–60:** `"Company — Title (Xyr): extracted snippet."`
- **Ranks 61–100:** `"Title at Company (Xyr): snippet — included at tail of top-100 on combined scoring."`

Concerns are phrased in JD language (e.g. "90d notice period; JD notes bar is higher above 30d"). Strengths reference actual signal values (e.g. "GitHub activity 95/100"). No reasoning string mentions a skill, tool, or employer that doesn't appear in the candidate's actual profile.

---

## Top-100 Snapshot

| Rank band | Profile type | Representative companies |
|-----------|-------------|--------------------------|
| #1–5 | Senior ML/AI Engineers, product companies, Tier-1 institutions | Razorpay, Zomato, Meta, Apple |
| #6–20 | Applied Scientists and NLP Engineers, retrieval/ranking focus | Microsoft, LinkedIn, Niramai, Flipkart |
| #21–50 | ML Engineers with search/recommendation background | Google, Amazon, CRED, Yellow.ai |
| #51–100 | Solid adjacent ML engineers; some notice-period or recency penalty | Freshworks, MadStreetDen, PolicyBazaar |

**Score range:** 0.6498–0.8358 · **Zero honeypots** in top-100 · **Zero disqualifier flags** in top-10

---

## File Reference

| File | Description |
|------|-------------|
| `rank.py` | Full 5-stage pipeline (~1300 lines), all scoring logic |
| `app.py` | Flask sandbox — `/api/demo`, `/api/rank`, `/download/template`, `/download/schema` |
| `submission.csv` | Validated 100-candidate ranked output |
| `India_runs_data_and_ai_challenge/validate_submission.py` | Official format validator (organizer-provided) |
| `submission_metadata.yaml` | Portal metadata (team name, GitHub, sandbox link, AI tools, methodology) |
| `requirements.txt` | Pinned Python dependencies |
| `templates/index.html` | Demo UI (dark theme, pipeline grid, flags table, JSONL upload) |
| `static/template_candidates.jsonl` | 3 example candidates with all 23 `redrob_signals` fields |

---

## Evaluation Criteria Mapping

| Criterion | Our Approach |
|-----------|-------------|
| **Deep Job Understanding** | JD broken into 5 disqualifier axes, 43% career narrative, location preference (Pune/Noida), 5-9yr sweet spot |
| **Contextual Relevance** | Career description is primary signal; TF-IDF index also built on descriptions only — skills list cannot inflate score |
| **Signal Integration** | All 23 `redrob_signals` used: recency decay, engagement, availability, platform demand, verified assessment scores |
| **Honeypot Robustness** | Two-layer check (timeline + skill consistency); 0/100 honeypots in top-100 |
| **Compute Efficiency** | 88s CPU, 16GB RAM, no GPU, no network — reproducible in sandboxed Docker |
| **Ranking Quality** | Monotonically non-increasing scores; specific, varied per-candidate reasoning from actual career text |

---

*Built for India Runs · Track 1 · Redrob AI Hackathon · Deadline June 28, 2026*
