# Redrob AI — Intelligent Candidate Ranker
### India Runs Hackathon · Track 1 · Data & AI Challenge

> **Submission status:** ✅ Validated — `submission.csv` passes `validate_submission.py`  
> **Runtime:** 81 seconds on 100K candidates · CPU-only · Zero GPU · Zero network calls

---

## Problem

Recruiters need to shortlist 100 top candidates from 100,000 profiles for a **Senior AI Engineer** (NLP / Search / Retrieval) role at Redrob. The naive approach — count AI skill keywords — ranks an HR Manager with 9 AI skills in their list above actual ML engineers who build production retrieval systems. We solve this.

---

## System Architecture

```
100,000 candidates (487 MB JSONL)
         │
         ▼
┌────────────────────────────────────────────────────────────────────┐
│  Stage 1: Feature Extraction (streaming)                           │
│  • career_fit_score    — ML keyword density in descriptions only   │
│  • applied_ml_score    — retrieval/embedding/search keyword hits   │
│  • behavioral_score    — recency decay + engagement signals        │
│  • skill_trust_score   — proficiency × duration × endorsements     │
│  • 5 disqualifier flags — multiplicative penalties, not binary cuts│
│  • honeypot_score      — consistency: claimed skills vs career text│
└────────────────────────────────────────────────────────────────────┘
         │
         ▼ (≈ 100,000 records)
┌──────────────────────────────────────────────┐
│  Stage 2: Hard Filters                        │
│  Remove only structural impossibilities       │
│  Notice period, location → SCORED not filtered│
└──────────────────────────────────────────────┘
         │
         ▼ (≈ 99,992 records)
┌──────────────────────────────────────────────┐
│  Stage 3: TF-IDF Retrieval                    │
│  sklearn TfidfVectorizer on career desc ONLY  │
│  (skills field excluded on purpose)           │
│  Cosine similarity vs JD query                │
│  → top 3,000 shortlist                        │
└──────────────────────────────────────────────┘
         │
         ▼ (3,000 candidates)
┌────────────────────────────────────────────────────────────┐
│  Stage 4: Composite Re-Ranking                             │
│                                                            │
│  score = (                                                 │
│    career_narrative × 0.45   ← PRIMARY: work descriptions │
│  + applied_ml_signal  × 0.12                               │
│  + behavioral_avail   × 0.14 ← recency + engagement       │
│  + skill_credibility  × 0.07                               │
│  + tfidf_semantic     × 0.06                               │
│  + experience_fit     × 0.05                               │
│  + education          × 0.02                               │
│  + location           × 0.04                               │
│  + ext_validation     × 0.03                               │
│  + product_ratio      × 0.02                               │
│  )                                                         │
│  × disqualifier_multipliers  ← MULTIPLICATIVE PENALTIES   │
│  × consistency_check                                       │
└────────────────────────────────────────────────────────────┘
         │
         ▼ (top 200)
┌──────────────────────────────────────────────┐
│  Stage 5: Honeypot Check + Output             │
│  Re-verify top-200 consistency flags          │
│  Log: 0/100 honeypots in final set            │
│  Write submission.csv                         │
└──────────────────────────────────────────────┘
         │
         ▼
  submission.csv (100 rows, ranks 1–100, validated)
```

---

## Quickstart

### Install dependencies

```bash
pip install -r requirements.txt
```

### Rank 100K candidates

```bash
python rank.py \
  --candidates India_runs_data_and_ai_challenge/candidates.jsonl \
  --out submission.csv
```

**Runtime:** ~81 seconds on CPU. No GPU required.

### Validate submission

```bash
python validate_submission.py \
  --submission submission.csv \
  --candidates India_runs_data_and_ai_challenge/candidates.jsonl
# → "Submission is valid."
```

### Run web demo

```bash
python app.py
# → http://localhost:5000
```

Pre-ranks 50 sample candidates at startup. No upload needed — click **Load Demo**.

---

## Scoring Design

### Why Career Narrative is the Primary Signal (45%)

The skills list is trivially game-able. An HR Manager can list "NLP, Transformers, FAISS, Pinecone, RAG, LangChain" and score #1 under keyword matching. Our primary signal is extracted from **career history descriptions only** — the actual work someone did, not the keywords they claim.

```python
# rank.py: extract_features → _career_fit
# Searched in career *description* fields, NOT skills list
RETRIEVAL_RANKING_KEYWORDS = [
    "information retrieval", "search ranking", "candidate ranking",
    "embedding", "vector search", "faiss", "semantic search",
    "recommendation system", "relevance ranking", ...
]
```

### Disqualifier Flags (Multiplicative Penalties)

These reduce — but do not zero — the score. A borderline candidate with one mild flag may still crack top-100. A clear keyword-stuffer with 3 flags will not.

| Flag | Multiplier | Condition |
|------|-----------|-----------|
| `pure_research_flag` | × 0.12 | Research-only background, no production deployment |
| `recent_llm_only_flag` | × 0.30 | < 14 months AI exp, primarily LangChain / API calls |
| `architecture_drift_flag` | × 0.55 | Senior title but zero hands-on coding evidence |
| `domain_mismatch_flag` | × 0.35 | CV/Speech/Robotics primary, no NLP/IR exposure |
| `all_services_flag` | × 0.65 | 100% career at TCS/Infosys/Wipro/Accenture/Cognizant |

### Behavioral Availability Signal (14%)

A candidate who hasn't logged in for 6 months and has a 5% recruiter response rate is ranked below a slightly weaker candidate who is actively looking. Exponential recency decay with a 60-day half-life.

```python
def recency_decay(days: float, half_life: float = 60.0) -> float:
    return math.exp(-0.693 * days / half_life)
```

### Honeypot Detection

Candidates where claimed skills don't appear anywhere in their career text — or where years of experience contradicts their career timeline — receive a `honeypot_score` penalty. 0 honeypots in top-100.

---

## Top-100 Snapshot

All top-100 are genuine Applied ML engineers at product companies:

| Rank | Profile | Why Ranked Here |
|------|---------|----------------|
| #1–5 | SDE-II/III at Razorpay, Zomato, Flipkart | Strong retrieval/search career text, India-based, active |
| #6–20 | Applied ML at Amazon, Meta, Apple | Production recommendation/ranking systems |
| #21–50 | ML Engineers at LinkedIn, Netflix, CRED | Search/embedding systems, good behavioral signals |
| #51–100 | Senior MLEs, some services-company penalty | Solid narrative, down-weighted by location or recency |

**Score range:** 0.65–0.85 · **Zero honeypots** in top-100 · **Zero disqualifier flags** in top-10

---

## Files

| File | Description |
|------|-------------|
| `rank.py` | Full 5-stage pipeline (~1200 lines) |
| `app.py` | Flask sandbox with professional demo UI |
| `submission.csv` | Validated 100-candidate ranked output |
| `validate_submission.py` | Official validation script (organizer-provided) |
| `submission_metadata.yaml` | Team and submission metadata |
| `requirements.txt` | Pinned dependencies |
| `templates/index.html` | Professional demo frontend |
| `static/style.css` | Dark-theme CSS |
| `static/app.js` | Frontend JavaScript |

---

## Evaluation Criteria Mapping

| Criterion | Our Approach |
|-----------|-------------|
| **Deep Job Understanding** | JD broken into retrieval + applied-ML + behavioral axes |
| **Contextual Relevance** | Career narrative (45%) beats skills keywords; TF-IDF on description text only |
| **Signal Integration** | 10 signals: career, ML, skills, experience, behavioral, location, education, product ratio, external validation, honeypot consistency |
| **Lightning-Fast** | 81 seconds, no GPU, no network, fully reproducible |
| **Highly Accurate** | Top-10 are Senior ML Engineers at product companies with retrieval/search backgrounds |
| **Expertly Ranked** | Monotonically non-increasing scores, specific per-candidate reasoning, zero honeypots |

---

*Built for India Runs · Track 1 · Redrob AI Hackathon · Deadline June 28, 2026*
