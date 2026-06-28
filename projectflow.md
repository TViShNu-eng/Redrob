# Redrob Intelligent Candidate Ranker — Project Flow

**Team:** M@RV3LS  
**Team Leader:** T.Vishnu  
**Problem Statement:** PB1 — The Data & AI Challenge (India Runs Hackathon by Redrob AI)  
**Challenge:** Rank 100,000 candidates against a Senior AI Engineer JD; output top-100 as a CSV

---

## 1. Project Overview

Redrob Intelligent Candidate Ranker is a **5-stage ML pipeline** that processes 100,000 candidate profiles and surfaces the top-100 most suitable candidates for a Senior AI Engineer (Founding Team) role at Redrob AI — running in **81 seconds on CPU only**, with no GPU and no network calls at ranking time.

The system deliberately solves the **keyword-stuffing trap** present in the challenge data: naive systems rank an HR Manager with 9 AI skills in the top-5. Our pipeline ranks that same candidate at #50+ by measuring *actual work done* (career descriptions) rather than *claimed skills* (the skills list).

---

## 2. Directory Structure

```
workspace/
├── rank.py                     # Main 5-stage pipeline (2,100+ lines)
├── app.py                      # Flask web sandbox (REST API + UI)
├── main.py                     # Simple entry point
├── requirements.txt            # Pinned dependencies
├── submission.csv              # Final ranked output (top 100)
├── submission_metadata.yaml    # Required hackathon metadata
├── projectflow.md              # This file
├── Redrob_M@RV3LS_Submission.pptx  # Updated slide deck
├── static/
│   ├── style.css               # LeetCode-inspired theme (light/dark)
│   ├── app.js                  # Frontend logic (search, paste, upload)
│   └── template_candidates.jsonl  # Downloadable JSONL template
├── templates/
│   └── index.html              # Main web UI
└── India_runs_data_and_ai_challenge/
    ├── sample_candidates.json  # 50 sample candidates (pre-loaded in demo)
    └── ...                     # Challenge data files
```

---

## 3. Architecture: 5-Stage Pipeline

```
candidates.jsonl (100,000 records, 487 MB)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 1: Feature Extraction                            │
│  • Stream-parse JSONL — one record at a time            │
│  • Extract 25+ structured features per candidate:       │
│    - career_fit_score (keyword density in descriptions) │
│    - applied_ml_score (retrieval/embedding/ranking)     │
│    - behavioral_score (recency decay + engagement)      │
│    - skill_trust_score (proficiency × duration × endorse)│
│    - 5 disqualifier flags (see below)                   │
│    - honeypot consistency check (dates, skill duration) │
└─────────────────────────────────────────────────────────┘
        │ 100,000 records
        ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 2: Hard Filters (minimal use)                    │
│  • Remove structural impossibilities only:              │
│    - Negative experience                                │
│    - "Expert" skill with 0 months × 5+ skills          │
│  • Location and notice period: SCORED, not filtered     │
└─────────────────────────────────────────────────────────┘
        │ ~99,992 candidates
        ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 3: TF-IDF Retrieval                              │
│  • TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)│
│  • Input: career_history[].description text ONLY        │
│    (skills field intentionally excluded)                │
│  • Cosine similarity vs. JD query string                │
│  • Shortlist top 3,000 candidates                       │
└─────────────────────────────────────────────────────────┘
        │ 3,000 candidates
        ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 4: Composite Re-rank                             │
│  score = (                                              │
│    career_narrative × 0.45                             │
│    + behavioral      × 0.14                             │
│    + applied_ml      × 0.12                             │
│    + skill_trust     × 0.07                             │
│    + tfidf_semantic  × 0.06                             │
│    + experience      × 0.05                             │
│    + education       × 0.02                             │
│    + location        × 0.04                             │
│    + ext_validation  × 0.03                             │
│    + product_ratio   × 0.02                             │
│  ) × disqualifier_multipliers                           │
│                                                         │
│  Select top 200 for final verification                  │
└─────────────────────────────────────────────────────────┘
        │ top 200 candidates
        ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 5: Honeypot Check + Output                       │
│  • Re-verify internal consistency of top-200            │
│  • Generate per-candidate reasoning (no templates)      │
│  • Write submission.csv (top 100, non-increasing score) │
└─────────────────────────────────────────────────────────┘
        │
        ▼
submission.csv  (100 rows: candidate_id, rank, score, reasoning)
```

---

## 4. Signal Weights Explained

| Signal | Weight | What it measures |
|--------|--------|-----------------|
| Career Narrative Fit | 45% | Keyword density in `career_history[].description` — actual work done |
| Behavioral Availability | 14% | Recency decay (60d half-life) + recruiter response + interview completion |
| Applied ML Signal | 12% | Retrieval / embedding / search / ranking keywords in work history |
| Skill Trust Score | 7% | `proficiency × duration_months × endorsements` — not raw skill count |
| TF-IDF Semantic | 6% | Cosine similarity to JD query on career text only |
| Experience Quality | 5% | 5–9yr ideal; decays outside that range |
| Location Match | 4% | Soft boost for Pune / Noida / India; willing_to_relocate factored in |
| External Validation | 3% | Papers, talks, GitHub activity |
| Education | 2% | Tier-1 institution bonus; not a hard requirement |
| Product Co. Ratio | 2% | Fraction of career at product vs. services companies |

---

## 5. Disqualifier Flags (Multiplicative Penalties)

| Flag | Multiplier | Trigger condition |
|------|-----------|-------------------|
| `pure_research_flag` | × 0.12 | Research-only background, no production deployment evidence |
| `recent_llm_only_flag` | × 0.30 | < 14 months AI experience, framed only as LangChain/API calls |
| `architecture_drift_flag` | × 0.55 | Senior title but no hands-on coding evidence in recent roles |
| `domain_mismatch_flag` | × 0.35 | CV/Speech/Robotics primary, no NLP/IR/retrieval exposure |
| `all_services_flag` | × 0.65 | 100% career at TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini |

Flags are **multiplicative, not binary** — a flagged candidate is heavily penalized but not eliminated outright, allowing borderline edge cases to be ranked if their career signals are genuinely strong.

---

## 6. Behavioral Scoring Detail

Behavioral score (14% weight) is computed from `redrob_signals`:

```python
# Recency decay — 60-day half-life exponential
days_inactive = (REFERENCE_DATE - last_active_date).days
recency = 0.5 ** (days_inactive / 60)

# Engagement (handle -1 sentinel = no history → neutral 0.5)
recruiter_response = redrob_signals.recruiter_response_rate
interview_rate     = redrob_signals.interview_completion_rate  # -1 → 0.5
offer_rate         = redrob_signals.offer_acceptance_rate      # -1 → 0.5
avg_response_hrs   = redrob_signals.avg_response_time_hours    # <24hr → 1.0

behavioral_score = recency × 0.5 + engagement_avg × 0.5
```

---

## 7. Honeypot Detection

The pipeline detects ~80 honeypot candidates (intentionally planted impossible profiles) through structural consistency checks rather than a hardcoded blocklist:

- **Date impossibilities**: career start dates before candidate's plausible birth year; tenures at companies founded after the start date
- **Skill contradiction**: 5+ skills marked "expert" with `duration_months = 0`
- **Experience mismatch**: `profile.years_of_experience` >> sum of `career_history[].duration_months`
- **Result**: 0 honeypots in top-100 (confirmed)

---

## 8. Web Sandbox (app.py + Frontend)

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Main web UI |
| `GET` | `/api/demo` | Returns pre-ranked 50 sample candidates |
| `POST` | `/api/rank` | Accepts JSONL body; returns ranked JSON + CSV |
| `GET` | `/download/template` | Download template_candidates.jsonl |
| `GET` | `/download/schema` | Download candidate_schema.json |
| `GET` | `/health` | Service health check |

### Frontend Features
- **Light / Dark mode toggle** — persisted in localStorage (dark: #0d0d0d black bg / #3b82f6 blue accent; light: white)
- **Paste JSONL** — textarea for direct paste of candidate JSON (tab 1)
- **File upload** — drag-and-drop or click to browse `.jsonl` / `.json` / `.txt` (tab 2)
- **Load Demo** — pre-loaded 50 sample candidates ranked in real time (tab 3)
- **Live candidate search** — filter ranked results by candidate ID, title, company, location, reasoning
- **Score distribution chart** — histogram across 10 score buckets, colour-coded low→high
- **Score breakdown modal** — click "Details" on any candidate for full signal breakdown, flags, reasoning, and formula
- **CSV download** — download ranked results after uploading custom data

### Running the Sandbox

```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:5000
```

---

## 9. Running the Full Pipeline

```bash
# Install dependencies
pip install -r requirements.txt

# Run the ranker on the full dataset
python rank.py
# Output: submission.csv (100 rows)

# Or start the web sandbox
python app.py
```

---

## 10. Dependencies

```
flask==3.0.3          # Web sandbox
flask-cors==4.0.1     # CORS headers
numpy==1.26.4         # Numeric operations
pandas==2.2.2         # DataFrame for feature processing
scikit-learn==1.5.0   # TF-IDF + cosine similarity
rank-bm25==0.2.2      # BM25 (available but TF-IDF selected for scale)
python-dateutil==2.9.0 # Robust date parsing for career history
```

**Deliberately excluded:** Any hosted LLM API (OpenAI, Anthropic, Cohere), GPU-required libraries, Docker.

---

## 11. Key Design Decisions & Why They Matter

### Decision 1: Skills field excluded from TF-IDF
**Why:** Skills are trivially game-able (HR Manager can list "FAISS, LangChain, RAG"). Using only `career_history[].description` forces the model to find evidence of actual work — not claimed expertise.

### Decision 2: Multiplicative flags, not binary cuts
**Why:** A candidate with an architecture_drift_flag who genuinely did build retrieval systems 3 years ago should still be rankable. Binary elimination would throw away nuance.

### Decision 3: Behavioral signals at 14% weight
**Why:** A perfect-on-paper candidate who hasn't responded to any recruiter in 90 days is, operationally, unavailable. Ignoring this produces a resume-screening system, not a hiring signal.

### Decision 4: Stream-parse JSONL, not bulk load
**Why:** Loading 100K records as raw dicts would require ~8–10 GB RAM. Stream-parsing + immediate feature extraction keeps peak RAM at ~3.2 GB.

### Decision 5: TF-IDF over sentence-transformers
**Why:** Sentence-transformers require significant model download + GPU for acceptable speed. TF-IDF runs in seconds on CPU, is fully reproducible, and performs well enough given that career descriptions are keyword-rich.

---

## 12. Submission Checklist

- [x] `submission.csv` — 100 rows, non-increasing score, unique candidate IDs
- [x] `submission_metadata.yaml` — team info, runtime, approach
- [x] `rank.py` — full reproducible pipeline, < 5 min runtime, CPU-only, no network
- [x] `requirements.txt` — all dependencies pinned
- [x] `projectflow.md` — this document
- [x] Zero honeypots in top-100
- [x] Each reasoning is specific to the candidate (no templates)
- [x] Score is non-increasing from rank 1 → 100

---

## 13. Results Summary

| Metric | Value |
|--------|-------|
| Total candidates processed | 100,000 |
| Dataset size | ~487 MB |
| Runtime | 81 seconds |
| Peak RAM | ~3.2 GB |
| Honeypots in top-100 | 0 |
| GPU required | No |
| External API calls | None |
| Candidates eliminated by hard filter | ~8 |
| TF-IDF shortlist size | 3,000 |

---

*Team M@RV3LS — T.Vishnu — India Runs Hackathon by Redrob AI — PB1*
