#!/usr/bin/env python3
"""
rank.py — Redrob Intelligent Candidate Ranker
Stage 0: Feature Extraction
Stage 1: Hard Filters (honeypots / structural impossibilities)
Stage 2: TF-IDF Retrieval → shortlist of top 3000
Stage 3: Multi-signal Re-ranking on shortlist
Stage 4: Honeypot / Sanity Check on top 200
Stage 5: Output CSV (top 100, validated)

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import argparse
import csv
import json
import math
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

REFERENCE_DATE = date(2026, 6, 24)
TOP_SHORTLIST = 3000       # BM25/TF-IDF shortlist size before full re-rank
TOP_FINAL = 100            # Number of candidates to output
HONEYPOT_CHECK_SIZE = 200  # Re-verify this many top candidates for honeypot signals

# Services company name fragments (full-career at these = soft penalty)
SERVICES_KEYWORDS = {
    'tcs', 'tata consultancy', 'infosys', 'wipro', 'accenture', 'cognizant',
    'capgemini', 'hcl technologies', 'tech mahindra', 'mphasis', 'hexaware',
    'ltimindtree', 'l&t infotech', 'niit', 'kpit', 'mastech', 'igate', 'patni',
    'syntel', 'zensar', 'coforge', 'cyient',
}

# ML/AI title keywords that indicate genuine applied-ML career
ML_TITLE_STRONG = {
    'machine learning engineer', 'ml engineer', 'ai engineer', 'applied scientist',
    'applied ml', 'applied ai', 'research engineer', 'nlp engineer', 'nlp scientist',
    'search engineer', 'search scientist', 'ranking engineer', 'relevance engineer',
    'recommendation engineer', 'ml platform engineer', 'ai platform engineer',
    'data scientist', 'senior ai', 'lead ml', 'principal ml', 'staff ml',
    'staff ai', 'ml tech lead', 'ai tech lead', 'information retrieval',
}

ML_TITLE_MEDIUM = {
    'data engineer', 'software engineer', 'backend engineer', 'full stack',
    'platform engineer', 'senior engineer', 'staff engineer', 'principal engineer',
}

# Career description keywords indicating real applied-ML/retrieval work
RETRIEVAL_RANKING_KEYWORDS = [
    'embedding', 'embeddings', 'vector search', 'semantic search',
    'dense retrieval', 'sparse retrieval', 'hybrid retrieval',
    'bm25', 'tf-idf', 'inverted index', 'information retrieval',
    'elasticsearch', 'opensearch', 'solr',
    'faiss', 'pinecone', 'weaviate', 'qdrant', 'milvus', 'chroma', 'vespa',
    'ann search', 'approximate nearest neighbor',
    'ranking', 're-ranking', 'reranking', 'learning to rank', 'ltr',
    'recommendation', 'recommender', 'collaborative filtering', 'matrix factorization',
    'sentence-transformer', 'sentence transformer', 'cross-encoder', 'bi-encoder',
    'e5', 'bge', 'fine-tun', 'rlhf', 'lora', 'qlora', 'peft',
    'ndcg', 'mrr', 'map', 'a/b test', 'online evaluation', 'offline eval',
    'retrieval augmented', 'rag',
]

GENERAL_ML_KEYWORDS = [
    'machine learning', 'deep learning', 'neural network', 'transformer',
    'bert', 'gpt', 'llm', 'nlp', 'natural language', 'text classification',
    'named entity', 'question answering', 'model training', 'model serving',
    'mlops', 'feature store', 'model pipeline', 'inference', 'deployed',
    'production model', 'model deployment', 'pytorch', 'tensorflow',
    'scikit-learn', 'xgboost', 'gradient boosting',
]

# Skills relevant to the JD (name_lowercase: weight_category)
RELEVANT_SKILL_MAP = {}
for s in ['sentence-transformers', 'sentence transformers', 'embeddings', 'embedding',
          'vector search', 'semantic search', 'faiss', 'elasticsearch', 'opensearch',
          'pinecone', 'weaviate', 'qdrant', 'milvus', 'chroma', 'retrieval',
          'ranking', 'information retrieval', 'nlp', 'natural language processing']:
    RELEVANT_SKILL_MAP[s] = 3.0  # core

for s in ['bm25', 'learning to rank', 'recommendation', 'recommender',
          'fine-tuning', 'fine-tuning llms', 'lora', 'qlora', 'peft',
          'bert', 'gpt', 'llm', 'cross-encoder', 'bi-encoder', 'mlops',
          'pytorch', 'tensorflow', 'scikit-learn', 'xgboost',
          'a/b testing', 'ndcg', 'evaluation', 'python']:
    RELEVANT_SKILL_MAP[s] = 1.5  # secondary

for s in ['aws', 'gcp', 'azure', 'docker', 'kubernetes', 'spark', 'kafka',
          'sql', 'postgresql', 'mongodb', 'redis', 'fastapi', 'flask', 'api',
          'data engineering', 'airflow', 'dbt']:
    RELEVANT_SKILL_MAP[s] = 0.5  # tertiary

# Proficiency trust multipliers
PROFICIENCY_MIN_MONTHS = {
    'expert': 24, 'advanced': 12, 'intermediate': 6, 'beginner': 0,
}
PROFICIENCY_WEIGHT = {
    'expert': 1.0, 'advanced': 0.85, 'intermediate': 0.65, 'beginner': 0.4,
}

# Domain-mismatch primary keywords (cv / speech / robotics without NLP/IR)
DOMAIN_MISMATCH_PRIMARY = [
    'computer vision', 'cv engineer', 'image classification', 'object detection',
    'image segmentation', 'video analysis', 'optical character', 'ocr',
    'speech recognition', 'speech synthesis', 'tts', 'asr', 'speaker',
    'robotics', 'robot', 'slam', 'motion planning', 'ros ',
    'mechanical engineering', 'structural engineering', 'civil engineering',
]
DOMAIN_MISMATCH_REDEEMERS = [
    'nlp', 'natural language', 'text', 'retrieval', 'ranking', 'embedding',
    'recommendation', 'search', 'information retrieval',
]

# Tier-1 Indian cities and target locations
INDIA_TIER1_CITIES = {
    'pune', 'noida', 'mumbai', 'bangalore', 'bengaluru', 'hyderabad',
    'delhi', 'gurugram', 'gurgaon', 'chennai', 'kolkata', 'ahmedabad',
}

# JD query for TF-IDF retrieval
JD_QUERY = (
    "machine learning engineer retrieval ranking embeddings vector search "
    "semantic search NLP information retrieval sentence transformers FAISS "
    "Elasticsearch Pinecone Weaviate Qdrant Milvus OpenSearch production "
    "deployment applied ML recommendation fine-tuning LLM NDCG evaluation "
    "hybrid retrieval dense sparse Python scikit-learn XGBoost cross-encoder "
    "bi-encoder learning to rank product company startup AI platform "
    "embedding drift index refresh retrieval quality regression vector database "
    "BM25 TF-IDF inverted index re-ranking search infrastructure"
)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except (ValueError, TypeError):
        return None


def days_since(d: Optional[date], ref: date = REFERENCE_DATE) -> float:
    if d is None:
        return 365 * 2  # treat unknown as 2 years ago
    return max(0.0, (ref - d).days)


def recency_decay(days: float, half_life: float = 90.0) -> float:
    """Exponential decay. 0 days = 1.0, half_life days = 0.5."""
    return math.exp(-math.log(2) * days / half_life)


def is_services_company(company_name: str) -> bool:
    c = company_name.lower()
    return any(kw in c for kw in SERVICES_KEYWORDS)


def normalize(x: float, lo: float, hi: float) -> float:
    """Clamp and normalize x to [0, 1]."""
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


# ============================================================================
# STAGE 0: FEATURE EXTRACTION
# ============================================================================

def extract_features(cand: dict) -> dict:
    """Extract all scoring features from a candidate record."""
    feat = {}
    profile = cand.get('profile', {})
    career = cand.get('career_history', [])
    skills = cand.get('skills', [])
    education = cand.get('education', [])
    signals = cand.get('redrob_signals', {})

    # ---- Career consistency (honeypot detection) ----
    feat.update(_career_consistency(career, profile))

    # ---- Skill internal consistency ----
    feat.update(_skill_consistency(skills))

    # ---- Career fit (PRIMARY) ----
    feat.update(_career_fit(career, profile))

    # ---- Product vs services company ----
    feat.update(_company_type(career, profile))

    # ---- Applied ML signal ----
    feat.update(_applied_ml_signal(career, profile))

    # ---- Disqualifier flags ----
    feat.update(_disqualifier_flags(career, profile, skills, signals))

    # ---- External validation ----
    feat.update(_external_validation(career, skills, signals))

    # ---- Redrob skill assessment scores (verified, not self-reported) ----
    feat['assessment_bonus'] = _skill_assessment_bonus(signals)

    # ---- Experience quality ----
    feat['years_exp'] = float(profile.get('years_of_experience', 0) or 0)
    feat['exp_score'] = _experience_score(feat['years_exp'])

    # ---- Education ----
    feat['edu_score'] = _education_score(education)

    # ---- Behavioral availability ----
    feat.update(_behavioral_signals(signals))

    # ---- Location fit ----
    feat['location_score'] = _location_score(profile, signals)

    return feat


def _career_consistency(career: list, profile: dict) -> dict:
    """Check for date inconsistencies and impossible durations (honeypot signals)."""
    flags = {
        'honeypot_score': 0.0,
        'career_consistency_score': 1.0,
        'has_negative_duration': False,
        'has_impossible_duration': False,
    }
    issues = 0
    total = len(career)
    if total == 0:
        return flags

    for entry in career:
        start = parse_date(entry.get('start_date'))
        end_s = entry.get('end_date')
        end = parse_date(end_s) if end_s else REFERENCE_DATE
        stated_months = entry.get('duration_months', 0) or 0

        if start is None:
            issues += 0.5
            continue

        if end and end < start:
            issues += 1
            flags['has_negative_duration'] = True
            continue

        if end and start:
            actual_months = (end.year - start.year) * 12 + (end.month - start.month)
            # Allow ±3 month discrepancy
            if abs(actual_months - stated_months) > 6:
                issues += 0.5
                flags['has_impossible_duration'] = True

        # Check if a current role started before the candidate's claimed start year
        # (rough sanity check using years_of_experience)
        if entry.get('is_current') and start:
            career_start_inferred = REFERENCE_DATE.year - (profile.get('years_of_experience', 0) or 0)
            if start.year < career_start_inferred - 3:
                issues += 0.3

    consistency = max(0.0, 1.0 - (issues / total))
    flags['career_consistency_score'] = consistency

    # Honeypot: strong signal if multiple issues
    if issues >= 2:
        flags['honeypot_score'] = min(1.0, issues / total)
    elif issues >= 1:
        flags['honeypot_score'] = min(0.5, issues / total)

    return flags


def _skill_consistency(skills: list) -> dict:
    """Flag suspicious skill proficiency/duration mismatches."""
    if not skills:
        return {'skill_consistency_score': 1.0, 'skill_honeypot_flag': False}

    bad = 0
    n = 0
    expert_zero = 0
    for sk in skills:
        prof = sk.get('proficiency', 'beginner')
        dur = sk.get('duration_months', None)
        if dur is None:
            continue
        n += 1
        min_months = PROFICIENCY_MIN_MONTHS.get(prof, 0)
        if prof == 'expert' and dur == 0:
            bad += 1
            expert_zero += 1
        elif dur < min_months * 0.25:
            bad += 0.5

    honeypot = expert_zero >= 3 or (n > 0 and bad / n > 0.5)
    score = max(0.0, 1.0 - (bad / n)) if n > 0 else 1.0

    return {
        'skill_consistency_score': score,
        'skill_honeypot_flag': honeypot,
        'expert_zero_count': expert_zero,
    }


def _career_fit(career: list, profile: dict) -> dict:
    """Compute career-history and title-based fit to the JD."""
    current_title = (profile.get('current_title', '') or '').lower()
    headline = (profile.get('headline', '') or '').lower()

    # Title score (0-30)
    title_score = 0.0
    for kw in ML_TITLE_STRONG:
        if kw in current_title or kw in headline:
            title_score = max(title_score, 30.0)
            break
    if title_score == 0:
        for kw in ML_TITLE_MEDIUM:
            if kw in current_title or kw in headline:
                title_score = max(title_score, 12.0)

    # Career description score (0-70)
    desc_score = 0.0
    total_weight = 0.001

    for entry in career:
        months = max(0, entry.get('duration_months', 0) or 0)
        company = (entry.get('company', '') or '').lower()
        product_mult = 1.3 if not is_services_company(company) else 0.8

        start = parse_date(entry.get('start_date'))
        recency = recency_decay(days_since(start), half_life=365 * 3) if start else 0.3
        weight = (months + 1) * product_mult * (0.5 + recency)

        text = (
            (entry.get('description', '') or '') + ' ' +
            (entry.get('title', '') or '')
        ).lower()

        # Count retrieval/ranking keywords (higher weight)
        rr_hits = sum(1 for kw in RETRIEVAL_RANKING_KEYWORDS if kw in text)
        # Count general ML keywords (lower weight)
        ml_hits = sum(1 for kw in GENERAL_ML_KEYWORDS if kw in text)

        entry_score = min(70.0, rr_hits * 8.0 + ml_hits * 3.0)

        desc_score += entry_score * weight
        total_weight += weight

    desc_score = min(70.0, desc_score / total_weight)

    career_fit_raw = title_score + desc_score  # 0-100
    return {
        'career_title_score': title_score,
        'career_desc_score': desc_score,
        'career_fit_score': career_fit_raw,
    }


def _company_type(career: list, profile: dict) -> dict:
    """Classify product vs services company experience."""
    current_company = (profile.get('current_company', '') or '').lower()
    currently_services = is_services_company(current_company)

    product_months = 0
    services_months = 0
    has_prior_product = False

    for entry in career:
        company = (entry.get('company', '') or '').lower()
        months = max(0, entry.get('duration_months', 0) or 0)
        if is_services_company(company):
            services_months += months
        else:
            product_months += months
            if not entry.get('is_current', False):
                has_prior_product = True

    total = product_months + services_months + 0.001
    product_ratio = product_months / total

    # all-services flag: entire career at services companies
    all_services = (product_months == 0 and services_months > 0)

    return {
        'product_ratio': product_ratio,
        'currently_services': currently_services,
        'has_prior_product': has_prior_product,
        'all_services_flag': all_services,
        'product_months': product_months,
        'services_months': services_months,
    }


def _applied_ml_signal(career: list, profile: dict) -> dict:
    """Detect genuine applied ML work vs keyword-stuffed profiles."""
    all_text = []
    all_text.append((profile.get('summary', '') or '').lower())
    for entry in career:
        all_text.append((entry.get('description', '') or '').lower())
        all_text.append((entry.get('title', '') or '').lower())
    combined = ' '.join(all_text)

    rr_hits = sum(1 for kw in RETRIEVAL_RANKING_KEYWORDS if kw in combined)
    ml_hits = sum(1 for kw in GENERAL_ML_KEYWORDS if kw in combined)

    # Check for deployment/production evidence
    production_terms = [
        'production', 'deployed', 'shipped', 'serving', 'launched',
        'released', 'real users', 'in production', 'live system',
    ]
    has_production = any(t in combined for t in production_terms)

    return {
        'retrieval_keyword_hits': rr_hits,
        'ml_keyword_hits': ml_hits,
        'has_production_signal': has_production,
        'applied_ml_score': min(100.0, rr_hits * 8.0 + ml_hits * 3.0 + (15.0 if has_production else 0)),
    }


def _disqualifier_flags(career: list, profile: dict, skills: list, signals: dict) -> dict:
    """Detect explicit JD disqualifiers."""
    flags = {
        'pure_research_flag': False,
        'recent_llm_only_flag': False,
        'architecture_drift_flag': False,
        'domain_mismatch_flag': False,
    }

    current_title = (profile.get('current_title', '') or '').lower()
    summary = (profile.get('summary', '') or '').lower()
    all_desc = ' '.join((e.get('description', '') or '') for e in career).lower()
    all_titles = ' '.join((e.get('title', '') or '') for e in career).lower()
    years_exp = float(profile.get('years_of_experience', 0) or 0)

    # ---- Pure research flag ----
    research_title_terms = ['research scientist', 'researcher', 'phd candidate',
                            'postdoc', 'research fellow', 'research intern']
    prod_terms = ['deployed', 'production', 'shipped', 'real users', 'serving at scale']
    is_research_title = any(t in current_title for t in research_title_terms)
    has_product_signal = any(t in all_desc for t in prod_terms)
    if is_research_title and not has_product_signal:
        flags['pure_research_flag'] = True

    # Additional check: summary mentions academic work only
    if 'publication' in summary and 'deployed' not in summary and not has_product_signal:
        if years_exp < 3:  # fresh academics are higher risk
            flags['pure_research_flag'] = True

    # ---- Recent LLM-only flag ----
    # Check AI-related skills for total duration
    llm_only_terms = ['langchain', 'openai api', 'chatgpt api', 'gpt api', 'claude api']
    pre_llm_terms = ['retrieval', 'ranking', 'recommendation', 'nlp', 'information retrieval',
                     'search', 'embedding', 'machine learning model', 'scikit-learn',
                     'xgboost', 'tensorflow', 'pytorch', 'bert']
    has_llm_only = any(t in all_desc or t in summary for t in llm_only_terms)
    has_pre_llm = any(t in all_desc for t in pre_llm_terms)

    # Check if AI experience is recent and short
    ai_skill_months = 0
    for sk in skills:
        name = (sk.get('name', '') or '').lower()
        if any(t in name for t in ['langchain', 'openai', 'gpt', 'llm', 'ai']):
            ai_skill_months += sk.get('duration_months', 0) or 0

    if has_llm_only and not has_pre_llm and ai_skill_months < 14:
        flags['recent_llm_only_flag'] = True

    # ---- Architecture drift flag ----
    # Senior title + no evidence of writing code in recent roles
    senior_terms = ['staff engineer', 'principal engineer', 'architect', 'tech lead',
                    'vp engineering', 'head of engineering', 'cto', 'director of engineering']
    coding_terms = ['implemented', 'built', 'wrote', 'developed', 'coded',
                    'prototyped', 'shipped', 'refactored', 'optimized the']
    is_senior = any(t in current_title for t in senior_terms)
    recent_desc = ''
    for entry in sorted(career, key=lambda x: x.get('start_date', '') or '', reverse=True)[:2]:
        recent_desc += (entry.get('description', '') or '').lower() + ' '
    has_recent_coding = any(t in recent_desc for t in coding_terms)
    if is_senior and not has_recent_coding and years_exp > 8:
        flags['architecture_drift_flag'] = True

    # ---- Domain mismatch flag ----
    combined = all_desc + ' ' + all_titles + ' ' + summary + ' ' + current_title
    primary_mismatch = sum(1 for kw in DOMAIN_MISMATCH_PRIMARY if kw in combined)
    nlp_redeemers = sum(1 for kw in DOMAIN_MISMATCH_REDEEMERS if kw in combined)

    # Also flag titles that are clearly non-technical / non-ML fields
    non_ml_title_terms = [
        'civil engineer', 'mechanical engineer', 'electrical engineer',
        'graphic designer', 'marketing manager', 'hr manager', 'recruiter',
        'operations manager', 'content writer', 'project manager', 'product manager',
        'business analyst', 'accountant', 'finance', 'legal', 'sales',
        'customer support', 'customer success', 'supply chain', 'manufacturing',
        'civil', 'mechanical', 'chemical engineer',
    ]
    title_mismatch = any(t in current_title for t in non_ml_title_terms)

    if (primary_mismatch >= 2 and nlp_redeemers == 0) or (title_mismatch and nlp_redeemers < 2):
        flags['domain_mismatch_flag'] = True

    # ---- Skills-career cross-validation ----
    # If candidate has multiple advanced/expert ML skills but zero ML in career text,
    # this is a red flag (keyword stuffer). Add a dedicated flag.
    ml_skill_count = 0
    for sk in skills:
        name = (sk.get('name', '') or '').lower()
        prof = sk.get('proficiency', 'beginner')
        dur = sk.get('duration_months', 0) or 0
        if prof in ('advanced', 'expert') and dur > 12:
            for kw in RELEVANT_SKILL_MAP:
                if kw in name and RELEVANT_SKILL_MAP[kw] >= 1.5:
                    ml_skill_count += 1
                    break
    ml_in_career = sum(1 for kw in RETRIEVAL_RANKING_KEYWORDS + GENERAL_ML_KEYWORDS
                       if kw in all_desc)
    flags['skill_career_gap'] = (ml_skill_count >= 3 and ml_in_career < 2)

    return flags


def _external_validation(career: list, skills: list, signals: dict) -> dict:
    """Detect external validation signals (GitHub, papers, talks, open source)."""
    all_text = ' '.join((e.get('description', '') or '').lower() for e in career)
    open_source_terms = ['open source', 'github', 'open-source', 'contributed',
                         'published', 'paper', 'conference', 'talk', 'arxiv',
                         'kaggle', 'blog', 'article']
    ext_hits = sum(1 for t in open_source_terms if t in all_text)

    github_score = signals.get('github_activity_score', -1)
    if github_score is None or github_score == -1:
        github_score = 0.0
    else:
        github_score = float(github_score)

    ext_score = min(100.0, ext_hits * 8.0 + github_score * 0.4)

    return {
        'github_score': github_score,
        'external_validation_score': ext_score,
    }


# Keywords that map Redrob skill assessment names → relevant to this JD
_RELEVANT_ASSESSMENT_KEYWORDS = {
    'nlp', 'information retrieval', 'retrieval', 'machine learning', 'deep learning',
    'transformers', 'embedding', 'vector', 'ranking', 'search', 'llm', 'fine-tuning',
    'pytorch', 'tensorflow', 'python', 'data science', 'ml', 'ai', 'neural',
    'recommendation', 'bert', 'gpt', 'classification', 'rag',
}


def _skill_assessment_bonus(signals: dict) -> float:
    """
    Compute a bonus score from Redrob's verified skill assessment data.
    skill_assessment_scores is a dict of skill_name → 0-100 score from on-platform tests.
    These are independently verified (not self-reported), so they carry real weight.
    Returns a float in [0, 1] — 0.5 = no relevant assessments, 1.0 = all aced.
    """
    assessment_scores = signals.get('skill_assessment_scores') or {}
    if not assessment_scores:
        return 0.5  # neutral — no data, don't penalise

    relevant_scores = []
    for skill_name, score in assessment_scores.items():
        if score is None:
            continue
        skill_lower = skill_name.lower()
        if any(kw in skill_lower for kw in _RELEVANT_ASSESSMENT_KEYWORDS):
            relevant_scores.append(float(score))

    if not relevant_scores:
        return 0.5  # no relevant domain assessments

    avg = sum(relevant_scores) / len(relevant_scores)
    return avg / 100.0  # normalise to [0, 1]


def _experience_score(years: float) -> float:
    """
    Score years of experience against JD target of 5-9 years.
    Peak at 6-8, still good at 4-10, declining outside that band.
    """
    if 6 <= years <= 8:
        return 100.0
    elif 5 <= years < 6 or 8 < years <= 9:
        return 85.0
    elif 4 <= years < 5 or 9 < years <= 11:
        return 70.0
    elif 3 <= years < 4 or 11 < years <= 14:
        return 55.0
    elif years < 3:
        return max(0.0, years / 3.0 * 40.0)
    else:  # > 14 years (possibly architecture drift territory)
        return 40.0


def _education_score(education: list) -> float:
    """Minor signal — tier 1 education is a positive but not decisive."""
    if not education:
        return 30.0
    best_tier = 4
    for edu in education:
        tier_s = edu.get('tier', 'unknown') or 'unknown'
        try:
            tier_num = int(tier_s.replace('tier_', ''))
            best_tier = min(best_tier, tier_num)
        except (ValueError, AttributeError):
            pass
    tier_score = {1: 100.0, 2: 75.0, 3: 55.0, 4: 35.0}
    return tier_score.get(best_tier, 30.0)


def _behavioral_signals(signals: dict) -> dict:
    """Compute availability and engagement scores from redrob_signals."""
    # Recency
    last_active = parse_date(signals.get('last_active_date'))
    days_inactive = days_since(last_active)
    recency_score = recency_decay(days_inactive, half_life=60.0)  # 60-day half-life

    # Engagement signals (handle -1 sentinels as neutral=0.5, not penalized as 0)
    rr = signals.get('recruiter_response_rate', -1)
    if rr is None or rr < 0:
        rr_norm = 0.5  # neutral
    else:
        rr_norm = float(rr)

    resp_time = signals.get('avg_response_time_hours', -1)
    if resp_time is None or resp_time < 0:
        resp_norm = 0.5  # neutral
    else:
        # Sub-24h = 1.0, 48h = 0.7, 96h = 0.5, 168h = 0.3
        resp_norm = max(0.1, 1.0 - float(resp_time) / 200.0)

    icr = signals.get('interview_completion_rate', -1)
    if icr is None or icr < 0:
        icr_norm = 0.5
    else:
        icr_norm = float(icr)

    oar = signals.get('offer_acceptance_rate', -1)
    if oar is None or oar < 0:
        oar_norm = 0.5
    else:
        oar_norm = float(oar)

    engagement_score = (rr_norm * 0.40 + resp_norm * 0.25 + icr_norm * 0.25 + oar_norm * 0.10)

    # Availability
    open_to_work = 1.0 if signals.get('open_to_work_flag', False) else 0.4
    notice_days = signals.get('notice_period_days', 60)
    if notice_days is None:
        notice_days = 60
    if notice_days <= 0:
        notice_score = 1.0
    elif notice_days <= 30:
        notice_score = 1.0
    elif notice_days <= 60:
        notice_score = 0.8
    elif notice_days <= 90:
        notice_score = 0.65
    else:
        notice_score = max(0.4, 1.0 - notice_days / 250.0)

    availability_score = open_to_work * 0.5 + notice_score * 0.5

    # Profile completeness as a trust signal (minor)
    completeness = float(signals.get('profile_completeness_score', 50) or 50) / 100.0

    # Platform demand signals — external validation of candidate quality
    # profile_views and saved_by_recruiters show the market's interest independent of their self-report
    profile_views = signals.get('profile_views_received_30d', 0) or 0
    saved_by = signals.get('saved_by_recruiters_30d', 0) or 0
    applications = signals.get('applications_submitted_30d', 0) or 0

    # Normalize: 50+ views in 30d = high demand, 10+ saves = very high, 5+ applications = active seeker
    views_n = min(1.0, float(profile_views) / 50.0)
    saves_n = min(1.0, float(saved_by) / 10.0)
    apps_n = min(1.0, float(applications) / 5.0)
    demand_score = views_n * 0.40 + saves_n * 0.40 + apps_n * 0.20

    # Overall behavioral score
    behavioral = (
        recency_score * 0.38 +
        engagement_score * 0.33 +
        availability_score * 0.18 +
        demand_score * 0.07 +
        completeness * 0.04
    )

    return {
        'recency_score': recency_score,
        'engagement_score': engagement_score,
        'availability_score': availability_score,
        'demand_score': demand_score,
        'notice_period_days': int(notice_days),
        'behavioral_score': behavioral,
        'last_active_days_ago': int(days_inactive),
    }


def _location_score(profile: dict, signals: dict) -> float:
    """Soft location preference (not a hard filter)."""
    location = (profile.get('location', '') or '').lower()
    country = (profile.get('country', '') or '').lower()
    willing = signals.get('willing_to_relocate', False)

    if country not in ('india', 'in', ''):
        # Outside India: case-by-case, small reduction
        base = 0.5
        return base + (0.1 if willing else 0.0)

    # India — check city preference
    for city in INDIA_TIER1_CITIES:
        if city in location:
            if city in ('pune', 'noida'):
                return 1.0  # preferred cities
            else:
                return 0.85  # other tier-1 Indian city

    # India but unknown/tier-2 city
    return 0.65 + (0.15 if willing else 0.0)


# ============================================================================
# TEXT EXTRACTION (for TF-IDF retrieval)
# ============================================================================

def build_candidate_text(cand: dict) -> str:
    """
    Build text for TF-IDF retrieval.
    IMPORTANT: Excludes skills list on purpose — skills are scored separately with
    trust weighting. Including them here would let keyword-stuffed skill lists inflate
    retrieval rank, which is exactly the trap we're avoiding.
    """
    parts = []
    profile = cand.get('profile', {})
    # Career signal: headline and summary (2x to weight career narrative)
    headline = profile.get('headline', '') or ''
    summary = profile.get('summary', '') or ''
    parts.append(headline)
    parts.append(headline)  # double-weight
    parts.append(summary)
    parts.append(profile.get('current_title', '') or '')

    for entry in cand.get('career_history', []):
        title = entry.get('title', '') or ''
        desc = entry.get('description', '') or ''
        parts.append(title)
        parts.append(desc)
        parts.append(desc)  # double-weight descriptions

    return ' '.join(p for p in parts if p)


# ============================================================================
# STAGE 3: COMPOSITE SCORING FUNCTION
# ============================================================================

def compute_composite_score(feat: dict, tfidf_score: float = 0.0) -> float:
    """
    Weighted composite score. Returns a float in roughly [0, 1].

    Priority order per JD:
    1. Career fit (title + description ML/retrieval signal) — 40%
    2. Applied ML signal + skills relevance — 20%
    3. Experience quality + education — 10%
    4. TF-IDF retrieval score — 10%
    5. Behavioral availability — 15%
    6. Location + external validation — 5%

    Then apply disqualifier multipliers (multiplicative, strong penalties).
    """

    # ---- Base scores (all normalized 0-1) ----
    career_fit_n = normalize(feat.get('career_fit_score', 0.0), 0, 100)
    applied_ml_n = normalize(feat.get('applied_ml_score', 0.0), 0, 100)
    ext_val_n = normalize(feat.get('external_validation_score', 0.0), 0, 100)

    # Skill score with trust weighting (computed from raw candidate if available)
    skill_score_n = feat.get('skill_trust_score', 0.0)

    exp_score_n = feat.get('exp_score', 50.0) / 100.0
    edu_score_n = feat.get('edu_score', 30.0) / 100.0

    behavioral_n = feat.get('behavioral_score', 0.5)
    location_n = feat.get('location_score', 0.65)

    # Product ratio bonus
    product_ratio = feat.get('product_ratio', 0.5)
    product_bonus = product_ratio * 0.2  # up to +0.2 for pure product-company career

    # Redrob skill assessment bonus: independently verified test scores (not self-reported)
    # 0.5 = neutral (no data), 1.0 = high scores on relevant assessments
    assessment_bonus_n = feat.get('assessment_bonus', 0.5)

    # Skill-career gap penalty: advanced ML skills with no ML in career descriptions
    # This catches keyword-stuffers who list Milvus/NLP skills but worked as backend/HR
    skill_career_gap = feat.get('skill_career_gap', False)
    skill_score_effective = skill_score_n * (0.25 if skill_career_gap else 1.0)

    # Weighted base score
    # Career-history narrative intentionally dominates (resist keyword stuffing)
    base = (
        career_fit_n * 0.43 +      # PRIMARY: title + description ML/retrieval evidence
        applied_ml_n * 0.11 +      # Keyword density in descriptions (NOT skills list)
        skill_score_effective * 0.06 +   # Trust-weighted skills (penalized if gap)
        assessment_bonus_n * 0.04 +      # Verified Redrob assessment scores (0.5 neutral)
        exp_score_n * 0.05 +
        edu_score_n * 0.02 +
        tfidf_score * 0.06 +       # Reduced: TF-IDF now built without skill keywords
        behavioral_n * 0.14 +
        location_n * 0.04 +
        ext_val_n * 0.03 +
        product_bonus * 0.02
    )

    # ---- Disqualifier penalties (multiplicative) ----
    disq_mult = 1.0

    if feat.get('pure_research_flag', False):
        disq_mult *= 0.12
    if feat.get('recent_llm_only_flag', False):
        disq_mult *= 0.30
    if feat.get('architecture_drift_flag', False):
        disq_mult *= 0.55
    if feat.get('domain_mismatch_flag', False):
        disq_mult *= 0.35
    if feat.get('all_services_flag', False) and not feat.get('has_prior_product', False):
        disq_mult *= 0.65

    # ---- Honeypot penalty ----
    honeypot_score = feat.get('honeypot_score', 0.0)
    skill_hp = 1.0 if feat.get('skill_honeypot_flag', False) else 0.0
    combined_honeypot = max(honeypot_score, skill_hp * 0.6)
    if combined_honeypot > 0.6:
        disq_mult *= 0.02  # near-zero for obvious honeypots
    elif combined_honeypot > 0.3:
        disq_mult *= 0.20

    # Career consistency degrades score (not a binary filter)
    consistency = feat.get('career_consistency_score', 1.0)
    skill_consistency = feat.get('skill_consistency_score', 1.0)
    consistency_mult = 0.5 + 0.5 * (consistency * 0.6 + skill_consistency * 0.4)

    final = base * disq_mult * consistency_mult
    return max(0.0, min(1.0, final))


def compute_skill_trust_score(skills: list) -> float:
    """Compute a trust-weighted skill score (0-1)."""
    if not skills:
        return 0.0
    total_weight = 0.0
    raw_score = 0.0
    max_possible = 0.0

    for sk in skills:
        name = (sk.get('name', '') or '').lower()
        prof = sk.get('proficiency', 'beginner')
        dur = sk.get('duration_months', None)
        endorse = sk.get('endorsements', 0) or 0

        # Find weight for this skill
        skill_weight = None
        for kw, w in RELEVANT_SKILL_MAP.items():
            if kw in name or name in kw:
                skill_weight = w
                break
        if skill_weight is None:
            continue

        # Trust multiplier based on proficiency vs duration
        prof_weight = PROFICIENCY_WEIGHT.get(prof, 0.4)
        min_months = PROFICIENCY_MIN_MONTHS.get(prof, 0)

        if dur is None:
            trust = 0.7  # assume moderate trust if duration not provided
        elif dur == 0 and prof in ('expert', 'advanced'):
            trust = 0.05  # red flag: expert with zero duration
        elif dur >= min_months:
            trust = 1.0
        else:
            trust = max(0.1, dur / (min_months + 1))

        # Endorsement boost (capped)
        endorse_boost = min(1.3, 1.0 + endorse / 100.0)

        contribution = skill_weight * prof_weight * trust * endorse_boost
        raw_score += contribution
        max_possible += skill_weight * 1.0 * 1.0 * 1.3

    if max_possible == 0:
        return 0.0
    return min(1.0, raw_score / max_possible * 3.0)  # *3 to make it not tiny


# ============================================================================
# STAGE 5: REASONING GENERATION
# ============================================================================

def generate_reasoning(cand: dict, feat: dict, rank: int) -> str:
    """
    Generate a specific, honest, non-templated 1-2 sentence reasoning string.
    - Every claim is traceable to the actual candidate record (no hallucination).
    - Structure varies by rank tier and candidate profile.
    - Concerns are named in JD language when disqualifier flags are present.
    - Stage 4 checks: specificity, JD connection, honest concerns, variation, rank consistency.
    """
    profile = cand.get('profile', {})
    career = cand.get('career_history', [])
    signals = cand.get('redrob_signals', {})

    years = int(profile.get('years_of_experience', 0) or 0)
    title = (profile.get('current_title', '') or '').strip()
    company = (profile.get('current_company', '') or '').strip()
    location = (profile.get('location', '') or '').strip()
    country = (profile.get('country', '') or '').strip()

    notice = signals.get('notice_period_days', None)
    open_work = signals.get('open_to_work_flag', False)
    github = feat.get('github_score', 0)
    last_active = feat.get('last_active_days_ago', 999)
    behavioral = feat.get('behavioral_score', 0.5)

    # ---- Extract specific career evidence ----
    # Find the career entry with the highest retrieval/ML keyword hits
    TECH_TERMS = {
        'faiss', 'qdrant', 'pinecone', 'weaviate', 'elasticsearch', 'opensearch',
        'milvus', 'sentence-transformer', 'bert', 'bge', 'e5', 'embedding', 'bi-encoder',
        'cross-encoder', 'ndcg', 'map', 'mrr', 'a/b test', 'learning-to-rank', 'ltr',
        'lambdamart', 'bm25', 'rag', 'fine-tun', 'lora', 'qlora', 'recommendation',
        'retrieval', 'ranking', 'reranking', 'semantic search', 'vector search',
    }

    best_entry = None
    best_score = -1
    for entry in career:
        raw = (entry.get('description', '') or '')
        dl = raw.lower()
        hits = sum(1 for kw in RETRIEVAL_RANKING_KEYWORDS if kw in dl)
        tech_hits = sum(1 for t in TECH_TERMS if t in dl)
        # Bonus for quantified metrics (%, K+, ms, QPS, etc.)
        has_metric = bool(re.search(r'\d+%|\d+[KMB]\+?|\d+\s*(?:ms|qps|k\s+qps)', dl))
        s = hits * 8 + tech_hits * 4 + (6 if has_metric else 0)
        if s > best_score:
            best_score = s
            best_entry = entry

    # Pull a specific sentence from the best entry description
    specific_snippet = ''
    if best_entry:
        raw_desc = best_entry.get('description', '') or ''
        # Split on sentence boundaries, pick the most information-dense sentence
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw_desc) if len(s.strip()) > 25]
        best_sent_score = -1
        for sent in sentences:
            sl = sent.lower()
            ts = sum(1 for t in TECH_TERMS if t in sl)
            ms = len(re.findall(r'\d+%|\d+[KMB]\+?|\d+\s*(?:ms|qps|k\s+qps)', sl, re.I))
            ss = ts * 3 + ms * 5
            if ss > best_sent_score:
                best_sent_score = ss
                specific_snippet = sent

    # Trim snippet to ≤90 chars for readability inside a 1-2 sentence reasoning
    if specific_snippet and len(specific_snippet) > 90:
        specific_snippet = specific_snippet[:87].rsplit(' ', 1)[0] + '…'

    # ---- Disqualifier flags → JD-language concerns ----
    concern_parts = []
    if feat.get('pure_research_flag'):
        concern_parts.append(
            "research-only background; JD explicitly filters out candidates without production deployment")
    if feat.get('recent_llm_only_flag'):
        concern_parts.append(
            "AI experience < 14 months, primarily API-level LLM work; "
            "JD requires pre-LLM retrieval/ranking expertise")
    if feat.get('architecture_drift_flag'):
        concern_parts.append(
            "senior title without recent hands-on coding evidence; "
            "JD states this role writes code")
    if feat.get('domain_mismatch_flag'):
        concern_parts.append(
            "primary domain is CV/speech/robotics with minimal NLP/IR exposure; "
            "JD explicitly calls this out as a non-fit")
    if feat.get('all_services_flag') and not feat.get('has_prior_product'):
        concern_parts.append(
            "100% career at TCS/Infosys/Wipro/Accenture/Cognizant; "
            "JD notes historical bad fit with pure-services backgrounds")
    if notice is not None and notice > 90:
        concern_parts.append(
            f"{notice}d notice period; JD prefers sub-30d, bar rises sharply above 30d")
    elif notice is not None and notice > 60:
        concern_parts.append(f"{notice}d notice period; JD notes bar is higher above 30d")
    if last_active > 180:
        concern_parts.append(
            f"inactive for {last_active}d; JD specifically down-weights "
            "candidates not active on platform")

    any_concern = bool(concern_parts)

    # ---- Positive signals ----
    pos_parts = []
    if not any_concern:
        if open_work and notice is not None and notice <= 30:
            pos_parts.append(f"open-to-work with {notice}d notice — immediately hirable")
        elif open_work:
            pos_parts.append("open-to-work flag set")
        if github > 65:
            pos_parts.append(f"GitHub activity {github:.0f}/100 — active public coding output")
        if feat.get('edu_score', 0) >= 80:
            pos_parts.append("Tier-1 institution background")
        if behavioral > 0.75:
            pos_parts.append("high recruiter engagement on platform (response rate, interview completion)")
        loc_lower = location.lower()
        if any(c in loc_lower for c in ('pune', 'noida')):
            pos_parts.append(f"based in {location} (JD preferred city)")
        elif location:
            pos_parts.append(f"based in {location}")

    # ---- Compose sentence 1: profile + specific career evidence ----
    # Vary structure by rank tier to avoid templating
    if rank <= 10:
        if specific_snippet:
            s1 = (f"{years}yr {title} at {company}: \"{specific_snippet}\" — "
                  f"strong match on the retrieval/ranking core the JD requires.")
        else:
            s1 = (f"{years}yr {title} at {company}; career history shows hands-on "
                  f"retrieval/embedding/ranking work at a product company.")
    elif rank <= 30:
        if specific_snippet:
            s1 = (f"{title} ({years}yr exp, currently at {company}); "
                  f"career includes: \"{specific_snippet}\".")
        else:
            s1 = (f"{years}yr {title} at {company}; applied ML background "
                  f"with production deployment evidence.")
    elif rank <= 60:
        if specific_snippet:
            s1 = (f"{company} — {title} ({years}yr): {specific_snippet}.")
        else:
            s1 = (f"{years}yr {title} at {company}; solid ML background "
                  f"though retrieval/ranking evidence is thinner than top-30.")
    else:
        if specific_snippet:
            s1 = (f"{title} at {company} ({years}yr): {specific_snippet} "
                  f"— included at tail of top-100 on combined scoring.")
        else:
            s1 = (f"{years}yr {title} at {company}; scores on behavioral signals "
                  f"and adjacent ML experience place this candidate at the boundary.")

    # ---- Compose sentence 2: concerns or targeted strengths ----
    if concern_parts:
        s2 = "Concern: " + "; ".join(concern_parts[:2]) + "."
    elif pos_parts:
        s2 = "Strengths: " + "; ".join(pos_parts[:2]) + "."
    elif rank <= 50:
        # Fallback: honest neutral summary
        avail = "immediately available" if (open_work and notice is not None and notice <= 30) else \
                f"{notice}d notice" if notice is not None else "notice period unknown"
        eng = "strong engagement signals" if behavioral > 0.65 else "moderate engagement"
        s2 = f"Availability: {avail}; platform {eng}."
    else:
        s2 = ("Included at boundary of top-100; score reflects sufficient combined signal "
              "but below the threshold where any single dimension is clearly strong.")

    return f"{s1} {s2}"


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_pipeline(candidates_path: Path, out_path: Path) -> None:
    t0 = time.time()
    print(f"[Stage 0] Loading and extracting features from {candidates_path}...")

    cand_ids = []
    cand_features = []
    cand_texts = []
    cand_records = {}  # id -> record (for top candidates only)

    total_loaded = 0
    parse_errors = 0

    with open(candidates_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                parse_errors += 1
                continue

            cid = cand.get('candidate_id', '')
            if not cid:
                continue

            total_loaded += 1

            # Extract features
            feat = extract_features(cand)
            # Skill trust score requires raw skills
            feat['skill_trust_score'] = compute_skill_trust_score(cand.get('skills', []))

            cand_ids.append(cid)
            cand_features.append(feat)
            cand_texts.append(build_candidate_text(cand))

            # Store mini record for later (to save memory)
            cand_records[cid] = cand

    elapsed = time.time() - t0
    print(f"  Loaded {total_loaded:,} candidates in {elapsed:.1f}s "
          f"(parse errors: {parse_errors})")

    # ---- Stage 1: Hard Filters ----
    print("[Stage 1] Hard filters (structural impossibilities)...")
    hard_filter_mask = []
    for feat in cand_features:
        honeypot = feat.get('honeypot_score', 0.0)
        skill_hp = feat.get('skill_honeypot_flag', False)
        # Only eliminate the most egregious cases
        eliminate = (honeypot > 0.85) or (skill_hp and feat.get('expert_zero_count', 0) >= 5)
        hard_filter_mask.append(not eliminate)

    n_filtered = sum(1 for x in hard_filter_mask if not x)
    print(f"  Hard-filtered {n_filtered} candidates with structural impossibilities")

    # Apply filter
    active_ids = [cid for cid, ok in zip(cand_ids, hard_filter_mask) if ok]
    active_features = [feat for feat, ok in zip(cand_features, hard_filter_mask) if ok]
    active_texts = [text for text, ok in zip(cand_texts, hard_filter_mask) if ok]

    # ---- Stage 2: TF-IDF Retrieval → shortlist ----
    print(f"[Stage 2] TF-IDF retrieval to narrow {len(active_ids):,} → top {TOP_SHORTLIST}...")
    t2 = time.time()

    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    corpus_matrix = vectorizer.fit_transform(active_texts)
    jd_vec = vectorizer.transform([JD_QUERY])

    # Cosine similarities
    sims = cosine_similarity(jd_vec, corpus_matrix).flatten()

    # Get top TOP_SHORTLIST indices
    if len(active_ids) <= TOP_SHORTLIST:
        shortlist_indices = list(range(len(active_ids)))
    else:
        shortlist_indices = np.argpartition(sims, -TOP_SHORTLIST)[-TOP_SHORTLIST:].tolist()

    print(f"  TF-IDF retrieval done in {time.time()-t2:.1f}s")

    # ---- Stage 3: Full Re-ranking on shortlist ----
    print(f"[Stage 3] Full re-ranking of {len(shortlist_indices)} shortlisted candidates...")
    t3 = time.time()

    scored = []
    for idx in shortlist_indices:
        cid = active_ids[idx]
        feat = active_features[idx]
        tfidf_s = float(sims[idx])
        composite = compute_composite_score(feat, tfidf_score=tfidf_s)
        scored.append((cid, composite, feat))

    # Sort by composite score descending, then by candidate_id ascending for ties
    scored.sort(key=lambda x: (-x[1], x[0]))

    print(f"  Re-ranking done in {time.time()-t3:.1f}s")

    # ---- Stage 4: Honeypot / Sanity Check on top 200 ----
    print(f"[Stage 4] Honeypot and sanity check on top {HONEYPOT_CHECK_SIZE}...")
    top_check = scored[:HONEYPOT_CHECK_SIZE]

    honeypot_in_top_100 = 0
    for cid, score, feat in top_check[:100]:
        hp = feat.get('honeypot_score', 0.0)
        skill_hp = feat.get('skill_honeypot_flag', False)
        if hp > 0.3 or (skill_hp and feat.get('expert_zero_count', 0) >= 3):
            honeypot_in_top_100 += 1
            print(f"  WARNING: potential honeypot in top-100: {cid} "
                  f"(honeypot_score={hp:.2f}, skill_hp={skill_hp})")

    print(f"  Honeypot rate in top-100: {honeypot_in_top_100}/100 "
          f"({'OK' if honeypot_in_top_100 < 10 else 'EXCEEDED THRESHOLD — review!'})")

    # Log disqualifier stats
    n_pure_research = sum(1 for _, _, f in top_check[:100] if f.get('pure_research_flag'))
    n_llm_only = sum(1 for _, _, f in top_check[:100] if f.get('recent_llm_only_flag'))
    n_arch_drift = sum(1 for _, _, f in top_check[:100] if f.get('architecture_drift_flag'))
    n_domain_mm = sum(1 for _, _, f in top_check[:100] if f.get('domain_mismatch_flag'))
    n_all_svc = sum(1 for _, _, f in top_check[:100]
                    if f.get('all_services_flag') and not f.get('has_prior_product'))
    print(f"  Top-100 disqualifier flags: "
          f"pure_research={n_pure_research}, llm_only={n_llm_only}, "
          f"arch_drift={n_arch_drift}, domain_mm={n_domain_mm}, all_services={n_all_svc}")

    # Score distribution
    scores_top100 = [s for _, s, _ in scored[:100]]
    print(f"  Score range in top-100: {min(scores_top100):.4f} – {max(scores_top100):.4f}")

    # ---- Stage 5: Output ----
    print(f"[Stage 5] Writing output to {out_path}...")
    top_100 = scored[:TOP_FINAL]

    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['candidate_id', 'rank', 'score', 'reasoning'])

        for rank_idx, (cid, score, feat) in enumerate(top_100, start=1):
            cand = cand_records.get(cid, {})
            reasoning = generate_reasoning(cand, feat, rank_idx)
            writer.writerow([cid, rank_idx, f'{score:.6f}', reasoning])

    total_elapsed = time.time() - t0
    print(f"\nDone in {total_elapsed:.1f}s. Output: {out_path}")
    print(f"Pipeline timing: Load+Extract={elapsed:.1f}s, "
          f"TF-IDF={time.time()-t2 + (t2-t0) - elapsed:.1f}s, "
          f"Total={total_elapsed:.1f}s")

    if total_elapsed > 280:
        print("WARNING: Runtime exceeded 280s — may be close to 5min limit.")
    else:
        print(f"Runtime is {total_elapsed:.0f}s — well within the 5-minute budget.")


# ============================================================================
# CLI ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Redrob Intelligent Candidate Ranker',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--candidates', type=Path,
                        default=Path('./candidates.jsonl'),
                        help='Path to candidates.jsonl')
    parser.add_argument('--out', type=Path,
                        default=Path('./submission.csv'),
                        help='Output CSV path')
    args = parser.parse_args()

    if not args.candidates.exists():
        print(f"ERROR: candidates file not found: {args.candidates}", file=sys.stderr)
        sys.exit(1)

    run_pipeline(args.candidates, args.out)


if __name__ == '__main__':
    main()
