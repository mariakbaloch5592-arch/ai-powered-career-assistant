"""Job matching engine (Keyword Overlap + TF-IDF Semantic Similarity) and ranking evaluation."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_skills(skill_text: str) -> list[str]:
    """Parse a comma-separated skill string into normalized lowercase items."""
    if not isinstance(skill_text, str):
        return []
    return [s.strip().lower() for s in skill_text.split(",") if s.strip()]


def _compute_tfidf_scores(resume_text: str, jobs_df: pd.DataFrame) -> list[int]:
    """Compute 0-100 TF-IDF cosine similarity between resume text and job descriptions."""
    if not resume_text or not resume_text.strip() or jobs_df.empty:
        return [0] * len(jobs_df)

    job_docs = (
        jobs_df["job_title"].fillna("")
        + " "
        + jobs_df["required_skills"].fillna("")
        + " "
        + jobs_df["description"].fillna("")
    ).tolist()

    corpus = [resume_text] + job_docs
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        return [int(round(max(0.0, min(1.0, float(val))) * 100)) for val in sims]
    except ValueError:
        # Happens if text contains only stopwords or empty tokens
        return [0] * len(jobs_df)


def recommend_jobs(
    resume_skills: Iterable[str],
    jobs_df: pd.DataFrame,
    resume_text: str = "",
    semantic_weight: float = 0.0,
) -> pd.DataFrame:
    """Rank job profiles using keyword overlap and optional TF-IDF semantic similarity."""
    if jobs_df.empty:
        return pd.DataFrame(
            columns=[
                "job_title",
                "company",
                "location",
                "job_type",
                "match_score",
                "keyword_score",
                "semantic_score",
                "matched_skills",
                "missing_skills",
                "description",
            ]
        )

    resume_set = {s.strip().lower() for s in resume_skills if s.strip()}
    weight = max(0.0, min(1.0, float(semantic_weight)))
    tfidf_scores = _compute_tfidf_scores(resume_text, jobs_df) if weight > 0 else [0] * len(jobs_df)

    results = []
    for idx, (_, job) in enumerate(jobs_df.iterrows()):
        required = split_skills(str(job.get("required_skills", "")))
        matched = sorted(resume_set.intersection(required))
        missing = sorted(set(required) - resume_set)

        keyword_score = round((len(matched) / len(required)) * 100) if required else 0
        semantic_score = tfidf_scores[idx]
        final_score = round((1.0 - weight) * keyword_score + weight * semantic_score)

        results.append(
            {
                "job_title": job.get("job_title", ""),
                "company": job.get("company", ""),
                "location": job.get("location", ""),
                "job_type": job.get("job_type", "Demo"),
                "match_score": int(max(0, min(100, final_score))),
                "keyword_score": int(keyword_score),
                "semantic_score": int(semantic_score),
                "matched_skills": ", ".join(matched) or "None",
                "missing_skills": ", ".join(missing) or "None",
                "description": job.get("description", ""),
            }
        )

    ranked = pd.DataFrame(results).sort_values(
        by=["match_score", "keyword_score"], ascending=[False, False]
    )
    return ranked.reset_index(drop=True)


def evaluate_ranking(
    benchmark_cases: list[dict],
    jobs_df: pd.DataFrame,
    extract_fn,
    k: int = 3,
    semantic_weight: float = 0.0,
    use_synonyms: bool = False,
) -> dict[str, float]:
    """Evaluate recommendation quality using Precision@K and Recall@K on labeled pairs."""
    if not benchmark_cases or k <= 0:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "cases": 0}

    precisions: list[float] = []
    recalls: list[float] = []

    for case in benchmark_cases:
        skills = extract_fn(case["resume_text"], use_synonyms=use_synonyms)
        ranked = recommend_jobs(
            skills,
            jobs_df,
            resume_text=case["resume_text"],
            semantic_weight=semantic_weight,
        )
        top_titles = ranked.head(k)["job_title"].tolist()
        relevant = set(case["relevant_roles"])

        hits = sum(1 for title in top_titles if title in relevant)
        precisions.append(hits / min(k, len(top_titles)) if top_titles else 0.0)
        recalls.append(hits / len(relevant) if relevant else 0.0)

    return {
        "precision_at_k": round(sum(precisions) / len(precisions), 3),
        "recall_at_k": round(sum(recalls) / len(recalls), 3),
        "cases": len(benchmark_cases),
    }
