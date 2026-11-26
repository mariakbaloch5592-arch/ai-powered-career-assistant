"""Configurable skill dictionary and skill extraction helpers."""

from __future__ import annotations

import re
from typing import Iterable

# Core skills from the AI-Powered Career Assistant specification
BASE_SKILLS: list[str] = [
    "python",
    "javascript",
    "sql",
    "machine learning",
    "deep learning",
    "pandas",
    "numpy",
    "scikit-learn",
    "streamlit",
    "data visualization",
    "excel",
    "git",
    "apis",
    "openai",
    "gemini",
    "langchain",
    "nlp",
    "text processing",
    "problem solving",
]

# Extended skills to cover broader data, ML, backend, and AI roles
EXTENDED_SKILLS: list[str] = [
    "fastapi",
    "flask",
    "django",
    "rest apis",
    "docker",
    "pytorch",
    "tensorflow",
    "hugging face",
    "rag",
    "postgresql",
    "mongodb",
    "power bi",
    "tableau",
    "statistics",
    "data cleaning",
    "etl",
    "aws",
    "linux",
    "ci/cd",
]

SKILLS: list[str] = BASE_SKILLS + [s for s in EXTENDED_SKILLS if s not in BASE_SKILLS]

# Optional synonym mapping used only when synonym expansion is enabled
SKILL_SYNONYMS: dict[str, list[str]] = {
    "machine learning": ["predictive modeling", "predictive modelling", "ml"],
    "nlp": ["natural language processing"],
    "data visualization": ["matplotlib", "seaborn", "plotly", "dashboards"],
    "apis": ["rest api", "restful api", "api integration"],
    "scikit-learn": ["sklearn"],
    "sql": ["mysql", "sqlite", "postgres"],
}


def extract_skills(
    text: str,
    skill_list: Iterable[str] | None = None,
    use_synonyms: bool = False,
) -> list[str]:
    """Extract normalized skills from resume text using boundary-safe regex matching."""
    if not text or not text.strip():
        return []

    text_lower = text.lower()
    target_skills = list(skill_list) if skill_list is not None else SKILLS
    found: set[str] = set()

    for raw_skill in target_skills:
        skill = raw_skill.strip().lower()
        if not skill:
            continue

        candidates = [skill]
        if use_synonyms and skill in SKILL_SYNONYMS:
            candidates.extend(SKILL_SYNONYMS[skill])

        for term in candidates:
            pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
            if re.search(pattern, text_lower):
                found.add(skill)
                break

    return sorted(found)
