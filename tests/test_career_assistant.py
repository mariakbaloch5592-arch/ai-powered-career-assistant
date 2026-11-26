"""Unit and integration tests for AI-Powered Career Assistant."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.benchmark import BENCHMARK_CASES
from src.matcher import evaluate_ranking, recommend_jobs, split_skills
from src.resume_parser import detect_sections, read_resume_bytes
from src.skills import extract_skills

ROOT = Path(__file__).resolve().parent.parent


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page text PDF in memory for testing pypdf."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def test_extract_skills_baseline_sanity():
    assert extract_skills("I use Python and pandas") == ["pandas", "python"]
    assert extract_skills("") == []
    assert extract_skills("Cooking and painting only") == []


def test_extract_skills_word_boundaries_and_synonyms():
    # "javascript" should not trigger "java" (not in list), "sql" shouldn't match inside "nosqlx"
    assert extract_skills("Built a project with nosqlx") == []
    assert extract_skills("Experience in predictive modelling", use_synonyms=True) == ["machine learning"]


def test_read_resume_bytes_txt_and_pdf():
    txt_text = read_resume_bytes("sample.txt", b"Python and SQL developer")
    assert "Python" in txt_text

    pdf_bytes = _build_minimal_pdf("Python SQL and Streamlit")
    pdf_text = read_resume_bytes("resume.pdf", pdf_bytes)
    assert "Python" in pdf_text
    assert extract_skills(pdf_text) == ["python", "sql", "streamlit"]


def test_detect_sections():
    sample = (ROOT / "sample_resume.txt").read_text(encoding="utf-8")
    sections = detect_sections(sample)
    assert "Skills" in sections
    assert "Projects" in sections
    assert "Education" in sections


def test_recommend_jobs_scores_and_ranking():
    jobs_df = pd.read_csv(ROOT / "jobs.csv")
    recs = recommend_jobs(["python", "sql"], jobs_df)
    assert len(recs) == len(jobs_df)
    assert recs["match_score"].between(0, 100).all()
    assert recs["match_score"].is_monotonic_decreasing

    # Hybrid mode should also produce valid bounded scores
    hybrid = recommend_jobs(
        ["python", "openai", "langchain"],
        jobs_df,
        resume_text="Built RAG LLM prototypes with OpenAI, LangChain, Gemini, and Streamlit.",
        semantic_weight=0.3,
    )
    assert hybrid["match_score"].between(0, 100).all()
    assert hybrid.iloc[0]["job_title"] in {"Generative AI Engineer (Junior)", "AI Automation Trainee"}


def test_split_skills_and_empty_jobs():
    assert split_skills(" Python, SQL , , Git ") == ["python", "sql", "git"]
    empty_recs = recommend_jobs(["python"], pd.DataFrame(columns=["job_title", "company", "location", "required_skills", "description"]))
    assert empty_recs.empty


def test_evaluation_metrics():
    jobs_df = pd.read_csv(ROOT / "jobs.csv")
    metrics = evaluate_ranking(BENCHMARK_CASES, jobs_df, extract_skills, k=3, semantic_weight=0.3, use_synonyms=True)
    assert 0.0 <= metrics["precision_at_k"] <= 1.0
    assert 0.0 <= metrics["recall_at_k"] <= 1.0
    assert metrics["precision_at_k"] >= 0.5
