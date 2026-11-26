"""AI-Powered Career Assistant — Interactive Streamlit Dashboard."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from src.benchmark import BENCHMARK_CASES
from src.matcher import evaluate_ranking, recommend_jobs, split_skills
from src.resume_parser import detect_sections, read_resume
from src.skills import SKILLS, extract_skills

APP_DIR = Path(__file__).resolve().parent
JOBS_PATH = APP_DIR / "jobs.csv"
SAMPLE_RESUME_PATH = APP_DIR / "sample_resume.txt"

st.set_page_config(
    page_title="AI Career Assistant",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_jobs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_sample_resume(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _compute_top_missing_skills(results_df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for raw in results_df["missing_skills"]:
        if isinstance(raw, str) and raw != "None":
            for skill in split_skills(raw):
                counter[skill] += 1
    if not counter:
        return pd.DataFrame(columns=["Skill", "Roles Requiring It"])
    rows = [{"Skill": skill, "Roles Requiring It": count} for skill, count in counter.most_common(top_n)]
    return pd.DataFrame(rows)


def _render_sidebar(jobs_df: pd.DataFrame) -> dict:
    st.sidebar.header("⚙️ Configuration")

    mode = st.sidebar.radio(
        "Matching Engine",
        options=["Keyword Baseline (v1)", "Hybrid (Keyword + TF-IDF Semantic)"],
        help="Keyword Baseline uses transparent exact skill overlap. Hybrid blends overlap with TF-IDF cosine similarity.",
    )
    semantic_weight = 0.0
    use_synonyms = False
    if mode.startswith("Hybrid"):
        semantic_weight = st.sidebar.slider(
            "TF-IDF Semantic Weight",
            min_value=0.1,
            max_value=0.6,
            value=0.3,
            step=0.05,
        )
        use_synonyms = st.sidebar.checkbox("Enable skill synonym matching", value=True)

    st.sidebar.divider()
    st.sidebar.subheader("🔍 Filter Demo Roles")
    locations = sorted(jobs_df["location"].dropna().unique().tolist())
    selected_locations = st.sidebar.multiselect("Location", options=locations, default=locations)

    job_types = (
        sorted(jobs_df["job_type"].dropna().unique().tolist())
        if "job_type" in jobs_df.columns
        else []
    )
    selected_types = (
        st.sidebar.multiselect("Job Type", options=job_types, default=job_types)
        if job_types
        else []
    )

    st.sidebar.divider()
    custom_skills_raw = st.sidebar.text_input(
        "Add custom skills (comma-separated)",
        placeholder="e.g. kubernetes, graphql, redis",
    )
    custom_skills = split_skills(custom_skills_raw)

    st.sidebar.divider()
    st.sidebar.caption(
        "🔒 **Privacy Notice:** Uploaded resumes are processed in memory only and never stored or sent to external APIs."
    )

    return {
        "mode": mode,
        "semantic_weight": semantic_weight,
        "use_synonyms": use_synonyms,
        "selected_locations": selected_locations,
        "selected_types": selected_types,
        "custom_skills": custom_skills,
    }


def main() -> None:
    st.title("🎯 AI-Powered Career Assistant")
    st.markdown(
        "Upload a **PDF or TXT resume** (or load the built-in sample) to extract skills, "
        "estimate transparent match scores against demo job profiles, identify skill gaps, and export recommendations."
    )

    try:
        jobs_df = load_jobs(JOBS_PATH)
    except Exception:
        st.error("`jobs.csv` was not found or could not be read. Place it beside `app.py`.")
        st.stop()

    cfg = _render_sidebar(jobs_df)

    # Filter job profiles
    filtered_jobs = jobs_df[jobs_df["location"].isin(cfg["selected_locations"])]
    if "job_type" in filtered_jobs.columns and cfg["selected_types"]:
        filtered_jobs = filtered_jobs[filtered_jobs["job_type"].isin(cfg["selected_types"])]

    # Resume input section
    col_upload, col_demo = st.columns([3, 1])
    with col_upload:
        uploaded = st.file_uploader(
            "Upload your resume (.pdf or .txt — remove sensitive PII like phone/address before public demos)",
            type=["pdf", "txt"],
        )
    with col_demo:
        st.write("")
        st.write("")
        if st.button("📄 Load Sample Resume", width="stretch"):
            st.session_state["use_sample_resume"] = True

    if uploaded is not None:
        st.session_state["use_sample_resume"] = False
        raw_text = read_resume(uploaded)
        source_label = f"Uploaded file: `{uploaded.name}`"
    elif st.session_state.get("use_sample_resume", False) and SAMPLE_RESUME_PATH.exists():
        raw_text = load_sample_resume(SAMPLE_RESUME_PATH)
        source_label = "Demo sample (`sample_resume.txt`)"
    else:
        raw_text = ""
        source_label = ""

    tab_match, tab_inspector, tab_eval = st.tabs(
        ["📊 Job Recommendations", "📝 Resume Inspector & Skill Gaps", "🧪 Evaluation & Responsible AI"]
    )

    if not raw_text.strip():
        with tab_match:
            if uploaded is not None:
                st.warning(
                    "No readable text was found in this file. If it is a scanned/image-only PDF, "
                    "please use a text-based PDF or TXT file."
                )
            else:
                st.info("Upload a PDF or TXT resume above, or click **📄 Load Sample Resume** to begin.")
        with tab_inspector:
            st.info("Upload or load a sample resume to inspect extracted sections and skill gaps.")
    else:
        st.caption(f"Active input: {source_label}")
        effective_skills_dict = list(dict.fromkeys(SKILLS + cfg["custom_skills"]))

        with tab_inspector:
            st.subheader("Review & Refine Extracted Text")
            st.caption("Edit the extracted text below if PDF parsing missed formatting; matching updates automatically.")
            reviewed_text = st.text_area(
                "Extracted Resume Text",
                value=raw_text,
                height=220,
                label_visibility="collapsed",
            )
            sections = detect_sections(reviewed_text)
            if sections:
                st.subheader("Detected Resume Sections")
                for sec_name, sec_body in sections.items():
                    with st.expander(sec_name, expanded=(sec_name in {"Skills", "Projects"})):
                        st.text(sec_body)
        # Note: text_area returns reviewed_text even on first render
        found_skills = extract_skills(
            reviewed_text,
            skill_list=effective_skills_dict,
            use_synonyms=cfg["use_synonyms"],
        )

        if filtered_jobs.empty:
            with tab_match:
                st.warning("No roles match the selected sidebar filters. Adjust Location or Job Type filters.")
        else:
            results = recommend_jobs(
                found_skills,
                filtered_jobs,
                resume_text=reviewed_text,
                semantic_weight=cfg["semantic_weight"],
            )

            with tab_match:
                best_score = int(results.iloc[0]["match_score"]) if len(results) else 0
                avg_score = round(float(results["match_score"].mean()), 1) if len(results) else 0.0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Top Profile Match", f"{best_score}%")
                m2.metric("Skills Detected", len(found_skills))
                m3.metric("Demo Roles Evaluated", len(results))
                m4.metric("Average Match", f"{avg_score}%")

                st.subheader("Detected Skills")
                if found_skills:
                    st.markdown(" ".join(f"`{skill}`" for skill in found_skills))
                else:
                    st.info("No skills from the current dictionary were detected. Try adding custom skills in the sidebar.")

                st.subheader("Recommended Job Profiles (Demo Dataset)")
                display_cols = [
                    "job_title",
                    "company",
                    "location",
                    "job_type",
                    "match_score",
                    "keyword_score",
                ]
                if cfg["semantic_weight"] > 0:
                    display_cols.append("semantic_score")
                display_cols.extend(["matched_skills", "missing_skills"])

                display_df = results[display_cols].rename(
                    columns={
                        "job_title": "Job Title",
                        "company": "Company",
                        "location": "Location",
                        "job_type": "Type",
                        "match_score": "Match %",
                        "keyword_score": "Keyword %",
                        "semantic_score": "TF-IDF %",
                        "matched_skills": "Matched Skills",
                        "missing_skills": "Skills to Learn",
                    }
                )
                st.dataframe(display_df, width="stretch", hide_index=True)

                st.subheader("Match Score Comparison")
                chart_df = results[["job_title", "match_score"]].set_index("job_title")
                st.bar_chart(chart_df)

                with st.expander("Role-by-Role Details"):
                    for _, row in results.iterrows():
                        st.markdown(
                            f"**{row['job_title']}** — {row['company']} ({row['location']}) · **{row['match_score']}% match**"
                        )
                        st.caption(row["description"])
                        st.write(f"- ✅ **Matched:** {row['matched_skills']}")
                        st.write(f"- 📚 **Skills to learn:** {row['missing_skills']}")
                        st.divider()

                csv_bytes = display_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Recommendations CSV",
                    data=csv_bytes,
                    file_name="career_recommendations.csv",
                    mime="text/csv",
                )
                st.caption(
                    "Demo only: scores measure skill/text overlap against sample roles, not real ATS or hiring probabilities."
                )

            with tab_inspector:
                st.subheader("Top Skills to Learn Across Filtered Roles")
                gaps_df = _compute_top_missing_skills(results)
                if gaps_df.empty:
                    st.success("Great coverage! No missing skills across the filtered demo roles.")
                else:
                    st.dataframe(gaps_df, width="stretch", hide_index=True)

    with tab_eval:
        st.subheader("Offline Evaluation Benchmark (Precision@3 & Recall@3)")
        st.write(
            "Evaluated on 4 synthetic labeled resume/role test cases comparing pure **Keyword Baseline** "
            "against **Hybrid (Keyword + TF-IDF + Synonyms)**."
        )

        baseline_metrics = evaluate_ranking(
            BENCHMARK_CASES,
            jobs_df,
            extract_fn=extract_skills,
            k=3,
            semantic_weight=0.0,
            use_synonyms=False,
        )
        hybrid_metrics = evaluate_ranking(
            BENCHMARK_CASES,
            jobs_df,
            extract_fn=extract_skills,
            k=3,
            semantic_weight=0.3,
            use_synonyms=True,
        )

        eval_df = pd.DataFrame(
            [
                {
                    "Strategy": "Keyword Baseline (v1)",
                    "Precision@3": baseline_metrics["precision_at_k"],
                    "Recall@3": baseline_metrics["recall_at_k"],
                    "Test Cases": baseline_metrics["cases"],
                },
                {
                    "Strategy": "Hybrid (Keyword + TF-IDF + Synonyms)",
                    "Precision@3": hybrid_metrics["precision_at_k"],
                    "Recall@3": hybrid_metrics["recall_at_k"],
                    "Test Cases": hybrid_metrics["cases"],
                },
            ]
        )
        st.dataframe(eval_df, width="stretch", hide_index=True)

        st.subheader("Privacy, Fairness & Responsible AI Principles")
        st.markdown(
            """
            - **Learning & portfolio aid only:** Match percentages reflect transparent skill overlap (and optional TF-IDF similarity), **not** hiring probability or ATS scoring.
            - **Human in the loop:** Missing skills highlight learning opportunities rather than disqualifying candidates.
            - **No sensitive attributes:** Never infer or evaluate age, gender, ethnicity, religion, or disability.
            - **Privacy first:** Do not store uploaded resumes or publish personal details (phone, home address, CNIC) in public demos.
            - **Demo job records:** `jobs.csv` contains demonstration profiles, not live job vacancies.
            """
        )


if __name__ == "__main__":
    main()
