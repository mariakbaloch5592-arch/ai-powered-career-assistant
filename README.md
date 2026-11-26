# AI-Powered Career Assistant — Resume Skill Extraction & Job Matching

An end-to-end Python, Machine Learning, and Streamlit web application that parses **PDF or TXT resumes**, extracts technical skills, compares them against a demo job dataset, estimates transparent match scores, highlights skill gaps, and exports recommendations as CSV.

> **Disclaimer:** Designed as a learning and portfolio project. `jobs.csv` contains demonstration records (not live vacancies), and match scores represent transparent skill/text overlap — not real ATS scores or hiring decisions.

---

## Features

- **Resume Ingestion (PDF & TXT):** Extracts text from text-based PDFs (`pypdf`) and `.txt` files, with clear warnings for blank/scanned PDFs.
- **Section Detection & Manual Review:** Automatically groups text into `Summary`, `Skills`, `Experience`, `Projects`, `Education`, and `Certifications`, with an editable review box.
- **Two Matching Modes:**
  - **Keyword Baseline (v1):** Exact, explainable boundary-safe skill overlap (`matched / required * 100`).
  - **Hybrid Mode:** Blends keyword overlap + optional skill synonyms with **TF-IDF Cosine Similarity** (`scikit-learn`).
- **Interactive Dashboard:** Filter roles by location/job type, add custom skills dynamically, inspect matched vs. missing skills, visualize score comparisons, and export results to CSV.
- **Offline Evaluation & Testing:** Built-in `Precision@3` and `Recall@3` benchmark tab plus an automated `pytest` suite.
- **Google Colab Notebook:** Includes `Career_Assistant_Project.ipynb` for step-by-step exploration.

---

## Project Structure

```text
.
├── app.py                              # Streamlit interactive dashboard
├── jobs.csv                            # Demo job profiles dataset
├── requirements.txt                    # Python dependencies
├── sample_resume.txt                   # Safe sample resume (no PII)
├── Career_Assistant_Project.ipynb      # Google Colab / Jupyter notebook
├── src/
│   ├── __init__.py
│   ├── benchmark.py                    # Synthetic labeled test cases for eval
│   ├── matcher.py                      # Keyword + TF-IDF matching & Precision@K/Recall@K
│   ├── resume_parser.py                # PDF/TXT extraction & section detection
│   └── skills.py                       # Configurable skill dictionary & synonyms
├── tests/
│   └── test_career_assistant.py        # Pytest unit & integration tests
└── .streamlit/
    └── config.toml                     # Streamlit theme configuration
```

---

## Quick Start (Local)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mariakbaloch5592-arch/ai-powered-career-assistant.git
   cd ai-powered-career-assistant
   ```

2. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Run tests:**
   ```bash
   python -m pytest -v
   ```

4. **Launch the Streamlit dashboard:**
   ```bash
   python -m streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## Deploy Live on Streamlit Community Cloud

1. Push this repository to GitHub (`app.py`, `jobs.csv`, `requirements.txt`, `src/`, `sample_resume.txt`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository and branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy** to get a permanent public URL.

---

## Limitations & Responsible AI

- **Baseline Transparency:** Version 1 uses deterministic keyword overlap; Hybrid mode adds TF-IDF cosine similarity. Neither is a trained hiring model.
- **Privacy First:** Uploaded resumes are processed in memory and not stored. Never upload private resumes containing phone numbers, home addresses, or national IDs to public demos.
- **Fairness:** Missing skills are learning suggestions only, and no protected/sensitive attributes (age, gender, ethnicity, religion, disability) are inferred or used.
- **Future Upgrades:** Connect verified job APIs (respecting terms of service), add OCR (`pytesseract`) for scanned PDFs, or upgrade to `sentence-transformers` embeddings.
