"""Labeled synthetic benchmark cases for Precision@K and Recall@K evaluation."""

BENCHMARK_CASES: list[dict] = [
    {
        "name": "ML & Data Science Student",
        "resume_text": (
            "Worked on predictive modelling with pandas, NumPy, scikit-learn, and Python. "
            "Built dashboards using Streamlit."
        ),
        "relevant_roles": [
            "Machine Learning Intern",
            "NLP Assistant",
            "Deep Learning Research Trainee",
        ],
    },
    {
        "name": "Backend & API Developer",
        "resume_text": (
            "Developed REST APIs with FastAPI, Python, SQL, PostgreSQL, Docker, and Git."
        ),
        "relevant_roles": [
            "Backend Python Developer",
            "Junior Python Developer",
            "MLOps Associate",
        ],
    },
    {
        "name": "GenAI & LLM Prototyper",
        "resume_text": (
            "Created RAG chatbots with Python, OpenAI, Gemini, LangChain, APIs, and Streamlit."
        ),
        "relevant_roles": [
            "Generative AI Engineer (Junior)",
            "AI Automation Trainee",
            "Full-Stack AI Prototyper",
        ],
    },
    {
        "name": "Data & BI Analyst",
        "resume_text": (
            "Analyzed business datasets using SQL, Excel, Power BI, Tableau, pandas, and data cleaning."
        ),
        "relevant_roles": [
            "Business Intelligence Analyst",
            "Data Analyst",
            "Data Engineer Intern",
        ],
    },
]
