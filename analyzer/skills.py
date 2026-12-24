"""Skill taxonomy with alias handling (word-boundary matching)."""
import re

TAXONOMY = {
    "Programming": "python,sql,java,javascript,typescript,c++,golang,scala,bash,matlab,r programming",
    "Data & Analytics": "pandas,numpy,matplotlib,seaborn,plotly,eda,data cleaning,data visualization,"
        "statistics,hypothesis testing,a/b testing,etl,data modeling,feature engineering,forecasting,"
        "risk analysis,report automation,dashboard",
    "BI & Tools": "power bi,power query,dax,tableau,excel,looker,jupyter notebook,google sheets,git,github",
    "Databases & Cloud": "mysql,postgresql,mongodb,sqlite,snowflake,bigquery,aws,azure,gcp,docker,"
        "kubernetes,spark,airflow,hadoop",
    "ML & AI": "machine learning,deep learning,scikit-learn,tensorflow,pytorch,nlp,computer vision,"
        "generative ai,prompt engineering,llm,rag,langchain,streamlit,fastapi,flask",
    "Soft Skills": "problem solving,communication,team collaboration,leadership,stakeholder management,"
        "presentation,critical thinking",
}
ALIASES = {
    "powerbi": "power bi", "exploratory data analysis": "eda", "dashboards": "dashboard",
    "dashboard building": "dashboard", "genai": "generative ai", "gen ai": "generative ai",
    "ml": "machine learning", "sklearn": "scikit-learn", "postgres": "postgresql",
    "k8s": "kubernetes", "large language model": "llm", "data viz": "data visualization",
    "ab testing": "a/b testing", "teamwork": "team collaboration", "collaboration": "team collaboration",
    "natural language processing": "nlp", "pyspark": "spark",
}

CATEGORY_OF, _patterns = {}, {}
for cat, items in TAXONOMY.items():
    for s in items.split(","):
        CATEGORY_OF[s] = cat
        _patterns[s] = [s]
for alias, canon in ALIASES.items():
    _patterns[canon].append(alias)

_RX = {
    canon: re.compile("|".join(r"(?<![a-z0-9+#])" + re.escape(a) + r"(?![a-z0-9+#])" for a in alts))
    for canon, alts in _patterns.items()
}


def find_skills(text: str) -> list:
    low = text.lower()
    return sorted(c for c, rx in _RX.items() if rx.search(low))


def group_by_category(skills: list) -> dict:
    out = {}
    for s in skills:
        out.setdefault(CATEGORY_OF[s], []).append(s)
    return out
