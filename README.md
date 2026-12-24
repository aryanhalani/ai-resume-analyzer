# AI Resume Analyzer & ATS Optimizer

Streamlit app that parses a resume (PDF/DOCX), scores it against a job description and gives AI feedback.

## Features
- PDF/DOCX parsing, section + contact detection
- Skill taxonomy (alias-aware) with matched / missing skill gap vs JD
- Hybrid score: keyword + semantic (TF-IDF or sentence-embeddings) + impact (metrics, action verbs) + ATS checks
- Claude deep review: bullet rewrites, tailored summary, interview questions (optional API key)
- Recruiter mode: rank multiple resumes for one JD
- SQLite score history, JSON report export

## Run
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=your_key   # optional
    streamlit run app.py
