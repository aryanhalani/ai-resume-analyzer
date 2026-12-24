import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analyzer import db
from analyzer.llm import llm_review
from analyzer.parser import extract_text
from analyzer.scoring import analyze

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")
db.init()

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Anthropic API key (optional)", type="password",
                            help="Needed only for the AI deep review. Rule-based analysis works without it.")
    use_llm = st.toggle("AI deep review (Claude)", value=True)
    use_emb = st.toggle("Sentence-embedding matching", value=False,
                        help="Needs `pip install sentence-transformers`. Falls back to TF-IDF.")
    st.caption("Score = 35% keyword + 25% semantic + 20% impact + 20% ATS (with JD). "
               "Without JD: 40% ATS + 35% impact + 25% skill breadth.")


def radar(res):
    labels = ["Impact", "ATS", "Skill breadth"]
    vals = [res["impact"], res["ats"], res["breadth"]]
    if res["has_jd"]:
        labels += ["Keyword match", "Semantic fit"]
        vals += [res["keyword"], res["semantic"]]
    fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=labels + labels[:1], fill="toself"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), showlegend=False, height=380,
                      margin=dict(l=40, r=40, t=20, b=20))
    return fig


def show(res, review, filename):
    c = st.columns(5 if res["has_jd"] else 4)
    c[0].metric("Overall", f"{res['overall']}/100")
    c[1].metric("Impact", res["impact"])
    c[2].metric("ATS", res["ats"])
    if res["has_jd"]:
        c[3].metric("Keyword match", f"{res['keyword']}%")
        c[4].metric(f"Semantic ({res['semantic_method']})", res["semantic"])
    else:
        c[3].metric("Skills found", len(res["skills"]))

    left, right = st.columns([1, 1])
    left.plotly_chart(radar(res), use_container_width=True)
    with right:
        st.subheader("Skills detected")
        for cat, items in res["skills_by_category"].items():
            st.markdown(f"**{cat}:** " + ", ".join(items))
        if res["has_jd"]:
            st.success("Matched: " + (", ".join(res["matched_skills"]) or "none"))
            st.error("Missing from resume: " + (", ".join(res["missing_skills"]) or "none"))

    t1, t2, t3 = st.tabs(["ATS checklist", "Weak bullets", "Improvement tips"])
    with t1:
        for ch in res["ats_checks"]:
            st.write(("✅ " if ch["ok"] else "❌ ") + ch["check"] + ("" if ch["ok"] else f" — {ch['tip']}"))
    with t2:
        st.caption("Bullets without any number/metric:")
        for b in res["unquantified"]:
            st.write("• " + b)
    with t3:
        for t in res["tips"]:
            st.write("• " + t)

    if review:
        st.divider()
        st.subheader("🤖 AI deep review")
        if "error" in review:
            st.warning(f"AI review unavailable: {review['error']}")
        else:
            st.info(review.get("verdict", ""))
            a, b = st.columns(2)
            a.markdown("**Strengths**\n" + "\n".join(f"- {x}" for x in review.get("strengths", [])))
            b.markdown("**Weaknesses**\n" + "\n".join(f"- {x}" for x in review.get("weaknesses", [])))
            st.markdown("**Bullet rewrites**")
            for r in review.get("bullet_rewrites", []):
                with st.expander(r["original"][:90] + "..."):
                    st.write("**Improved:** " + r["improved"])
                    st.caption(r["why"])
            if review.get("tailored_summary"):
                st.markdown("**Tailored summary**")
                st.code(review["tailored_summary"], language=None)
            st.markdown("**Likely interview questions**\n" + "\n".join(f"- {q}" for q in review.get("interview_questions", [])))
    st.download_button("⬇ Download JSON report", json.dumps({"analysis": res, "ai_review": review}, indent=2),
                       file_name=f"{filename}_report.json")


st.title("📄 AI Resume Analyzer & ATS Optimizer")
tab_a, tab_r, tab_h = st.tabs(["Analyze resume", "Rank candidates (recruiter)", "History"])

with tab_a:
    up = st.file_uploader("Upload resume", type=["pdf", "docx", "txt"], key="single")
    jd = st.text_area("Job description (optional, enables match scoring)", height=160)
    if st.button("Analyze", type="primary", disabled=up is None):
        text, pages = extract_text(up.getvalue(), up.name)
        if len(text) < 100:
            st.error("Could not read text. If this is a scanned PDF, OCR is needed.")
        else:
            with st.spinner("Analyzing..."):
                res = analyze(text, pages, jd, use_emb)
                review = llm_review(text, jd, res, api_key or None) if use_llm else None
                db.save(up.name, res)
            st.session_state["last"] = (res, review, up.name)
    if "last" in st.session_state:
        show(*st.session_state["last"])

with tab_r:
    files = st.file_uploader("Upload multiple resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="multi")
    jd2 = st.text_area("Job description (required)", height=140, key="jd2")
    if st.button("Rank", disabled=not (files and jd2.strip())):
        rows = []
        for f in files:
            text, pages = extract_text(f.getvalue(), f.name)
            r = analyze(text, pages, jd2, use_emb)
            rows.append({"Candidate": f.name, "Overall": r["overall"], "Keyword": r["keyword"],
                         "Semantic": r["semantic"], "Impact": r["impact"], "ATS": r["ats"],
                         "Missing skills": ", ".join(r["missing_skills"][:6])})
            db.save(f.name, r)
        df = pd.DataFrame(rows).sort_values("Overall", ascending=False).reset_index(drop=True)
        st.dataframe(df, use_container_width=True)
        st.plotly_chart(go.Figure(go.Bar(x=df["Candidate"], y=df["Overall"])), use_container_width=True)

with tab_h:
    rows = db.history()
    if rows:
        df = pd.DataFrame(rows, columns=["Time", "File", "Overall", "Keyword", "Semantic", "Impact", "ATS"])
        st.dataframe(df, use_container_width=True)
        st.line_chart(df.set_index("Time")["Overall"])
    else:
        st.write("No analyses yet.")
