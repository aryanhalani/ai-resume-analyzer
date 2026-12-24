"""FastAPI backend + static frontend.  Run: uvicorn server:app --reload"""
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from analyzer import db
from analyzer.llm import llm_review
from analyzer.parser import extract_text
from analyzer.scoring import analyze

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="ResumeIQ")
db.init()


def _read(f: UploadFile):
    text, pages = extract_text(f.file.read(), f.filename or "resume.txt")
    if len(text) < 100:
        raise HTTPException(422, f"Could not read text from {f.filename} (scanned PDF? OCR needed).")
    return text, pages


@app.post("/api/analyze")
def analyze_resume(file: UploadFile = File(...), jd: str = Form(""),
                   use_llm: bool = Form(True), api_key: str = Form("")):
    text, pages = _read(file)
    res = analyze(text, pages, jd)
    review = llm_review(text, jd, res, api_key or None) if use_llm else None
    db.save(file.filename, res)
    return {"filename": file.filename, "analysis": res, "review": review}


@app.post("/api/rank")
def rank(files: list[UploadFile] = File(...), jd: str = Form(...)):
    rows = []
    for f in files:
        text, pages = _read(f)
        r = analyze(text, pages, jd)
        db.save(f.filename, r)
        rows.append({"name": f.filename, "overall": r["overall"], "keyword": r["keyword"], "semantic": r["semantic"],
                     "impact": r["impact"], "ats": r["ats"], "missing": r["missing_skills"][:6]})
    return sorted(rows, key=lambda x: -x["overall"])


@app.get("/api/history")
def history():
    keys = ["time", "file", "overall", "keyword", "semantic", "impact", "ats"]
    return [dict(zip(keys, r)) for r in reversed(db.history())][:50]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
