"""Hybrid scoring engine: keyword + semantic + impact + ATS."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .parser import contact_info, extract_bullets, split_sections
from .skills import find_skills, group_by_category

STRONG_VERBS = {
    "analyzed", "built", "developed", "designed", "implemented", "automated", "reduced", "increased",
    "improved", "created", "led", "optimized", "delivered", "identified", "uncovered", "engineered",
    "cleaned", "transformed", "priced", "found", "highlighted", "deployed", "launched", "achieved",
}
WEAK_PHRASES = ["responsible for", "worked on", "helped", "assisted", "involved in", "duties included",
                "gained hands-on", "understood", "completed"]
_NUM = re.compile(r"\d|%|\$")
_model = None


def semantic_score(resume: str, jd: str, use_embeddings: bool = False):
    """Cosine similarity, normalised to 0-100. Falls back to TF-IDF if embeddings unavailable."""
    global _model
    if use_embeddings:
        try:
            from sentence_transformers import SentenceTransformer, util
            _model = _model or SentenceTransformer("all-MiniLM-L6-v2")
            e = _model.encode([resume, jd], convert_to_tensor=True)
            raw = float(util.cos_sim(e[0], e[1]))
            return max(0, min(100, (raw - 0.15) / 0.6 * 100)), "sentence-embeddings"
        except Exception:
            pass
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    m = vec.fit_transform([resume, jd])
    raw = float(cosine_similarity(m[0], m[1])[0][0])
    return min(100, raw * 250), "tf-idf"


def impact_analysis(text: str):
    bullets = extract_bullets(text)
    if not bullets:
        return 0, [], []
    quant = [b for b in bullets if _NUM.search(b)]
    strong = [b for b in bullets if b.split()[0].lower().strip(",.") in STRONG_VERBS]
    weak = [b for b in bullets if any(w in b.lower() for w in WEAK_PHRASES)]
    score = 100 * (0.6 * len(quant) / len(bullets) + 0.4 * len(strong) / len(bullets))
    score = max(0, min(100, score - 5 * len(weak)))
    unquantified = [b for b in bullets if b not in quant]
    return score, unquantified, weak


def ats_checks(text: str, pages: int, sections: dict, contact: dict):
    words = len(text.split())
    checks = [
        ("Email present", contact["email"], "Add a professional email."),
        ("Phone present", contact["phone"], "Add a phone number."),
        ("LinkedIn / profile link", contact["linkedin"], "Add your LinkedIn URL."),
        ("GitHub / portfolio link", contact["portfolio"], "Add GitHub or portfolio link."),
        ("Summary section", "summary" in sections, "Add a 2-3 line professional summary."),
        ("Skills section", "skills" in sections, "Add a clearly labelled SKILLS section."),
        ("Education section", "education" in sections, "Add an EDUCATION section."),
        ("Projects or experience", "projects" in sections or "experience" in sections,
         "Add PROJECTS / EXPERIENCE with bullet points."),
        ("Length (1-2 pages)", pages <= 2, "Keep the resume within 2 pages."),
        ("Word count (250-900)", 250 <= words <= 900, f"Currently {words} words; aim for 250-900."),
        ("Dates present", bool(re.search(r"(19|20)\d{2}", text)), "Add dates to education/experience."),
    ]
    score = 100 * sum(ok for _, ok, _ in checks) / len(checks)
    return score, [{"check": n, "ok": ok, "tip": t} for n, ok, t in checks]


def rule_based_tips(res: dict) -> list:
    tips = [c["tip"] for c in res["ats_checks"] if not c["ok"]]
    if res["unquantified"]:
        tips.append(f"{len(res['unquantified'])} bullets have no numbers. Add metrics (%, $, counts, time saved).")
    if res["weak_bullets"]:
        tips.append("Replace weak phrases (responsible for / worked on / helped) with strong action verbs.")
    if res.get("missing_skills"):
        tips.append("Add (only if true) these JD skills: " + ", ".join(res["missing_skills"][:8]))
    return tips


def analyze(text: str, pages: int = 1, jd: str = "", use_embeddings: bool = False) -> dict:
    sections, contact = split_sections(text), contact_info(text)
    r_skills = find_skills(text)
    imp, unquantified, weak = impact_analysis(text)
    ats, checks = ats_checks(text, pages, sections, contact)
    res = {
        "skills": r_skills, "skills_by_category": group_by_category(r_skills),
        "impact": round(imp, 1), "ats": round(ats, 1), "ats_checks": checks,
        "unquantified": unquantified, "weak_bullets": weak, "sections": list(sections),
        "has_jd": bool(jd.strip()),
    }
    breadth = min(100, len(r_skills) * 6)
    res["breadth"] = round(breadth, 1)
    if jd.strip():
        j_skills = find_skills(jd)
        matched = sorted(set(r_skills) & set(j_skills))
        missing = sorted(set(j_skills) - set(r_skills))
        kw = 100 * len(matched) / len(j_skills) if j_skills else 0
        sem, method = semantic_score(text, jd, use_embeddings)
        res.update(keyword=round(kw, 1), semantic=round(sem, 1), semantic_method=method,
                   matched_skills=matched, missing_skills=missing, jd_skills=j_skills)
        res["overall"] = round(0.35 * kw + 0.25 * sem + 0.20 * imp + 0.20 * ats, 1)
    else:
        res["overall"] = round(0.40 * ats + 0.35 * imp + 0.25 * breadth, 1)
    res["tips"] = rule_based_tips(res)
    return res
