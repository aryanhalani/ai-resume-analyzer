"""Claude-powered deep review (optional). Returns None if no key / on failure."""
import json
import os

SYSTEM = """You are a senior technical recruiter and ATS expert. Review the resume honestly and specifically.
Never invent experience. Rewrites must only use facts present in the resume (use [X] placeholders for unknown metrics).
Respond with ONLY valid JSON in this schema:
{"verdict": str, "strengths": [str], "weaknesses": [str],
 "bullet_rewrites": [{"original": str, "improved": str, "why": str}],
 "tailored_summary": str, "keyword_advice": [str], "interview_questions": [str]}"""


def llm_review(text: str, jd: str, facts: dict, api_key: str | None = None):
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        prompt = (f"RESUME:\n{text[:12000]}\n\nJOB DESCRIPTION:\n{jd[:6000] or 'Not provided'}\n\n"
                  f"AUTOMATED FINDINGS: overall={facts['overall']}, impact={facts['impact']}, ats={facts['ats']}, "
                  f"missing_skills={facts.get('missing_skills', [])}\n"
                  f"UNQUANTIFIED BULLETS (rewrite up to 5): {facts['unquantified'][:8]}")
        msg = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            max_tokens=2500, system=SYSTEM, messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(b.text for b in msg.content if b.type == "text")
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception as e:  # network, auth, bad JSON...
        return {"error": str(e)}
