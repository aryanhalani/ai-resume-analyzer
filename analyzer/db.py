"""SQLite score history."""
import json
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path


def _resolve_db_path() -> str:
    """Absolute path inside the project; falls back to the temp dir if not writable."""
    for base in (Path(__file__).resolve().parent.parent / "data",
                 Path(tempfile.gettempdir()) / "resume_analyzer"):
        try:
            base.mkdir(parents=True, exist_ok=True)
            probe = base / ".write_test"
            probe.write_text("ok")
            probe.unlink()
            return str(base / "history.db")
        except OSError:
            continue
    return ":memory:"  # last resort: history lost on restart, but app still runs


DB = _resolve_db_path()


def _conn():
    return sqlite3.connect(DB)


def init():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS analyses(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, filename TEXT, overall REAL,
            keyword REAL, semantic REAL, impact REAL, ats REAL, payload TEXT)""")


def save(filename: str, res: dict):
    with _conn() as c:
        c.execute("INSERT INTO analyses(ts,filename,overall,keyword,semantic,impact,ats,payload) VALUES(?,?,?,?,?,?,?,?)",
                  (datetime.now().strftime("%Y-%m-%d %H:%M"), filename, res["overall"], res.get("keyword"),
                   res.get("semantic"), res["impact"], res["ats"], json.dumps(res)))


def history():
    with _conn() as c:
        return c.execute("SELECT ts,filename,overall,keyword,semantic,impact,ats FROM analyses ORDER BY id").fetchall()
