"""Smoke tests (no LLM needed). Run:  python -m pytest tests -q   or   python tests/test_pipeline.py"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("LESSCROWD_LLM", "stub")

from lesscrowd import config as C
from lesscrowd.sql_tool import SQLValidationError, run_sql, validate_sql
from lesscrowd.verifier import verify


def _stats_trace():
    sql = ("SELECT COUNT(DISTINCT p.job_id) AS total, COUNT(DISTINCT CASE WHEN s.skill='SQL' THEN p.job_id END) AS k "
           "FROM pool p LEFT JOIN job_skills s ON s.job_id=p.job_id WHERE p.remote=1")
    cols, rows = run_sql(validate_sql(sql))
    return [{"tool": "compute_stats", "observation": {"ok": True, "sql": validate_sql(sql), "columns": cols, "rows": rows}}], rows[0]


def test_sql_guard():
    for bad in ["DROP TABLE postings", "SELECT 1; DELETE FROM postings", "PRAGMA table_info(postings)"]:
        try:
            validate_sql(bad)
            raise AssertionError(f"accepted: {bad}")
        except SQLValidationError:
            pass
    assert "LIMIT" in validate_sql("SELECT COUNT(*) FROM pool")


def test_verifier_accepts_traceable_numbers():
    trace, (total, k) = _stats_trace()
    pct = round(100 * k / total, 1)
    ans = f"{k} of {total} remote early-career data jobs mention SQL ({pct}%)."
    text, rep = verify(ans, trace, log=False)
    assert rep["verified"], rep
    assert text.startswith(str(k))


def test_verifier_removes_invented_numbers():
    trace, (total, k) = _stats_trace()
    ans = f"There are {total} remote jobs. About 83% of them need SQL. Good luck!"
    text, rep = verify(ans, trace, log=False)
    assert not rep["verified"] and "83%" not in text and str(total) in text and "Good luck" in text


def test_verifier_checks_job_ids_and_levels():
    import sqlite3
    con = sqlite3.connect(C.DB_PATH)
    jid, lvl = con.execute("SELECT job_id, competition_level FROM pool WHERE competition_level='Low' LIMIT 1").fetchone()
    con.close()
    text, rep = verify(f"- [High] Data Analyst (job_id {jid})\n- [Low] Fake job (job_id 1234567890)", [], log=False)
    types = {i["type"] for i in rep["issues"]}
    assert "wrong_level" in types and "unknown_job_id" in types
    assert "[Low]" in text and "1234567890" not in text


def test_agent_with_stub():
    from lesscrowd.agent import LessCrowdAgent
    from lesscrowd.memory import Memory
    mem_path = C.EVAL_DIR / "test_memory.db"
    if mem_path.exists():
        mem_path.unlink()
    a = LessCrowdAgent(memory=Memory(mem_path))
    r = a.answer("I know SQL and Python", "t", "t")
    assert r["trace"][0]["tool"] == "update_profile"
    r = a.answer("Recommend me less crowded data analyst jobs", "t", "t")
    assert [s["tool"] for s in r["trace"]] == ["recall_profile", "search_jobs"] and r["jobs"]
    assert r["verification"]["verified"]
    r = a.answer("What percentage of remote entry-level data jobs mention SQL?", "t", "t")
    assert r["trace"][0]["tool"] == "compute_stats" and r["verification"]["verified"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
