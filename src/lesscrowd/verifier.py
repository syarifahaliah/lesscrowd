"""Verification layer: every figure and job ID in an answer must be traceable to the data.

1. Re-run every SQL query in the agent trace and confirm the rows are identical (recompute).
2. Extract every number (counts, %, $, decimals) and every job ID from the draft answer.
3. A number is VERIFIED if it matches a value returned by a tool (or a percentage of two such
   values, or a value in the user's own message) within rounding tolerance.
4. A job ID must exist in the database; a Low/Medium/High label next to it must match the stored prediction.
5. Unverified sentences are removed, wrong levels are corrected, and the check is logged (logs/verification.jsonl).
"""
import itertools
import json
import re
import sqlite3
import time

from . import config as C
from .sql_tool import run_sql

NUM_RX = re.compile(r"(?<![\w.])\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?[kK]?%?|(?<![\w.])\$?\d+(?:\.\d+)?[kK]?%?")
CURRENCY_RX = re.compile(r"(?i)\b(RM|MYR|USD)(?=\d)")


def normalize_numbers(text):
    """'RM3,233.33' -> 'RM 3,233.33' so the number is read as 3233.33, not 233.33."""
    return CURRENCY_RX.sub(r"\1 ", text)


LIST_MARKER_RX = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+", re.M)
JOB_ID_RX = re.compile(r"\b\d{7,12}\b")
LEVEL_RX = re.compile(r"\b(Low|Medium|High)\b")
SAFE_YEARS = {2023, 2024}


def _to_float(tok):
    t = tok.replace("$", "").replace(",", "").replace("%", "")
    mult = 1000 if t.lower().endswith("k") else 1
    return float(t.rstrip("kK")) * mult


SKIP_KEYS = {"sql", "attempts", "question", "columns", "error", "retrieval", "url", "note", "model", "thought"}


def _numbers_in(obj, out):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        for tok in NUM_RX.findall(JOB_ID_RX.sub(" ", obj)):
            try:
                out.add(_to_float(tok))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in SKIP_KEYS:
                _numbers_in(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers_in(v, out)


def allowed_numbers(observations, user_text=""):
    """Numbers the answer may use: tool values, the user's own numbers, and a/b percentages
    computed from two values in the SAME result row (e.g. 53 of 121 -> 43.8%)."""
    vals = set()
    _numbers_in(observations, vals)
    _numbers_in(user_text, vals)
    vals |= {round(v * 100, 1) for v in list(vals) if 0 < v <= 1}      # 0.42 -> 42%
    for obs in observations:
        if isinstance(obs, dict) and isinstance(obs.get("rows"), list):
            for row in obs["rows"]:
                nums = [float(x) for x in row if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0]
                for a, b in itertools.permutations(nums, 2):
                    if a <= b:
                        vals.add(round(100 * a / b, 1))
    return vals


def _matches(x, allowed, is_pct):
    tol_abs = 0.6 if is_pct or x != int(x) else 0.5
    return any(abs(x - a) <= max(tol_abs, 0.005 * abs(a)) for a in allowed)


def _split_units(text):
    """Sentence/line units so a failing figure removes only its own sentence."""
    units = []
    for line in text.split("\n"):
        m = LIST_MARKER_RX.match(line)
        marker, rest = (line[:m.end()], line[m.end():]) if m else ("", line)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", rest)
        parts[0] = marker + parts[0]          # keep "1. " attached to its item, never checked as a figure
        units += parts + ["\n"]
    return units


def verify(answer, trace, user_text="", log=True):
    answer = normalize_numbers(answer)
    report = {"ts": time.time(), "issues": [], "n_numbers": 0, "n_job_ids": 0, "sql_recomputed": 0}
    observations = [s.get("observation") for s in trace]
    # 1) recompute SQL results
    for s in trace:
        obs = s.get("observation") or {}
        if s.get("tool") == "compute_stats" and obs.get("ok"):
            _, rows = run_sql(obs["sql"])
            if rows != obs["rows"]:
                report["issues"].append({"type": "sql_mismatch", "sql": obs["sql"]})
            report["sql_recomputed"] += 1
    allowed = allowed_numbers(observations, user_text)
    con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
    kept = []
    for unit in _split_units(answer):
        if unit == "\n":
            kept.append(unit)
            continue
        body = LIST_MARKER_RX.sub("", unit)
        drop, fixed = False, body
        for jid in set(JOB_ID_RX.findall(body)):
            report["n_job_ids"] += 1
            row = con.execute("SELECT competition_level FROM postings WHERE job_id=?", (int(jid),)).fetchone()
            if row is None:
                report["issues"].append({"type": "unknown_job_id", "value": jid})
                drop = True
            elif row[0] and LEVEL_RX.search(body) and row[0] not in LEVEL_RX.findall(body):
                report["issues"].append({"type": "wrong_level", "job_id": jid, "stated": LEVEL_RX.findall(body),
                                         "actual": row[0]})
                fixed = LEVEL_RX.sub(row[0], fixed, count=1)
        scan = JOB_ID_RX.sub(" ", body)
        for tok in NUM_RX.findall(scan):
            x = _to_float(tok)
            if x in SAFE_YEARS:
                continue
            report["n_numbers"] += 1
            if not _matches(x, allowed, tok.endswith("%")):
                report["issues"].append({"type": "unverified_number", "value": tok, "sentence": body.strip()[:200]})
                drop = True
        if not drop:
            kept.append(unit.replace(body, fixed) if fixed != body else unit)
    con.close()
    text = re.sub(r"[ \t]+\n", "\n", " ".join(kept).replace(" \n ", "\n")).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    n_removed = sum(1 for i in report["issues"] if i["type"] in ("unverified_number", "unknown_job_id"))
    report["n_removed"] = n_removed   # shown as a badge in the app, not inside the answer text
    if not text:
        text = ("I could not verify the figures for that answer against the data, so I left them out. "
                "Please try asking in a different way.")
    report["verified"] = not report["issues"]
    report["n_issues"] = len(report["issues"])
    if log:
        with open(C.LOGS_DIR / "verification.jsonl", "a") as f:
            f.write(json.dumps({**report, "draft": answer[:2000]}) + "\n")
    return text, report
