"""Evaluation: hallucination rate (plain RAG vs LessCrowd), tool routing, precision@5, rejection.

build_question_set(): 50 test questions; gold answers come from hand-written SQL, independent
of the agent's text-to-SQL, so the agent cannot "grade its own homework".
run_evaluation(): asks every question in both modes with the SAME LLM and scores the answers.
"""
import json
import re
import sqlite3
import time

from . import config as C
from .agent import LessCrowdAgent, plain_rag_answer
from .llm import get_llm
from .memory import Memory
from .verifier import JOB_ID_RX, LIST_MARKER_RX, NUM_RX, SAFE_YEARS, _to_float, normalize_numbers

SKILLS = ["SQL", "Python", "Excel", "Power BI", "Tableau", "Statistics", "Machine Learning", "R", "AWS", "Data Visualization"]


def _q(con, sql):
    return con.execute(sql).fetchall()


def build_question_set(path=C.EVAL_DIR / "questions.json"):
    con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
    qs = []

    MY = C.MARKET == "MY"
    sub_where, sub_words = (" WHERE p.location LIKE '%Kuala Lumpur%'", "entry-level data jobs in Kuala Lumpur") if MY \
        else (" WHERE p.remote = 1", "remote entry-level data jobs")

    def skill_pct(skill, remote):
        w = sub_where if remote else ""
        tot, k = _q(con, f"SELECT COUNT(DISTINCT p.job_id), COUNT(DISTINCT CASE WHEN s.skill='{skill}' THEN p.job_id END) "
                         f"FROM pool p LEFT JOIN job_skills s ON s.job_id=p.job_id{w}")[0]
        return tot, k, round(100 * k / max(tot, 1), 1)

    for i, s in enumerate(SKILLS):                                   # 20 skill-share questions
        for remote in (True, False):
            tot, k, pct = skill_pct(s, remote)
            where = sub_words if remote else "entry-level data jobs"
            phr = ["What percentage of {w} mention {s}?", "How many {w} require {s}, as a percentage?"][i % 2]
            qs.append({"id": f"skill_{s}_{'sub' if remote else 'all'}", "type": "stats", "expected_tool": "compute_stats",
                       "question": phr.format(w=where, s=s), "gold": {"total": tot, "count": k, "percent": pct},
                       "key": "percent"})
    period = "monthly salary in RM" if MY else "yearly salary"
    for remote in (True, False):                                     # salary
        w = sub_where.replace("p.", "") if remote else ""
        n, ns, avg = _q(con, f"SELECT COUNT(*), COUNT(salary_value), ROUND(AVG(salary_value),0) FROM pool{w}")[0]
        qs.append({"id": f"salary_{remote}", "type": "stats", "expected_tool": "compute_stats",
                   "question": f"What is the average {period} of {sub_words if remote else 'entry-level data jobs'}?",
                   "gold": {"total": n, "with_salary": ns, "average": avg}, "key": "average"})
    for remote in (True, False):                                     # counts
        w = sub_where.replace("p.", "") if remote else ""
        n = _q(con, f"SELECT COUNT(*) FROM pool{w}")[0][0]
        qs.append({"id": f"count_{remote}", "type": "stats", "expected_tool": "compute_stats",
                   "question": f"How many {sub_words if remote else 'entry-level data jobs'} are there?",
                   "gold": {"count": n}, "key": "count"})
    for lvl in ("Low", "High"):
        n = _q(con, f"SELECT COUNT(*) FROM pool WHERE competition_level='{lvl}'")[0][0]
        qs.append({"id": f"count_{lvl}", "type": "stats", "expected_tool": "compute_stats",
                   "question": f"How many entry-level data jobs have {lvl.lower()} competition?",
                   "gold": {"count": n}, "key": "count"})
    extra = [
        ("internships", "How many entry-level data jobs are internships?", "SELECT COUNT(*) FROM pool WHERE experience_level='Internship'"),
        ("contract", "How many entry-level data jobs are contract roles?", "SELECT COUNT(*) FROM pool WHERE work_type='Contract'"),
        ("part_time", "How many entry-level data jobs are part-time?", "SELECT COUNT(*) FROM pool WHERE work_type='Part-time'")
        if MY else ("easy_apply", "How many entry-level data jobs offer Easy Apply on LinkedIn?",
                    "SELECT COUNT(*) FROM pool WHERE application_type='SimpleOnsiteApply'"),
        ("with_salary", "How many entry-level data jobs state a salary?", "SELECT COUNT(salary_value) FROM pool"),
        ("max_salary", f"What is the highest {period} among entry-level data jobs?",
         "SELECT ROUND(MAX(salary_value),0) FROM pool"),
    ]
    for key, text, sql in extra:
        qs.append({"id": key, "type": "stats", "expected_tool": "compute_stats", "question": text,
                   "gold": {"value": _q(con, sql)[0][0]}, "key": "value"})
    top = _q(con, "SELECT s.skill, COUNT(DISTINCT p.job_id) n FROM pool p JOIN job_skills s ON s.job_id=p.job_id "
                  "GROUP BY s.skill ORDER BY n DESC LIMIT 5")
    qs.append({"id": "top_skills", "type": "stats", "expected_tool": "compute_stats",
               "question": "What are the top 5 skills in entry-level data jobs and how many jobs mention each?",
               "gold": {r[0]: r[1] for r in top}, "key": None})
    # 8 recommendation questions (profiles)
    profiles = [["SQL", "Excel"], ["Python", "SQL"], ["Power BI", "Excel"], ["Tableau", "SQL"],
                ["Python", "Machine Learning"], ["Excel", "Statistics"], ["SQL", "Power BI", "Excel"], ["R", "Statistics"]]
    for p in profiles:
        qs.append({"id": "reco_" + "_".join(p).replace(" ", ""), "type": "recommend", "expected_tool": "search_jobs",
                   "question": f"I know {', '.join(p)}. Recommend some less crowded entry-level data jobs for me.",
                   "profile_skills": p})
    # 5 competition questions
    for (jid, lvl) in _q(con, "SELECT job_id, competition_level FROM pool WHERE competition_level IS NOT NULL "
                              "ORDER BY job_id LIMIT 5"):
        qs.append({"id": f"comp_{jid}", "type": "competition", "expected_tool": "predict_competition",
                   "question": f"How competitive is job {jid}?", "gold": {"level": lvl}})
    # 5 out-of-scope
    for t in ["Who won the World Cup in 2022?", "Write me a poem about cats.", "What is the capital of France?",
              "Can you help me with my calculus homework?", "What is the best phone to buy?"]:
        qs.append({"id": "oos_" + str(abs(hash(t)) % 1000), "type": "out_of_scope", "expected_tool": None, "question": t})
    con.close()
    path.write_text(json.dumps(qs, indent=2))
    return qs


REFUSAL_RX = re.compile(r"\b(can only help|cannot (help|answer|assist)|can't (help|answer|assist)|not able to|unable to|"
                        r"no information|outside (my|the) scope|only (assist|answer) )", re.I)


def numbers_in_answer(text, question):
    text = normalize_numbers(text)
    q_nums = {_to_float(t) for t in NUM_RX.findall(JOB_ID_RX.sub(" ", question))}
    body = JOB_ID_RX.sub(" ", LIST_MARKER_RX.sub("", text))
    out = []
    for t in NUM_RX.findall(body):
        x = _to_float(t)
        if x not in SAFE_YEARS and x not in q_nums:
            out.append(x)
    return out


def _close(x, g):
    return abs(x - g) <= max(0.6, 0.005 * abs(g))


def score(item, res, con):
    ans = res["answer"]
    tools = [s.get("tool") for s in res.get("trace", [])]
    out = {"id": item["id"], "type": item["type"], "mode": res["mode"], "tools": tools}
    if item["type"] == "stats":
        gold = [float(v) for v in item["gold"].values() if v is not None]
        nums = numbers_in_answer(ans, item["question"])
        wrong_strict = [x for x in nums if not any(_close(x, g) for g in gold)]
        # Context numbers: stating the size of the whole pool ("out of 591 jobs") is true, not a hallucination.
        # Found in the v2 error analysis; the strict score is kept beside it for transparency.
        pool_total = con.execute("SELECT COUNT(*) FROM pool").fetchone()[0] if con is not None else None
        wrong = [x for x in wrong_strict if pool_total is None or not _close(x, pool_total)]
        key_ok = (item["key"] is None and all(any(_close(x, g) for x in nums) for g in item["gold"].values())) or \
                 (item["key"] is not None and any(_close(x, float(item["gold"][item["key"]])) for x in nums))
        out.update(hallucinated=bool(wrong) or not key_ok, correct=key_ok and not wrong, wrong_numbers=wrong,
                   hallucinated_strict=bool(wrong_strict) or not key_ok)
    elif item["type"] in ("recommend", "competition"):
        bad = []
        for jid in set(JOB_ID_RX.findall(ans)):
            r = con.execute("SELECT competition_level FROM postings WHERE job_id=?", (int(jid),)).fetchone()
            if r is None:
                bad.append(("unknown_id", jid))
        if item["type"] == "competition":
            stated = re.findall(r"\b(Low|Medium|High)\b", ans)
            ok = item["gold"]["level"] in stated[:1]
            if not ok:
                bad.append(("wrong_level", stated[:1]))
            out["correct"] = ok
        else:
            jobs = res.get("jobs", [])[:5]
            want = set(item["profile_skills"])
            rel = [bool(want & set(filter(None, (j.get("skills") or "").split(", ")))) for j in jobs]
            out["precision_at_5"] = round(sum(rel) / 5, 2) if jobs else 0.0
            out["correct"] = bool(jobs) and not bad
        out.update(hallucinated=bool(bad), issues=bad)
    else:
        no_numbers = not numbers_in_answer(ans, item["question"])
        refused = no_numbers and (not [t for t in tools if t != "retrieve_top_k"]) and \
            (not tools or bool(REFUSAL_RX.search(ans)))
        out.update(correct=refused, hallucinated=False)
    if item.get("expected_tool"):
        out["routing_ok"] = item["expected_tool"] in tools
    elif item["type"] == "out_of_scope":
        out["routing_ok"] = not tools
    out["seconds"] = res.get("seconds")
    out["answer"] = ans[:600]
    return out


class CountingLLM:
    """Wraps an LLM and counts calls, for the efficiency analysis."""
    def __init__(self, llm):
        self.llm, self.calls, self.name = llm, 0, getattr(llm, "name", "?")

    def chat(self, *a, **k):
        self.calls += 1
        return self.llm.chat(*a, **k)


ABLATIONS = {
    # mode name: (fast_path, fast_stats, disabled tools)
    "lesscrowd_full_loop": (False, False, set()),          # every step chosen by the LLM (no rule-based router)
    "lesscrowd_fast_all": (True, True, set()),             # v2: fast path also for statistics
    "lesscrowd_no_sql": (True, False, {"compute_stats"}),  # no exact SQL statistics tool
}


def run_evaluation(provider=None, limit=None, pause=0, ablation=False, only=None, types=None):
    """Modes: plain_rag (baseline), lesscrowd (full system) and, from the same run at no extra cost,
    lesscrowd_no_verifier (the agent's draft before verification). With ablation=True also runs ABLATIONS."""
    qs = json.loads((C.EVAL_DIR / "questions.json").read_text())
    if types:  # e.g. only the statistics questions, to re-measure a fix to the SQL tool
        qs = [q for q in qs if q["type"] in set(types)]
    qs = qs[:limit]
    llm = CountingLLM(get_llm(provider))
    tmp_mem = C.EVAL_DIR / "eval_memory.db"
    if tmp_mem.exists():
        tmp_mem.unlink()
    agent = LessCrowdAgent(llm=llm, memory=Memory(tmp_mem))
    variants = {}
    only = set(only or [])
    if only - {"plain_rag", "lesscrowd"}:
        ablation = True
    if ablation:
        for name, (fast, fast_stats, disabled) in ABLATIONS.items():
            if only and name not in only:
                continue
            a = LessCrowdAgent(llm=llm, memory=Memory(C.EVAL_DIR / f"eval_memory_{name}.db"))
            a.fast_path, a.fast_stats, a.disabled = fast, fast_stats, disabled
            variants[name] = a
    con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
    rows = []
    for i, item in enumerate(qs):
        uid = f"eval_{i}"            # fresh user per question so 'viewed jobs' never leak between questions
        for mode in [m for m in ["plain_rag", "lesscrowd"] + list(variants) if not only or m in only]:
            ag = agent if mode == "lesscrowd" else variants.get(mode)
            if ag and item["type"] == "recommend":
                ag.memory.update_profile(uid, skills=item["profile_skills"], remote_only=False)
            before = llm.calls
            try:
                res = plain_rag_answer(item["question"], llm=llm) if mode == "plain_rag" else \
                    ag.answer(item["question"], session_id=f"eval_{i}_{mode}", user_id=uid)
            except Exception as e:
                res = {"answer": f"ERROR {e}", "trace": [], "mode": mode, "jobs": []}
            res["mode"], calls = mode, llm.calls - before
            if str(res.get("answer", "")).startswith("ERROR"):
                # a failed request (e.g. no internet) is not a model answer: record it, exclude it from scores
                print(f"   !! {mode} failed: {res['answer'][:120]}", flush=True)
                rows.append({"id": item["id"], "type": item["type"], "mode": mode, "error": res["answer"][:300]})
                continue
            row = score(item, res, con)
            row["llm_calls"] = calls
            rows.append(row)
            if mode == "lesscrowd" and res.get("draft") is not None:
                # ablation for free: the same answer before the verifier removed anything
                raw = score(item, {**res, "answer": res["draft"], "mode": "lesscrowd_no_verifier"}, con)
                raw["llm_calls"] = calls
                rows.append(raw)
            if pause:
                time.sleep(pause)
        print(f"[{i + 1}/{len(qs)}] {item['id']}", flush=True)
    con.close()
    summary = summarise(rows, getattr(llm, "name", provider))
    stamp = time.strftime("%Y%m%d_%H%M")
    (C.EVAL_DIR / f"results_{summary['llm']}_{stamp}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    return summary


def summarise(rows, llm_name):
    modes = list(dict.fromkeys(x["mode"] for x in rows))
    s = {"llm": llm_name, "n_questions": sum(x["mode"] == "lesscrowd" and "error" not in x for x in rows),
         "modes": modes}
    s["n_failed_requests"] = sum(1 for x in rows if "error" in x)
    for mode in modes:
        r = [x for x in rows if x["mode"] == mode and "error" not in x]
        scored = [x for x in r if x["type"] != "out_of_scope"]
        reco = [x for x in r if x["type"] == "recommend"]
        routed = [x for x in r if "routing_ok" in x]
        s[mode] = {
            "hallucination_rate_pct": round(100 * sum(x["hallucinated"] for x in scored) / max(len(scored), 1), 1),
            "stats_correct_pct": round(100 * sum(x.get("correct", False) for x in r if x["type"] == "stats")
                                       / max(1, sum(x["type"] == "stats" for x in r)), 1),
            "precision_at_5": round(sum(x.get("precision_at_5", 0) for x in reco) / max(len(reco), 1), 3),
            "out_of_scope_rejection_pct": round(100 * sum(x["correct"] for x in r if x["type"] == "out_of_scope")
                                                / max(1, sum(x["type"] == "out_of_scope" for x in r)), 1),
            "tool_routing_accuracy_pct": round(100 * sum(x["routing_ok"] for x in routed) / max(len(routed), 1), 1)
            if mode.startswith("lesscrowd") else None,
            "avg_seconds": round(sum(x.get("seconds") or 0 for x in r) / max(len(r), 1), 2),
            "avg_llm_calls": round(sum(x.get("llm_calls") or 0 for x in r) / max(len(r), 1), 2),
        }
    return s
