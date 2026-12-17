"""StubLLM: a deterministic, rule-based stand-in for an LLM.

Used for (a) automated tests of the whole pipeline without a model download and
(b) offline demos (LESSCROWD_LLM=stub). It speaks the same JSON protocol as the real
agent prompt. It is NOT used for the reported results - those use a real LLM.
"""
import json
import re

from .skills import extract_skills

STATS_RX = re.compile(r"\b(how many|percent|percentage|%|proportion|share|average|mean|median|salary|pay|"
                      r"most common|top \d+|most (?:requested|demanded|in-demand)|which skills|which companies|"
                      r"count|distribution)\b", re.I)
PROFILE_RX = re.compile(r"\b(i know|i have|i can use|i'm good at|i am good at|i learned|my skills|i studied|i use)\b", re.I)
PREDICT_RX = re.compile(r"\b(how competitive|how crowded|competition (?:for|of)|predict)\b", re.I)
RECO_RX = re.compile(r"\b(recommend|suggest|find|show|jobs? for me|apply|less crowded|least crowded|match)\b", re.I)
JOBID_RX = re.compile(r"\b\d{7,12}\b")


def _q_and_obs(messages):
    """Return the current user question and the observations gathered since it."""
    q, obs = "", []
    for m in messages:
        if m["role"] == "user" and m["content"].startswith("OBSERVATION from "):
            head, body = m["content"].split("\n", 1)
            obs.append((head.replace("OBSERVATION from ", "").strip(":"), json.loads(body)))
        elif m["role"] == "user":
            q, obs = m["content"], []
    return q, obs


def _fmt_num(v):
    if isinstance(v, float):
        return f"{v:,.1f}" if v != int(v) else f"{int(v):,}"
    return f"{v:,}" if isinstance(v, int) else str(v)


class StubLLM:
    name = "stub"

    def chat(self, messages, json_mode=False):
        role = messages[0]["content"].split("\n", 1)[0]
        if role == "ROLE: SQL":
            return json.dumps({"sql": self._sql(messages[1]["content"][3:])})
        if role == "ROLE: PLAIN_RAG":
            return self._plain_rag(messages[-1]["content"])
        return json.dumps(self._agent(messages))

    # ------------------------------------------------------------------ agent
    def _agent(self, messages):
        q, obs = _q_and_obs(messages)
        low_only = bool(re.search(r"least|less crowded|low competition|not crowded|fewer applicants", q, re.I))
        if not obs:
            if PROFILE_RX.search(q):
                return {"thought": "save skills", "tool": "update_profile", "args": {"add_skills": extract_skills(q)}}
            if PREDICT_RX.search(q) and (JOBID_RX.search(q) or len(q) > 200):
                m = JOBID_RX.search(q)
                args = {"job_id": int(m.group())} if m else {"description": q}
                return {"thought": "predict", "tool": "predict_competition", "args": args}
            if STATS_RX.search(q):
                return {"thought": "exact numbers needed", "tool": "compute_stats", "args": {"question": q}}
            if RECO_RX.search(q) or re.search(r"\bjobs?\b", q, re.I):
                return {"thought": "personalise", "tool": "recall_profile", "args": {}}
            return {"thought": "off topic", "final_answer": "I can help with early-career data jobs: recommendations, "
                    "competition levels and job-market statistics. What would you like to know?"}
        last_tool, last = obs[-1]
        if last_tool == "update_profile" and RECO_RX.search(q) and len(obs) == 1:
            return {"thought": "now recommend", "tool": "recall_profile", "args": {}}
        if last_tool == "recall_profile":
            skills = " ".join(last.get("skills", []))
            return {"thought": "search", "tool": "search_jobs",
                    "args": {"query": f"{skills} {q}".strip(), "levels": ["Low"] if low_only else ["Low", "Medium"],
                             "remote_only": bool(re.search(r"remote", q, re.I)) or last.get("remote_only", True)}}
        return {"thought": "answer", "final_answer": self._compose(last_tool, last)}

    def _compose(self, tool, o):
        if "error" in o and tool != "compute_stats":
            return f"Sorry, that did not work: {o['error']}"
        if tool == "update_profile":
            s = ", ".join(o["profile"]["skills"]) or "none yet"
            return f"Saved. Your skills on file: {s}. Ask me to recommend jobs whenever you are ready."
        if tool == "predict_competition":
            t = f" for '{o['title']}' (job_id {o['job_id']})" if o.get("job_id") else ""
            return (f"Predicted competition{t}: {o['competition_level']} (probability of being crowded "
                    f"{o['p_crowded']}). This is an estimate from a model trained on 2024 LinkedIn data.")
        if tool == "search_jobs":
            if not o["jobs"]:
                return "I could not find new matching jobs. Try removing the remote filter or adding skills."
            lines = ["Here are early-career data jobs that match you, least crowded first:"]
            for j in sorted(o["jobs"], key=lambda j: j["p_crowded"] or 0):
                sal = f", {j['salary']:,} {j['salary_unit']}" if j.get("salary") else ""
                lines.append(f"- [{j['competition_level']}] {j['title']} - {j['company']} (job_id {j['job_id']}), "
                             f"{j['location']}{sal}. Skills: {j['skills'] or 'not listed'}")
            from . import config as C
            lines.append("Note: competition levels are estimates from a model trained on LinkedIn data (JobStreet does not "
                         "publish applicant counts)." if C.MARKET == "MY" else
                         "Note: these are mostly US employers; check that a remote role accepts applicants from Malaysia.")
            return "\n".join(lines)
        if tool == "compute_stats":
            if not o.get("ok"):
                return "I could not compute that from the data. Could you rephrase the question?"
            cols, rows = o["columns"], o["rows"]
            if len(rows) == 1:
                return "From the full dataset: " + "; ".join(f"{c.replace('_', ' ')} = {_fmt_num(v)}" for c, v in zip(cols, rows[0])) + "."
            body = "\n".join("- " + ", ".join(f"{c.replace('_', ' ')}: {_fmt_num(v)}" for c, v in zip(cols, r)) for r in rows[:10])
            return "From the full dataset:\n" + body
        return json.dumps(o)[:500]

    # ------------------------------------------------------------------ SQL
    def _sql(self, q):
        ql = q.lower()
        table = "postings" if re.search(r"\ball (jobs|postings)\b|overall|whole dataset", ql) else "pool"
        where = ["p.remote = 1"] if "remote" in ql else []
        if "internship" in ql:
            where.append("p.experience_level = 'Internship'")
        if "contract" in ql:
            where.append("p.work_type = 'Contract'")
        if "kuala lumpur" in ql:
            where.append("p.location LIKE '%Kuala Lumpur%'")
        if "part-time" in ql or "part time" in ql:
            where.append("p.work_type = 'Part-time'")
        if "easy apply" in ql:
            where.append("p.application_type = 'SimpleOnsiteApply'")
        lv = re.search(r"\b(low|medium|high) competition\b", ql)
        if lv:
            where.append(f"p.competition_level = '{lv.group(1).title()}'")
        w = (" WHERE " + " AND ".join(where)) if where else ""
        skills = [s for s in extract_skills(q) if s not in ("Communication",)]
        if skills and re.search(r"how many|percent|%|proportion|share|need|require|mention", ql):
            s = skills[0]
            return (f"SELECT COUNT(DISTINCT p.job_id) AS total_jobs, COUNT(DISTINCT CASE WHEN k.skill = '{s}' "
                    f"THEN p.job_id END) AS jobs_with_{s.lower().replace(' ', '_')}, ROUND(100.0 * COUNT(DISTINCT CASE "
                    f"WHEN k.skill = '{s}' THEN p.job_id END) / COUNT(DISTINCT p.job_id), 1) AS percent "
                    f"FROM {table} p LEFT JOIN job_skills k ON k.job_id = p.job_id{w}")
        if re.search(r"skill", ql):
            n = int(re.search(r"top (\d+)", ql).group(1)) if re.search(r"top (\d+)", ql) else 5
            return (f"SELECT k.skill, COUNT(DISTINCT p.job_id) AS n_jobs FROM {table} p JOIN job_skills k "
                    f"ON k.job_id = p.job_id{w} GROUP BY k.skill ORDER BY n_jobs DESC LIMIT {n}")
        if re.search(r"highest|maximum|max", ql) and re.search(r"salary|pay", ql):
            return f"SELECT ROUND(MAX(p.salary_value), 0) AS highest_salary FROM {table} p{w}"
        if re.search(r"(state|show|list|give)s? a salary|with a salary", ql):
            return f"SELECT COUNT(p.salary_value) AS jobs_with_salary FROM {table} p{w}"
        if re.search(r"salary|pay", ql):
            return (f"SELECT COUNT(*) AS total_jobs, COUNT(p.salary_value) AS jobs_with_salary, "
                    f"ROUND(AVG(p.salary_value), 0) AS average_salary FROM {table} p{w}")
        if re.search(r"compan", ql):
            return (f"SELECT p.company_name, COUNT(*) AS n_jobs FROM {table} p{w} GROUP BY p.company_name "
                    f"ORDER BY n_jobs DESC LIMIT 10")
        if re.search(r"competition|crowded", ql) and not lv:
            return (f"SELECT p.competition_level, COUNT(*) AS n_jobs FROM {table} p{w} GROUP BY p.competition_level "
                    f"ORDER BY n_jobs DESC LIMIT 5")
        return f"SELECT COUNT(*) AS n_jobs FROM {table} p{w}"

    # ------------------------------------------------------------------ plain RAG (baseline)
    def _plain_rag(self, content):
        """Mimics what an LLM does with only top-k postings: it generalises from the 5 documents."""
        ctx, q = content.split("\n\nQuestion: ", 1)
        docs = [l for l in ctx.split("\n") if l.startswith("[")]
        ql = q.lower()
        skills = extract_skills(q)
        if skills and re.search(r"how many|percent|%|proportion|share", ql):
            k = sum(skills[0].lower() in d.lower() for d in docs)
            return f"About {round(100 * k / max(len(docs), 1))}% of remote entry-level data jobs require {skills[0]}."
        if re.search(r"salary|pay", ql):
            sal = [float(x) for d in docs for x in re.findall(r"salary=(\d+(?:\.\d+)?)", d)]
            return f"The average salary is around ${sum(sal) / len(sal):,.0f} per year." if sal else \
                "Salaries are usually around $60,000 per year."
        if re.search(r"how many", ql):
            return f"There are {len(docs)} matching jobs."
        if re.search(r"skill", ql):
            return "The most common skills are SQL, Excel and Python."
        return "Here are some jobs:\n" + "\n".join(d.split(" | skills")[0] for d in docs)
