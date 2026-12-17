"""The LessCrowd agent: an LLM chooses tools in a loop (ReAct-style), then the answer is verified.

Tools
  search_jobs          hybrid RAG search over the early-career data pool, filterable by competition level
  compute_stats        exact statistics over the WHOLE dataset via text-to-SQL with self-correction
  predict_competition  the competition classifier, for a pool job or a pasted job description
  recall_profile       the user's saved skills, preferences and viewed jobs (long-term memory)
  update_profile       save skills/preferences the user tells us about

Also provides plain_rag_answer(): the baseline used in the hallucination comparison
(same LLM, top-k retrieved postings only, no tools, no verification).
"""
import json
import re
import sqlite3
import time

from . import config as C
from .competition import get_predictor
from .llm import get_llm, parse_json
from .memory import Memory
from .retrieval import get_retriever
from .sql_tool import compute_stats
from .verifier import verify

TOOLS_DOC = """
Tools (call exactly one per turn):
- search_jobs(query: str, remote_only: bool = true, levels: list = ["Low","Medium"], top_k: int = 5)
    Find early-career data jobs matching skills/interests. levels filters the predicted competition
    (use ["Low"] for the least crowded, [] for any). Already-viewed jobs are skipped automatically.
- compute_stats(question: str)
    Exact numbers from the full dataset (counts, percentages, averages, top skills, salary).
    Use it for EVERY numeric question. Pass the user's question in plain English.
- predict_competition(job_id: int = null, title: str = null, description: str = null)
    Predicted competition (Low/Medium/High and probability) for a pool job or a pasted job description.
- recall_profile()
    The user's saved skills, qualification, preferred role, remote preference and viewed jobs.
- update_profile(add_skills: list = [], remove_skills: list = [], qualification: str = null,
                 preferred_role: str = null, remote_only: bool = null, name: str = null)
    Save what the user tells you about themselves.
"""

DATA_NOTE = {
    "MY": "The jobs are JobStreet Malaysia postings from March-June 2024, salaries in RM per month. JobStreet does not "
          "publish applicant counts, so competition levels are estimates from a model trained on LinkedIn data. "
          "The app already shows this note under the chat, so do not repeat it.",
    "US": "The jobs are LinkedIn postings from April 2024, mostly from US employers, salaries in USD per year. "
          "\"Remote\" does not guarantee an employer hires from Malaysia - mention this when recommending.",
}[C.MARKET]

SYSTEM = f"""ROLE: AGENT
You are LessCrowd, a careers assistant for Malaysian fresh graduates looking for early-career data roles
(data analyst, business analyst, BI, junior data scientist). {DATA_NOTE}
{TOOLS_DOC}
Rules:
1. Never write a number (count, %, salary, probability) that a tool did not return in this conversation.
2. For recommendations: call recall_profile first, then search_jobs using the user's skills in the query.
3. Name every job by its title and company. List jobs as a numbered list, one job per line, in this exact form:
   "1. Data Analyst at Maybank - Low (job 123)". Use the competition level exactly as returned. The app hides the
   job number and shows the level as a coloured label, so do not add probabilities or other detail to that line.
4. If the question is not about jobs, careers or this data, answer briefly that you can only help with
   early-career data jobs, without calling tools.
5. Keep answers short and practical: one short opening sentence, the list, then at most one tip.
   Do not write raw probabilities like 0.517; say the level (Low/Medium/High) instead.
Reply ONLY with JSON, either
  {{"thought": "...", "tool": "<tool name>", "args": {{...}}}}
or
  {{"thought": "...", "final_answer": "<answer for the user>"}}"""


class LessCrowdAgent:
    def __init__(self, llm=None, memory=None):
        self.llm = llm or get_llm()
        self.memory = memory or Memory()
        self.fast_path = C.FAST_PATH     # ablation: set False to always use the full LLM-driven loop
        self.fast_stats = C.FAST_STATS   # False = hybrid router: statistics use the full loop
        self.disabled = set()            # ablation: tool names to switch off, e.g. {"compute_stats"}

    # ------------------------------------------------------------------ tools
    def _tool(self, name, args, user_id):
        args = args or {}
        if name in self.disabled:
            return {"error": f"The {name} tool is not available."}
        if name == "search_jobs":
            prof = self.memory.get_profile(user_id)
            levels = args.get("levels", ["Low", "Medium"])
            res = get_retriever().search(
                args.get("query", " ".join(prof["skills"]) or "data analyst"),
                top_k=int(args.get("top_k", C.TOP_K)),
                remote_only=bool(args.get("remote_only", prof["remote_only"])),
                levels=levels or None, exclude_ids=prof["viewed_job_ids"])
            if not res and levels:      # relax the competition filter rather than return nothing
                res = get_retriever().search(args.get("query", "data analyst"), top_k=int(args.get("top_k", C.TOP_K)),
                                             remote_only=bool(args.get("remote_only", prof["remote_only"])),
                                             exclude_ids=prof["viewed_job_ids"])
            return {"jobs": res, "n_results": len(res), "retrieval": get_retriever().mode}
        if name == "compute_stats":
            return compute_stats(args.get("question", ""), self.llm)
        if name == "predict_competition":
            return self._predict(args)
        if name == "recall_profile":
            return self.memory.get_profile(user_id)
        if name == "job_details":
            return self._job_details(args.get("job_id"))
        if name == "update_profile":
            keep = {k: v for k, v in args.items() if k in
                    ("add_skills", "remove_skills", "qualification", "preferred_role", "remote_only", "name")}
            return {"saved": True, "profile": self.memory.update_profile(user_id, **keep)}
        return {"error": f"Unknown tool {name}"}

    def _predict(self, args):
        if args.get("job_id"):
            con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            r = con.execute("SELECT * FROM postings WHERE job_id=?", (int(args["job_id"]),)).fetchone()
            con.close()
            if r is None:
                return {"error": "job_id not found"}
            r = dict(r)
            if C.MARKET == "MY":
                out = get_predictor().predict_shared([r])[0]
                model = get_predictor().transfer_kind
            else:
                row = {**r, "formatted_experience_level": r["experience_level"], "formatted_work_type": r["work_type"],
                       "industry_name": r["industry"]}
                out, model = get_predictor().predict([row])[0], get_predictor().kind
            return {"job_id": r["job_id"], "title": r["title"], **out, "model": model}
        if args.get("description") or args.get("title"):
            out = get_predictor().predict_shared([{"title": args.get("title") or "", "description": args.get("description") or ""}])[0]
            return {**out, "model": get_predictor().transfer_kind,
                    "note": "Estimated from the job text only (company and posting attributes unknown)."}
        return {"error": "Give a job_id or a title/description."}

    def _job_details(self, job_id):
        con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        cols = {r[1] for r in con.execute("PRAGMA table_info(postings)")}
        want = [c for c in ("job_id", "title", "company_name", "location", "work_type", "experience_level",
                            "salary_text", "competition_level", "description") if c in cols]
        r = con.execute(f"SELECT {', '.join(want)} FROM postings WHERE job_id=?", (int(job_id),)).fetchone()
        skills = [x[0] for x in con.execute("SELECT skill FROM job_skills WHERE job_id=?", (int(job_id),))]
        con.close()
        if r is None:
            return {"error": "job_id not found"}
        d = dict(r)
        d["description"] = (d.get("description") or "")[:1500]
        return {**d, "skills": skills}

    FILLER = set("""i im i'm know have can use my me for some any a an the and or with in on of to please give show find
        recommend recommendation recommendations suggest suggestions less least more crowded crowd competition competitive
        low lower fewer applicants entry level entry-level early career early-career data job jobs role roles position
        positions opening openings vacancy vacancies apply good best which what that are is be also skills skill""".split())

    def _search_query(self, q, skills):
        """Search text for the fast path: the user's skills plus any meaningful words (role, field, place),
        without request filler like 'recommend less crowded jobs', which only adds noise to retrieval."""
        from .skills import extract_skills
        skill_words = {w.lower() for sk in extract_skills(q) for w in sk.split()}
        words = [w.strip(".-") for w in re.findall(r"[A-Za-z][A-Za-z+#.-]*", q)]
        extra = [w for w in words if len(w) > 2 and w.lower() not in self.FILLER and w.lower() not in skill_words]
        return " ".join(list(skills) + extra).strip() or "data analyst"

    def _fast_plan(self, message, user_id):
        """Rule-based plan for common requests. Returns a list of (tool, args) or None for the full agent loop."""
        from .stub import PROFILE_RX, PREDICT_RX, RECO_RX, STATS_RX, JOBID_RX
        from .skills import extract_skills
        q = message
        jid = JOBID_RX.search(q)
        if jid and PREDICT_RX.search(q):
            return [("job_details", {"job_id": int(jid.group())}), ("predict_competition", {"job_id": int(jid.group())})]
        plan = []
        if PROFILE_RX.search(q) and extract_skills(q):
            plan.append(("update_profile", {"add_skills": extract_skills(q)}))
        if RECO_RX.search(q) and not STATS_RX.search(q):
            low_only = bool(re.search(r"least|less crowded|low competition|not crowded|fewer applicants", q, re.I))
            prof = self.memory.get_profile(user_id)
            skills = sorted(set(prof["skills"]) | set(extract_skills(q)))
            plan.append(("recall_profile", {}))
            plan.append(("search_jobs", {"query": self._search_query(q, skills),
                                         "levels": ["Low"] if low_only else ["Low", "Medium"]}))
        elif STATS_RX.search(q) and not plan and self.fast_stats:
            plan.append(("compute_stats", {"question": q}))
        # otherwise statistics questions return no plan -> the full agent loop handles them
        return plan or None

    # ------------------------------------------------------------------ loop
    def answer(self, message, session_id="default", user_id="default"):
        t0 = time.time()
        history = self.memory.history(session_id)
        self.memory.add_message(session_id, user_id, "user", message)
        msgs = [{"role": "system", "content": SYSTEM}] + history + [{"role": "user", "content": message}]
        trace, final = [], None
        plan = self._fast_plan(message, user_id) if self.fast_path and getattr(self.llm, "name", "") != "stub" else None
        plan = [(n, a) for n, a in plan or [] if n not in self.disabled] or None
        for name, args in plan or []:
            try:
                obs = self._tool(name, args, user_id)
            except Exception as e:
                obs = {"error": f"{type(e).__name__}: {e}"}
            trace.append({"tool": name, "args": args, "thought": "fast path", "observation": obs})
            msgs += [{"role": "assistant", "content": json.dumps({"thought": "fast path", "tool": name, "args": args})},
                     {"role": "user", "content": f"OBSERVATION from {name}:\n{json.dumps(obs, default=str)[:6000]}"}]
        if plan:
            msgs.append({"role": "user", "content": "Using these observations, reply now with the final_answer JSON "
                                                    "(only call another tool if something essential is missing)."})
        for _ in range(C.AGENT_MAX_STEPS):
            raw = self.llm.chat(msgs, json_mode=True)
            try:
                step = parse_json(raw)
            except Exception:
                msgs += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "Reply with valid JSON only, as instructed."}]
                continue
            if "final_answer" in step:
                final = str(step["final_answer"])
                break
            name, args = step.get("tool"), step.get("args", {})
            try:
                obs = self._tool(name, args, user_id)
            except Exception as e:
                obs = {"error": f"{type(e).__name__}: {e}"}
            trace.append({"tool": name, "args": args, "thought": step.get("thought", ""), "observation": obs})
            msgs += [{"role": "assistant", "content": json.dumps(step)},
                     {"role": "user", "content": f"OBSERVATION from {name}:\n{json.dumps(obs, default=str)[:6000]}"}]
        if final is None:
            final = "Sorry, I could not finish that request. Please try rephrasing it."
        answer, report = verify(final, trace, user_text=message)
        jobs = [j for s in trace if s["tool"] == "search_jobs" for j in s["observation"].get("jobs", [])]
        if jobs:
            self.memory.mark_viewed(user_id, [j["job_id"] for j in jobs])
        msg_id = self.memory.add_message(session_id, user_id, "assistant", answer)
        return {"answer": answer, "draft": final, "jobs": jobs, "trace": trace, "verification": report,
                "message_id": msg_id, "mode": "lesscrowd", "seconds": round(time.time() - t0, 2),
                "llm": getattr(self.llm, "name", "?")}


PLAIN_RAG_SYSTEM = """ROLE: PLAIN_RAG
You are a careers assistant. Answer the user's question using the job postings below.
Be concise and specific."""


def plain_rag_answer(message, llm=None, top_k=C.TOP_K):
    """Baseline: standard top-k RAG with the same LLM. No tools, no exact queries, no verification."""
    llm = llm or get_llm()
    t0 = time.time()
    docs = get_retriever().search(message, top_k=top_k)
    ctx = "\n\n".join(
        f"[{i + 1}] job_id {d['job_id']} | {d['title']} | {d['company']} | {d['location']} | remote={d['remote']} | "
        f"salary={d['salary']} {d['salary_unit']} | skills: {d['skills']}" for i, d in enumerate(docs))
    out = llm.chat([{"role": "system", "content": PLAIN_RAG_SYSTEM},
                    {"role": "user", "content": f"Job postings:\n{ctx}\n\nQuestion: {message}"}])
    trace = [{"tool": "retrieve_top_k", "observation": {"jobs": docs}}]
    _, report = verify(out, trace, user_text=message, log=False)   # measured, not used to edit the answer
    return {"answer": out, "jobs": docs, "trace": trace, "verification": report, "mode": "plain_rag",
            "seconds": round(time.time() - t0, 2), "llm": getattr(llm, "name", "?")}
