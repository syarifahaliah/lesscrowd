"""compute_stats tool: text-to-SQL with execution-feedback self-correction.

Pattern (as in recent agentic text-to-SQL work): the LLM writes a query from the
schema, the query runs on a READ-ONLY connection, and any error or empty result is
fed back so the LLM can repair it, up to SQL_MAX_ATTEMPTS rounds. Exact figures come
from SQLite over the whole dataset, never from the LLM's memory or from top-k documents.
"""
import re
import sqlite3
import time

from . import config as C
from .llm import parse_json

SCHEMA_US = """
SQLite database of LinkedIn job postings listed in April 2024 (mostly United States employers).

TABLE postings (one row per job posting)
  job_id INTEGER            -- unique id
  title TEXT, company_name TEXT, location TEXT, state TEXT   -- state is a US state code or 'United States'
  remote INTEGER            -- 1 = remote allowed, 0 = not stated
  experience_level TEXT     -- 'Entry level','Internship','Associate','Mid-Senior level','Director','Executive' or NULL
  work_type TEXT            -- 'Full-time','Part-time','Contract','Temporary','Internship','Volunteer','Other'
  application_type TEXT     -- 'SimpleOnsiteApply' (Easy Apply), 'ComplexOnsiteApply', 'OffsiteApply'
  industry TEXT, company_size INTEGER (0-7 scale), employee_count INTEGER
  salary_value REAL         -- yearly salary in USD, NULL when not stated (salary_unit = 'USD/year')
  min_salary REAL, max_salary REAL, pay_period TEXT, currency TEXT
  listed_date TEXT          -- 'YYYY-MM-DD'
  is_data_role INTEGER      -- 1 if the title is a data/analytics role
  is_early_career INTEGER   -- 1 if experience_level is Entry level, Internship or Associate
  in_pool INTEGER           -- 1 = early-career data role (the chatbot's recommendation pool)
  applies INTEGER           -- applicants recorded at collection time (NULL when LinkedIn did not record it)
  views INTEGER
  p_crowded REAL            -- predicted probability the posting is crowded (pool only)
  competition_level TEXT    -- predicted 'Low','Medium','High' (pool only)
  job_posting_url TEXT, description TEXT

VIEW pool = SELECT * FROM postings WHERE in_pool = 1     (early-career data roles)

TABLE job_skills (job_id INTEGER, skill TEXT)   -- one row per skill found in the description
  skill values: 'SQL','Python','R','Excel','Power BI','Tableau','Looker','SAS','SPSS','VBA','Spark','Hadoop',
  'AWS','Azure','GCP','Snowflake','Databricks','dbt','Airflow','ETL','Git','Statistics','Machine Learning',
  'Data Visualization','Google Analytics','Salesforce','SAP','Jira','Communication'
TABLE job_skill_categories (job_id INTEGER, category TEXT)  -- LinkedIn's broad categories, e.g. 'Information Technology'
"""

SCHEMA_MY = """
SQLite database of JobStreet MALAYSIA job postings (listed March-June 2024).

TABLE postings (one row per job posting)
  job_id INTEGER, title TEXT, company_name TEXT
  location TEXT             -- Malaysian place, e.g. 'Kuala Lumpur', 'Petaling', 'Penang'
  remote INTEGER            -- 1 = remote / work from home mentioned, else 0
  hybrid INTEGER            -- 1 = hybrid work mentioned
  experience_level TEXT     -- 'Internship', 'Entry level' or NULL (only filter on it when the user says intern/internship)
  work_type TEXT            -- 'Full-time','Part-time','Contract','Temporary'
  category TEXT, subcategory TEXT   -- JobStreet classification, e.g. 'Information & Communication Technology'
  salary_value REAL         -- monthly salary in RM (midpoint of the advertised range), NULL when not stated
  salary_min_rm REAL, salary_max_rm REAL, salary_unit TEXT ('RM/month')
  listed_date TEXT          -- 'YYYY-MM-DD'
  is_data_role INTEGER, is_early_career INTEGER
  in_pool INTEGER           -- 1 = data role without a senior title (the chatbot's recommendation pool)
  p_crowded REAL            -- predicted probability the posting is crowded (pool only, estimated by a model
                               trained on LinkedIn data because JobStreet does not publish applicant counts)
  competition_level TEXT    -- predicted 'Low','Medium','High' (pool only)
  job_posting_url TEXT, description TEXT

VIEW pool = SELECT * FROM postings WHERE in_pool = 1     (non-senior data roles in Malaysia = what this app calls
                                                           "entry-level" / "early-career" data jobs)

TABLE job_skills (job_id INTEGER, skill TEXT)   -- one row per skill found in the description
  skill values: 'SQL','Python','R','Excel','Power BI','Tableau','Looker','SAS','SPSS','VBA','Spark','Hadoop',
  'AWS','Azure','GCP','Snowflake','Databricks','dbt','Airflow','ETL','Git','Statistics','Machine Learning',
  'Data Visualization','Google Analytics','Salesforce','SAP','Jira','Communication'
"""

SCHEMA = SCHEMA_MY if C.MARKET == "MY" else SCHEMA_US

RULES = """
Rules:
- Write ONE SQLite SELECT (or WITH ... SELECT) statement. Never modify data.
- "Entry-level data jobs", "early-career data jobs", "data jobs for graduates" and "jobs you recommend" mean ALL rows
  of the view `pool`. Do NOT add filters on experience_level or is_early_career for these words; filter
  experience_level = 'Internship' only when the user asks about internships.
- A place (city or state) is matched with location LIKE '%<place>%', e.g. location LIKE '%Kuala Lumpur%'.
  Add `remote = 1` when the user says remote. Use `postings` only when the user asks about all jobs.
- Skill questions: join job_skills ON job_skills.job_id = <table>.job_id and compare skill with the exact names above.
- Percentages: ROUND(100.0 * part / total, 1). Always return the numerator and denominator too.
- Count JOBS, not join rows: a job appears once per skill in job_skills, so after a join use
  COUNT(DISTINCT p.job_id), and take the denominator from `pool` with the same place/remote filters
  (e.g. a subquery SELECT COUNT(*) FROM pool WHERE ...), never COUNT(*) over the join.
- Salaries: use salary_value (its unit is in salary_unit) and say how many postings had a salary (COUNT(salary_value)).
- Use LIMIT 20 for lists.
Return JSON: {"sql": "..."}
"""

FEW_SHOT = """
Q: What percentage of remote entry-level data jobs mention SQL?
{"sql": "SELECT COUNT(DISTINCT p.job_id) AS total, COUNT(DISTINCT CASE WHEN s.skill = 'SQL' THEN p.job_id END) AS with_sql, ROUND(100.0 * COUNT(DISTINCT CASE WHEN s.skill = 'SQL' THEN p.job_id END) / COUNT(DISTINCT p.job_id), 1) AS pct_with_sql FROM pool p LEFT JOIN job_skills s ON s.job_id = p.job_id WHERE p.remote = 1"}
Q: What is the average monthly salary of entry-level data jobs in Penang?
{"sql": "SELECT COUNT(*) AS total, COUNT(salary_value) AS with_salary, ROUND(AVG(salary_value), 0) AS avg_salary FROM pool WHERE location LIKE '%Penang%'"}
Q: Top 5 skills in early-career data jobs?
{"sql": "SELECT s.skill, COUNT(*) AS n_jobs, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM pool), 1) AS pct_of_pool FROM pool p JOIN job_skills s ON s.job_id = p.job_id GROUP BY s.skill ORDER BY n_jobs DESC LIMIT 5"}
"""

FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|attach|detach|pragma|create|replace|vacuum|reindex)\b", re.I)


class SQLValidationError(ValueError):
    pass


def validate_sql(sql: str) -> str:
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise SQLValidationError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise SQLValidationError("Query must start with SELECT or WITH.")
    if FORBIDDEN.search(s):
        raise SQLValidationError("Query contains a forbidden keyword.")
    if not re.search(r"\blimit\s+\d+", s, re.I):
        s = f"SELECT * FROM ({s}) LIMIT {C.SQL_ROW_LIMIT}"
    return s


JOIN_SKILLS_RX = re.compile(r"\bjoin\s+job_skills\b", re.I)
COUNT_STAR_RX = re.compile(r"\bcount\s*\(\s*\*\s*\)", re.I)
GROUP_BY_RX = re.compile(r"\bgroup\s+by\b", re.I)
SUBQUERY_COUNT_RX = re.compile(r"\(\s*select\s+count\s*\(\s*\*\s*\)\s+from\s+(pool|postings)\b[^()]*\)", re.I)


def join_count_problem(sql: str):
    """Semantic check found by error analysis: COUNT(*) over a join with job_skills counts (job, skill) pairs,
    so a total like 1859 replaces the real 591 jobs. Returns a repair hint, or None when the query is fine.
    COUNT(*) inside a subquery on pool/postings alone, or per-skill counts with GROUP BY, are fine."""
    if not JOIN_SKILLS_RX.search(sql) or GROUP_BY_RX.search(sql):
        return None
    outer = SUBQUERY_COUNT_RX.sub("(subtotal)", sql)
    if COUNT_STAR_RX.search(outer):
        return ("This query uses COUNT(*) over a join with job_skills, where each job appears once per skill, "
                "so totals count (job, skill) pairs instead of jobs. Count jobs with COUNT(DISTINCT p.job_id) and "
                "take the denominator from pool with the same filters, without the join.")
    return None


def run_sql(sql: str, db_path=C.DB_PATH):
    """Execute a validated query read-only with a time limit. Returns (columns, rows)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    deadline = time.time() + C.SQL_TIMEOUT_SECONDS
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        cur = con.execute(sql)
        cols = [c[0] for c in cur.description]
        rows = [list(r) for r in cur.fetchall()]
        return cols, rows
    finally:
        con.close()


def compute_stats(question: str, llm) -> dict:
    """Text-to-SQL with up to SQL_MAX_ATTEMPTS self-correction rounds."""
    messages = [
        {"role": "system", "content": "ROLE: SQL\nYou translate questions about job postings into SQLite.\n"
                                      + SCHEMA + RULES + "\nExamples:\n" + FEW_SHOT},
        {"role": "user", "content": f"Q: {question}"},
    ]
    attempts = []
    for i in range(C.SQL_MAX_ATTEMPTS):
        raw = llm.chat(messages, json_mode=True)
        try:
            sql = validate_sql(parse_json(raw)["sql"])
            hint = join_count_problem(sql) if C.SQL_SEMANTIC_CHECK and i < C.SQL_MAX_ATTEMPTS - 1 else None
            if hint:
                raise SQLValidationError(hint)
            cols, rows = run_sql(sql)
            if not rows or all(v is None for v in rows[0]):
                raise SQLValidationError("The query returned no rows. Check filters and exact skill/level names.")
            attempts.append({"sql": sql, "ok": True})
            return {"ok": True, "question": question, "sql": sql, "columns": cols, "rows": rows,
                    "attempts": attempts}
        except Exception as e:  # feed the error back for self-correction
            attempts.append({"sql": raw, "ok": False, "error": str(e)[:300]})
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That failed: {str(e)[:300]}\nReturn a corrected JSON {{\"sql\": ...}}."}]
    return {"ok": False, "question": question, "error": "Could not build a valid query.", "attempts": attempts}
