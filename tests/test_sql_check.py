"""The semantic SQL check catches the join-count bug found in the v2 error analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lesscrowd.sql_tool import join_count_problem  # noqa: E402

BUGGY = ("SELECT COUNT(*) AS total, SUM(CASE WHEN s.skill = 'Python' THEN 1 ELSE 0 END) AS n, "
         "ROUND(100.0 * SUM(CASE WHEN s.skill = 'Python' THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct "
         "FROM pool p JOIN job_skills s ON s.job_id = p.job_id")
FIXED = ("SELECT (SELECT COUNT(*) FROM pool) AS total, COUNT(DISTINCT p.job_id) AS n, "
         "ROUND(100.0 * COUNT(DISTINCT p.job_id) / (SELECT COUNT(*) FROM pool), 1) AS pct "
         "FROM pool p JOIN job_skills s ON s.job_id = p.job_id WHERE s.skill = 'Python'")
TOP_SKILLS = ("SELECT s.skill, COUNT(*) AS n_jobs FROM pool p JOIN job_skills s ON s.job_id = p.job_id "
              "GROUP BY s.skill ORDER BY n_jobs DESC LIMIT 5")
NO_JOIN = "SELECT COUNT(*) AS total, COUNT(salary_value) AS with_salary FROM pool"


def test_flags_count_star_over_join():
    assert join_count_problem(BUGGY)


def test_accepts_distinct_and_subquery_total():
    assert join_count_problem(FIXED) is None


def test_accepts_group_by_and_plain_queries():
    assert join_count_problem(TOP_SKILLS) is None
    assert join_count_problem(NO_JOIN) is None
