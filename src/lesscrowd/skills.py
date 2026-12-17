"""Fine-grained skill extraction.

The dataset's own skill table only holds broad categories such as
"Information Technology", which cannot answer "how many jobs need SQL?".
This dictionary finds concrete tools and skills in the job description.
"""
import re

SKILL_PATTERNS = {
    "SQL": r"\bsql\b|\bmysql\b|\bpostgres(?:ql)?\b|\bt-sql\b|\bpl/sql\b",
    "Python": r"\bpython\b",
    "R": r"\bR\b(?:\s*(?:programming|studio|language|,))|\brstudio\b",
    "Excel": r"\bexcel\b|\bspreadsheets?\b",
    "Power BI": r"\bpower\s?bi\b",
    "Tableau": r"\btableau\b",
    "Looker": r"\blooker\b",
    "SAS": r"\bsas\b",
    "SPSS": r"\bspss\b",
    "VBA": r"\bvba\b",
    "Spark": r"\b(?:py)?spark\b",
    "Hadoop": r"\bhadoop\b",
    "AWS": r"\baws\b|amazon web services",
    "Azure": r"\bazure\b",
    "GCP": r"\bgcp\b|google cloud",
    "Snowflake": r"\bsnowflake\b",
    "Databricks": r"\bdatabricks\b",
    "dbt": r"\bdbt\b",
    "Airflow": r"\bairflow\b",
    "ETL": r"\betl\b|\belt\b pipelines?",
    "Git": r"\bgit(?:hub|lab)?\b",
    "Statistics": r"\bstatistic(?:s|al)\b",
    "Machine Learning": r"\bmachine learning\b|\bml models?\b",
    "Data Visualization": r"\bdata visuali[sz]ation\b|\bdashboards?\b",
    "Google Analytics": r"\bgoogle analytics\b",
    "Salesforce": r"\bsalesforce\b",
    "SAP": r"\bsap\b",
    "Jira": r"\bjira\b",
    "Communication": r"\bcommunication skills\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE if k != "R" else 0) for k, v in SKILL_PATTERNS.items()}


def extract_skills(text: str) -> list[str]:
    """Return the sorted list of dictionary skills mentioned in `text`."""
    if not isinstance(text, str) or not text:
        return []
    return sorted(k for k, rx in _COMPILED.items() if rx.search(text))


def normalise_skill(name: str) -> str | None:
    """Map free text such as 'powerbi' or 'sql server' to a dictionary skill name."""
    n = name.strip().lower()
    for k, rx in _COMPILED.items():
        if k.lower() == n or rx.search(name):
            return k
    return None
