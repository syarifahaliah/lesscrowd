"""Malaysian market: turn the JobStreet dataset into the chatbot's job database.

Input : data/raw_my/jobstreet.csv  (from scripts/download_jobstreet.py; Hugging Face azrai99/job-dataset)
Output: data/processed/lesscrowd_my.db  (same table/view names as the US database: postings, job_skills, pool)
        data/processed/my_prep_report.json

JobStreet records no applicant counts, so these postings are NOT used for training. Their competition
level is predicted by the transfer model trained on LinkedIn (see baselines.TransferModel).
"""
import json
import re
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from .data_prep import clean_text
from .features import WORK_TYPE_MAP_MY
from .skills import extract_skills

SAL_RX = re.compile(r"RM\s*([\d,]+(?:\.\d+)?)\s*(?:[–\-—to]+\s*RM\s*([\d,]+(?:\.\d+)?))?\s*(?:per\s+(month|year|annum|hour|day))?",
                    re.I)


def parse_salary(s):
    """'RM 4,500 – RM 5,000 per month' -> (4500, 5000) in RM per month. Yearly is divided by 12; hourly/daily dropped."""
    if not isinstance(s, str) or "RM" not in s.upper():
        return np.nan, np.nan
    m = SAL_RX.search(s)
    if not m:
        return np.nan, np.nan
    lo = float(m.group(1).replace(",", ""))
    hi = float(m.group(2).replace(",", "")) if m.group(2) else lo
    period = (m.group(3) or "month").lower()
    if period in ("year", "annum"):
        lo, hi = lo / 12, hi / 12
    elif period in ("hour", "day"):
        return np.nan, np.nan
    if lo < 500 or hi > 100000:          # outside a plausible monthly range -> treat as not stated
        return np.nan, np.nan
    return round(lo), round(hi)


def load_jobstreet(path=None) -> pd.DataFrame:
    path = path or (C.RAW_MY_DIR / "jobstreet.csv")
    df = pd.read_csv(path)
    need = {"job_id", "job_title", "company", "descriptions", "location", "type", "salary", "listingDate"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {missing}. Expected the azrai99/job-dataset schema.")
    return df


def build_my(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({
        "job_id": pd.to_numeric(df.job_id, errors="coerce"),
        "title": df.job_title.map(clean_text),
        "company_name": df.company.fillna("").map(clean_text),
        "description": df.descriptions.map(clean_text),
        "location": df.location.fillna("").map(clean_text),
        "category": df.get("category", pd.Series("", index=df.index)).fillna(""),
        "subcategory": df.get("subcategory", pd.Series("", index=df.index)).fillna(""),
        "work_type": df["type"].map(lambda t: WORK_TYPE_MAP_MY.get(str(t).strip(), str(t).strip() or "Other")),
        "salary_text": df.salary.where(df.salary.astype(str).str.lower() != "null"),
        "listed_date": df.listingDate.astype(str).str[:10],
    })
    d = d.dropna(subset=["job_id"])
    d["job_id"] = d.job_id.astype("int64")
    d = d[(d.title != "") & (d.description != "")].drop_duplicates("job_id")
    d = d.drop_duplicates(["company_name", "title", "description"])
    sal = d.salary_text.map(parse_salary)
    d["salary_min_rm"] = [a for a, _ in sal]
    d["salary_max_rm"] = [b for _, b in sal]
    d["salary_value"] = (d.salary_min_rm + d.salary_max_rm) / 2
    d["salary_unit"] = "RM/month"
    low_t, low_d, low_l = d.title.str.lower(), d.description.str.lower(), d.location.str.lower()
    d["remote"] = (low_t.str.contains(r"\b(?:remote|work from home|wfh)\b", regex=True)
                   | low_l.str.contains(r"\bremote\b", regex=True)
                   | low_d.str.contains(r"\b(?:fully remote|100% remote|work from home|remote work|remote position|wfh)\b",
                                        regex=True)).astype(int)
    d["hybrid"] = (low_t + " " + low_d).str.contains(r"\bhybrid\b", regex=True).astype(int)
    d["is_data_role"] = low_t.str.contains(C.DATA_ROLE_PATTERN, regex=True).astype(int)
    early = (low_t.str.contains(C.MY_EARLY_TITLE_PATTERN, regex=True)
             | low_d.str.contains(C.MY_EARLY_DESC_PATTERN, regex=True))
    senior = low_t.str.contains(C.SENIOR_TITLE_PATTERN, regex=True)
    d["is_early_career"] = (early & ~senior).astype(int)
    d["experience_level"] = np.where(low_t.str.contains(r"\bintern(?:ship)?\b", regex=True), "Internship",
                                     np.where(d.is_early_career == 1, "Entry level", None))
    # JobStreet has no experience-level field and many graduate-friendly data jobs never say "junior",
    # so the Malaysian pool keeps every data role WITHOUT a senior title; is_early_career stays as a filter.
    d["in_pool"] = ((d.is_data_role == 1) & ~senior).astype(int)
    d["fine_skills"] = (d.title + " " + d.description).map(lambda s: ";".join(extract_skills(s)))
    d["job_posting_url"] = "https://my.jobstreet.com/job/" + d.job_id.astype(str)
    d["state"] = d.location
    d["industry"] = d.category
    d["applies"] = np.nan          # not recorded by JobStreet
    d["views"] = np.nan
    d["p_crowded"] = np.nan
    d["competition_level"] = None
    return d


def write_my_db(d: pd.DataFrame, path=None):
    path = path or C.MY_DB_PATH
    if path.exists():
        path.unlink()
    cols = ["job_id", "title", "company_name", "location", "state", "remote", "hybrid", "experience_level", "work_type",
            "category", "subcategory", "industry", "salary_text", "salary_min_rm", "salary_max_rm", "salary_value",
            "salary_unit", "listed_date", "is_data_role", "is_early_career", "in_pool", "applies", "views",
            "p_crowded", "competition_level", "job_posting_url", "description"]
    con = sqlite3.connect(path)
    out = d[cols].copy()
    out["description"] = out.description.str[:2500]
    out.to_sql("postings", con, index=False)
    fine = (d[["job_id", "fine_skills"]].assign(skill=d.fine_skills.str.split(";"))
            .explode("skill").query("skill != ''").dropna(subset=["skill"])[["job_id", "skill"]])
    fine.to_sql("job_skills", con, index=False)
    con.executescript("""
        CREATE UNIQUE INDEX ix_post_id ON postings(job_id);
        CREATE INDEX ix_post_pool ON postings(in_pool, remote);
        CREATE INDEX ix_skill_job ON job_skills(job_id);
        CREATE INDEX ix_skill_name ON job_skills(skill);
        CREATE VIEW pool AS SELECT * FROM postings WHERE in_pool = 1;
    """)
    con.commit()
    con.close()
    return len(out), len(fine)


def main(path=None):
    print("Loading JobStreet Malaysia ...", flush=True)
    d = build_my(load_jobstreet(path))
    n, k = write_my_db(d)
    rep = {
        "postings_after_cleaning": int(len(d)),
        "listing_dates": [d.listed_date.min(), d.listed_date.max()],
        "with_salary_rm": int(d.salary_value.notna().sum()),
        "data_roles": int(d.is_data_role.sum()),
        "early_career": int(d.is_early_career.sum()),
        "pool_size": int(d.in_pool.sum()),
        "pool_remote": int(((d.in_pool == 1) & (d.remote == 1)).sum()),
        "pool_hybrid": int(((d.in_pool == 1) & (d.hybrid == 1)).sum()),
        "skill_rows": k,
        "top_pool_titles": d[d.in_pool == 1].title.value_counts().head(10).to_dict(),
    }
    (C.PROCESSED_DIR / "my_prep_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    if rep["pool_size"] < 100:
        print("NOTE: small Malaysian pool. Consider widening DATA_ROLE_PATTERN or MY_EARLY_* patterns in config.py.")


if __name__ == "__main__":
    main()
