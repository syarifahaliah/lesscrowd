"""Step 1: clean the Kaggle dataset, build labels, the SQLite job database and training splits.

Run:  python scripts/prepare_data.py
Input:  data/raw/ (unzipped Kaggle "LinkedIn Job Postings (2023-2024)")
Output: data/processed/lesscrowd.db, data/processed/{train,val,test}.csv,
        models/competition/target_encoders.json, data/processed/prep_report.json
"""
import json
import re
import sqlite3
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .features import add_basic_features, fit_target_encoding, apply_target_encoding, save_encoders, \
    serialize_for_transformer, serialize_transfer, TE_KEYS
from .skills import extract_skills

URL_RX = re.compile(r"https?://\S+|www\.\S+")
WS_RX = re.compile(r"\s+")


def clean_text(s):
    if not isinstance(s, str):
        return ""
    s = URL_RX.sub(" ", s)
    return WS_RX.sub(" ", s).strip()


def load_raw() -> pd.DataFrame:
    R = C.RAW_DIR
    print("Loading postings.csv ...", flush=True)
    df = pd.read_csv(R / "postings.csv")
    emp = (pd.read_csv(R / "companies/employee_counts.csv")
           .sort_values("time_recorded").drop_duplicates("company_id", keep="last"))
    comp = pd.read_csv(R / "companies/companies.csv", usecols=["company_id", "company_size", "country"])
    ind = (pd.read_csv(R / "jobs/job_industries.csv")
           .merge(pd.read_csv(R / "mappings/industries.csv"), on="industry_id")
           .drop_duplicates("job_id")[["job_id", "industry_name"]])
    broad = (pd.read_csv(R / "jobs/job_skills.csv").merge(pd.read_csv(R / "mappings/skills.csv"), on="skill_abr"))
    broad_join = broad.groupby("job_id").skill_name.apply(lambda s: ";".join(sorted(set(s)))).rename("broad_skills")
    df = (df.merge(emp[["company_id", "employee_count", "follower_count"]], on="company_id", how="left")
            .merge(comp, on="company_id", how="left")
            .merge(ind, on="job_id", how="left")
            .merge(broad_join, on="job_id", how="left"))
    return df, broad


def build(df: pd.DataFrame) -> pd.DataFrame:
    print("Cleaning and engineering columns ...", flush=True)
    d = df.copy()
    d["title"] = d["title"].fillna("").map(clean_text)
    d["description"] = d["description"].map(clean_text)
    d = d[(d.title != "") & (d.description != "")].drop_duplicates("job_id")
    d = d.drop_duplicates(["company_name", "title", "description"])
    low_t, low_l, low_d = d.title.str.lower(), d.location.fillna("").str.lower(), d.description.str.lower()
    d["remote"] = ((d.remote_allowed.fillna(0) == 1) | low_t.str.contains("remote") | low_l.str.contains("remote")
                   | low_d.str.contains(C.REMOTE_TEXT_PATTERN, regex=True)).astype(int)
    d["state"] = d.location.fillna("").str.split(",").str[-1].str.strip().replace("", "NA")
    d["fine_skills"] = (d.title + " " + d.description).map(lambda s: ";".join(extract_skills(s)))
    d["is_data_role"] = low_t.str.contains(C.DATA_ROLE_PATTERN, regex=True).astype(int)
    d["is_early_career"] = d.formatted_experience_level.isin(C.EARLY_CAREER_LEVELS).astype(int)
    senior = low_t.str.contains(C.SENIOR_TITLE_PATTERN, regex=True)
    d["in_pool"] = (d.is_data_role.astype(bool) & d.is_early_career.astype(bool) & ~senior).astype(int)
    d["listed_date"] = pd.to_datetime(d.original_listed_time, unit="ms").dt.strftime("%Y-%m-%d")
    # ---- labels (applies is recorded for ~19% of postings; missing values are not treated as zero)
    d["applies_recorded"] = d.applies.notna().astype(int)
    a = d.applies
    d["label"] = np.where(a.isna(), -1, np.where(a <= C.LABEL_LOW_MAX_APPLIES, 0,
                          np.where(a >= C.LABEL_HIGH_MIN_APPLIES, 1, -1))).astype(int)
    d["level3"] = np.where(a.isna(), -1, np.digitize(a.fillna(0), C.LEVEL3_CUTS)).astype(int)
    return add_basic_features(d)


def split(d: pd.DataFrame):
    lab = d[d.applies_recorded == 1]
    tr, rest = train_test_split(lab.index, test_size=0.30, stratify=lab.level3, random_state=C.RANDOM_STATE)
    va, te = train_test_split(rest, test_size=0.50, stratify=lab.loc[rest, "level3"], random_state=C.RANDOM_STATE)
    d["split"] = ""
    d.loc[tr, "split"], d.loc[va, "split"], d.loc[te, "split"] = "train", "val", "test"
    return d


def write_db(d: pd.DataFrame, broad: pd.DataFrame, path):
    print(f"Writing SQLite database {path} ...", flush=True)
    if path.exists():
        path.unlink()
    cols = ["job_id", "title", "company_name", "company_id", "location", "state", "remote", "formatted_experience_level",
            "formatted_work_type", "application_type", "industry_name", "company_size", "employee_count",
            "follower_count", "min_salary", "med_salary", "max_salary", "pay_period", "currency",
            "normalized_salary", "listed_date", "is_data_role", "is_early_career", "in_pool",
            "applies", "views", "applies_recorded", "level3", "job_posting_url", "description"]
    out = d[cols].copy()
    out["description"] = out.description.str[:2500]
    out = out.rename(columns={"formatted_experience_level": "experience_level", "formatted_work_type": "work_type",
                              "industry_name": "industry"})
    out["salary_value"] = out["normalized_salary"]
    out["salary_unit"] = "USD/year"
    out["p_crowded"] = np.nan
    out["competition_level"] = None
    con = sqlite3.connect(path)
    out.to_sql("postings", con, index=False)
    fine = (d[["job_id", "fine_skills"]].assign(skill=d.fine_skills.str.split(";"))
            .explode("skill").query("skill != ''").dropna(subset=["skill"])[["job_id", "skill"]])
    fine.to_sql("job_skills", con, index=False)
    broad[broad.job_id.isin(d.job_id)][["job_id", "skill_name"]].rename(columns={"skill_name": "category"}) \
        .to_sql("job_skill_categories", con, index=False)
    con.executescript("""
        CREATE UNIQUE INDEX ix_post_id ON postings(job_id);
        CREATE INDEX ix_post_pool ON postings(in_pool, remote);
        CREATE INDEX ix_skill_job ON job_skills(job_id);
        CREATE INDEX ix_skill_name ON job_skills(skill);
        CREATE INDEX ix_cat_job ON job_skill_categories(job_id);
        CREATE VIEW pool AS SELECT * FROM postings WHERE in_pool = 1;
    """)
    con.commit()
    con.close()
    return len(out), len(fine)


def export_splits(d: pd.DataFrame):
    print("Fitting company/title history encodings on the training split ...", flush=True)
    tr = d[d.split == "train"]
    oof, enc = fit_target_encoding(tr, tr.applies, seed=C.RANDOM_STATE)
    C.COMPETITION_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_encoders(enc, C.COMPETITION_MODEL_DIR / "target_encoders.json")
    te_all = apply_target_encoding(d, enc)
    d[[f"te_{k}" for k in TE_KEYS]] = te_all
    d.loc[tr.index, [f"te_{k}" for k in TE_KEYS]] = oof     # out-of-fold values inside train
    print("Serialising text for transformers ...", flush=True)
    keep = ["job_id", "split", "label", "level3", "applies", "title", "text", "text_transfer"] + \
           ["formatted_experience_level", "formatted_work_type", "application_type", "industry_name", "state",
            "remote", "sponsored", "has_salary", "log_salary", "log_followers", "log_employees", "company_size",
            "desc_len", "n_fine_skills", "te_company_key", "te_title_norm"]
    lab = d[d.split != ""].copy()
    lab["description"] = lab.description.str[:3000]
    lab["text"] = lab.apply(serialize_for_transformer, axis=1)
    lab["text_transfer"] = lab.apply(serialize_transfer, axis=1)
    for s in ("train", "val", "test"):
        lab[lab.split == s][keep].to_csv(C.PROCESSED_DIR / f"{s}.csv", index=False)
    return d


def main():
    t0 = time.time()
    raw, broad = load_raw()
    d = build(raw)
    d = split(d)
    d = export_splits(d)
    n_post, n_skill = write_db(d, broad, C.DB_PATH)
    # tabular features for every posting, used later to score the pool with the CPU model
    feat_cols = ["job_id", "company_id", "title", "description", "company_name", "location", "normalized_salary", "follower_count",
                 "employee_count", "formatted_experience_level", "formatted_work_type", "application_type",
                 "industry_name", "state", "remote", "sponsored", "has_salary", "log_salary", "log_followers",
                 "log_employees", "company_size", "desc_len", "n_fine_skills", "te_company_key", "te_title_norm", "in_pool"]
    pool = d[d.in_pool == 1][feat_cols].copy()
    pool["description"] = pool.description.str[:3000]
    pool.to_csv(C.PROCESSED_DIR / "pool_features.csv", index=False)
    rep = {
        "postings_after_cleaning": int(len(d)),
        "applies_recorded": int(d.applies_recorded.sum()),
        "binary_label_counts": d[d.label >= 0].label.value_counts().sort_index().to_dict(),
        "level3_counts": d[d.level3 >= 0].level3.value_counts().sort_index().to_dict(),
        "split_sizes": d[d.split != ""].split.value_counts().to_dict(),
        "binary_trainable_in_train": int(((d.split == "train") & (d.label >= 0)).sum()),
        "pool_size": int(d.in_pool.sum()),
        "pool_remote": int((d.in_pool & d.remote).sum()),
        "db_rows": n_post, "skill_rows": n_skill,
        "seconds": round(time.time() - t0, 1),
    }
    rep = json.loads(json.dumps(rep, default=int))
    with open(C.PROCESSED_DIR / "prep_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
