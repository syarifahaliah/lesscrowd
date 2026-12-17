"""Posting-time features shared by training, the baselines and the live app.

Leakage rule: nothing here may use `applies`, `views` or anything derived from
them for the posting being predicted. Company and title history encodings are
built from *training* postings only (out-of-fold inside the training set).
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

CAT_COLS = ["formatted_experience_level", "formatted_work_type", "application_type", "industry_name", "state"]
NUM_COLS = ["remote", "sponsored", "has_salary", "log_salary", "log_followers", "log_employees",
            "company_size", "desc_len", "n_fine_skills"]
TE_KEYS = ["company_key", "title_norm"]

APPLY_NAMES = {"SimpleOnsiteApply": "Easy Apply on LinkedIn", "ComplexOnsiteApply": "Apply on LinkedIn (long form)",
               "OffsiteApply": "Apply on company website", "UnknownApply": "Unknown"}


def title_norm(title: str) -> str:
    t = re.sub(r"[^a-z ]", " ", str(title).lower()).split()
    return " ".join(t[:4])


def _col(d, name, default=np.nan):
    return d[name] if name in d else pd.Series(default, index=d.index)


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["description"] = _col(d, "description", "").fillna("").astype(str)
    d["title"] = _col(d, "title", "").fillna("").astype(str)
    d["remote"] = pd.to_numeric(_col(d, "remote", 0), errors="coerce").fillna(0).astype(int)
    d["sponsored"] = pd.to_numeric(_col(d, "sponsored", 0), errors="coerce").fillna(0).astype(int)
    sal = pd.to_numeric(_col(d, "normalized_salary"), errors="coerce")
    d["has_salary"] = sal.notna().astype(int)
    d["log_salary"] = np.log1p(sal.fillna(0).clip(0, 1e6))
    d["log_followers"] = np.log1p(pd.to_numeric(_col(d, "follower_count"), errors="coerce").fillna(0))
    d["log_employees"] = np.log1p(pd.to_numeric(_col(d, "employee_count"), errors="coerce").fillna(0))
    d["company_size"] = pd.to_numeric(_col(d, "company_size"), errors="coerce").fillna(-1)
    d["desc_len"] = np.log1p(d["description"].fillna("").str.len())
    d["n_fine_skills"] = _col(d, "fine_skills", "").fillna("").map(lambda s: len([x for x in s.split(";") if x]))
    d["title_norm"] = d["title"].map(title_norm)
    cid = pd.to_numeric(d["company_id"], errors="coerce") if "company_id" in d else pd.Series(np.nan, index=d.index)
    d["company_key"] = cid.map(lambda v: "NA" if pd.isna(v) else str(int(v)))
    for c in CAT_COLS:
        d[c] = d[c].fillna("NA").astype(str) if c in d else "NA"
    return d


def fit_target_encoding(train: pd.DataFrame, target: pd.Series, prior_weight: float = 5.0, seed: int = 42):
    """Out-of-fold smoothed mean encoding of log(1+applies) for company and title.

    Returns (oof_matrix_for_train, encoders) where encoders can transform new rows.
    """
    y = np.log1p(target.astype(float))
    g = float(y.mean())
    oof = np.zeros((len(train), len(TE_KEYS)))
    encoders = {"global": g, "maps": {}}
    for j, key in enumerate(TE_KEYS):
        keys = train[key].astype(str).reset_index(drop=True)
        yy = y.reset_index(drop=True)
        for a, b in KFold(5, shuffle=True, random_state=seed).split(keys):
            s = pd.DataFrame({"k": keys.iloc[a], "y": yy.iloc[a]}).groupby("k").y.agg(["sum", "count"])
            m = (s["sum"] + prior_weight * g) / (s["count"] + prior_weight)
            oof[b, j] = keys.iloc[b].map(m).fillna(g).values
        s = pd.DataFrame({"k": keys, "y": yy}).groupby("k").y.agg(["sum", "count"])
        m = (s["sum"] + prior_weight * g) / (s["count"] + prior_weight)
        encoders["maps"][key] = {k: float(v) for k, v in m.items()}
    return oof, encoders


def apply_target_encoding(df: pd.DataFrame, encoders) -> np.ndarray:
    g = encoders["global"]
    return np.column_stack([df[k].astype(str).map(encoders["maps"][k]).fillna(g).values for k in TE_KEYS])


def save_encoders(encoders, path):
    with open(path, "w") as f:
        json.dump(encoders, f)


def load_encoders(path):
    with open(path) as f:
        return json.load(f)


def serialize_for_transformer(row) -> str:
    """Turn one posting into a single text so a transformer sees text AND posting attributes.

    Serialising tabular attributes into the input text lets the encoder attend to them
    together with the description, without a custom fusion head.
    """
    sal = row.get("normalized_salary")
    sal_txt = f"${float(sal):,.0f} per year" if pd.notna(sal) and sal else "not stated"
    fol = row.get("follower_count")
    emp = row.get("employee_count")
    parts = [
        f"Title: {row.get('title', '')}",
        f"Experience: {row.get('formatted_experience_level', 'NA')}",
        f"Work type: {row.get('formatted_work_type', 'NA')}",
        f"Application: {APPLY_NAMES.get(row.get('application_type'), row.get('application_type', 'NA'))}",
        f"Remote: {'yes' if int(row.get('remote', 0) or 0) else 'no'}",
        f"Company: {row.get('company_name', '')} (followers {int(fol) if pd.notna(fol) else 'unknown'}, "
        f"employees {int(emp) if pd.notna(emp) else 'unknown'})",
        f"Industry: {row.get('industry_name', 'NA')}",
        f"Location: {row.get('location', '')}",
        f"Salary: {sal_txt}",
    ]
    return " | ".join(parts) + " || Description: " + str(row.get("description", ""))


def tabular_matrix(df: pd.DataFrame, onehot, te_matrix: np.ndarray) -> np.ndarray:
    """Numeric + one-hot categorical + target encodings, as one dense matrix."""
    cat = onehot.transform(df[CAT_COLS])
    cat = cat.toarray() if hasattr(cat, "toarray") else cat
    return np.hstack([df[NUM_COLS].values.astype(float), cat, te_matrix])


# ------------------------------------------------------------------ transfer model (shared features)
# Features that exist in BOTH LinkedIn (training) and JobStreet Malaysia (where the chatbot is used).
# Company followers, LinkedIn application type, US salary values and company history are left out
# on purpose, so the model never relies on information Malaysian postings do not have.
TRANSFER_CAT_COLS = ["formatted_work_type"]
TRANSFER_NUM_COLS = ["remote", "has_salary", "desc_len", "n_fine_skills"]
WORK_TYPE_MAP_MY = {"Full time": "Full-time", "Part time": "Part-time", "Contract/Temp": "Contract",
                    "Casual/Vacation": "Temporary"}


def serialize_transfer(row) -> str:
    parts = [
        f"Title: {row.get('title', '')}",
        f"Work type: {row.get('formatted_work_type', 'NA')}",
        f"Remote: {'yes' if int(row.get('remote', 0) or 0) else 'no'}",
        f"Salary stated: {'yes' if int(row.get('has_salary', 0) or 0) else 'no'}",
    ]
    return " | ".join(parts) + " || Description: " + str(row.get("description", ""))
