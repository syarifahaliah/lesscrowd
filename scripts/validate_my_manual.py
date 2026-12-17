"""Small real-world check of the Malaysian predictions (optional, but strengthens the report).

JobStreet publishes no applicant-count dataset, but some live job pages may show how many people applied.
1)  python scripts/validate_my_manual.py --make 40
      -> eval/my_manual_check.csv with 40 pool jobs (predictions are hidden so the checking is unbiased)
2)  Open each job_posting_url, and type the applicant count you see (or leave blank if none is shown)
    in the column observed_applicants. Only record what the page shows publicly; do not scrape.
3)  python scripts/validate_my_manual.py --score
      -> compares the model's Low/Medium/High with the observed counts (1-2 | 3-9 | >=10)
Note: live postings are newer than the 2024 dataset, so pick jobs that are still open, or use current
JobStreet data-analyst postings and paste their text into the app's predictor instead.
"""
import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from lesscrowd import config as C

PATH = C.EVAL_DIR / "my_manual_check.csv"
ap = argparse.ArgumentParser()
ap.add_argument("--make", type=int)
ap.add_argument("--score", action="store_true")
a = ap.parse_args()

if a.make:
    con = sqlite3.connect(C.MY_DB_PATH)
    df = pd.read_sql("SELECT job_id, title, company_name, location, listed_date, job_posting_url FROM pool "
                     f"ORDER BY RANDOM() LIMIT {a.make}", con)
    df["observed_applicants"] = ""
    df.to_csv(PATH, index=False)
    print(f"Wrote {len(df)} rows to {PATH}. Fill in observed_applicants, then run --score.")

if a.score:
    chk = pd.read_csv(PATH)
    chk = chk[pd.to_numeric(chk.observed_applicants, errors="coerce").notna()].copy()
    con = sqlite3.connect(C.MY_DB_PATH)
    pred = pd.read_sql("SELECT job_id, competition_level, p_crowded FROM pool", con)
    chk = chk.merge(pred, on="job_id")
    obs = np.digitize(chk.observed_applicants.astype(float), C.LEVEL3_CUTS)
    lv = chk.competition_level.map({"Low": 0, "Medium": 1, "High": 2})
    print(f"{len(chk)} jobs with an observed count")
    print("3-level macro-F1:", round(f1_score(obs, lv, average="macro"), 3))
    print("Confusion (rows = observed Low/Medium/High):\n", confusion_matrix(obs, lv, labels=[0, 1, 2]))
    print("Spearman correlation p_crowded vs applicants:",
          round(chk[["p_crowded", "observed_applicants"]].astype(float).corr(method="spearman").iloc[0, 1], 3))
