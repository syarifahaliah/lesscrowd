"""Step 4: predict competition for every posting in the recommendation pool and store it in the database.

  LESSCROWD_MARKET=MY python scripts/score_pool.py   # JobStreet Malaysia pool, transfer model (default)
  LESSCROWD_MARKET=US python scripts/score_pool.py   # LinkedIn pool, full model
Run again after copying the Colab models into models/competition/.
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from lesscrowd import config as C
from lesscrowd.competition import get_predictor

pred = get_predictor()
if C.MARKET == "MY":
    con = sqlite3.connect(C.MY_DB_PATH)
    pool = pd.read_sql("SELECT job_id, title, description, work_type, remote, salary_value FROM pool", con)
    print(f"Scoring {len(pool)} Malaysian pool postings with {pred.transfer_kind} (shared features)")
    res = pred.predict_shared(pool.to_dict("records"))
else:
    pool = pd.read_csv(C.PROCESSED_DIR / "pool_features.csv")
    print(f"Scoring {len(pool)} LinkedIn pool postings with {pred.kind}")
    res = pred.predict(pool.drop(columns=["te_company_key", "te_title_norm"]).to_dict("records"))
    con = sqlite3.connect(C.US_DB_PATH)
con.executemany("UPDATE postings SET p_crowded=?, competition_level=? WHERE job_id=?",
                [(r["p_crowded"], r["competition_level"], int(j)) for r, j in zip(res, pool.job_id)])
con.commit()
print(pd.read_sql("SELECT competition_level, COUNT(*) AS n, ROUND(AVG(applies),1) AS avg_recorded_applies "
                  "FROM pool GROUP BY competition_level", con))
con.close()
