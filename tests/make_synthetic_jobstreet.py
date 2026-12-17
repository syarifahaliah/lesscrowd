"""TEST ONLY: makes a small fake JobStreet-format file so the Malaysian pipeline can be tested without
the real download. It reuses LinkedIn descriptions with Malaysian companies, places and RM salaries.
Never use it for results.   python tests/make_synthetic_jobstreet.py  -> data/raw_my/jobstreet.csv
"""
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from lesscrowd import config as C

random.seed(0)
con = sqlite3.connect(C.US_DB_PATH)
data = pd.read_sql("SELECT title, description FROM postings WHERE is_data_role = 1 LIMIT 600", con)
other = pd.read_sql("SELECT title, description FROM postings WHERE is_data_role = 0 LIMIT 900", con)
con.close()
places = ["Kuala Lumpur", "Petaling", "Shah Alam/Subang", "Penang", "Johor Bahru", "Cyberjaya", "Seremban District"]
companies = ["Maybank", "Petronas Digital", "Grab Malaysia", "AirAsia", "CIMB Group", "Axiata", "Shopee Malaysia",
             "TM Berhad", "Sunway Group", "Hong Leong Bank"]
types = ["Full time", "Full time", "Full time", "Contract/Temp", "Part time"]
prefix = ["", "Junior ", "Graduate ", "", "Senior ", "Executive, ", "Intern - "]
rows = []
for i, r in enumerate(pd.concat([data, other]).itertuples()):
    lo = random.choice([2500, 3000, 3500, 4000, 4500, 5000])
    rows.append({
        "job_id": 76000000 + i, "job_title": random.choice(prefix) + r.title, "company": random.choice(companies),
        "descriptions": r.description + (" Fresh graduates are encouraged to apply." if i % 3 == 0 else "")
                        + (" Hybrid working arrangement." if i % 5 == 0 else "")
                        + (" This is a work from home role." if i % 11 == 0 else ""),
        "location": random.choice(places), "category": "Information & Communication Technology",
        "subcategory": "Business/Systems Analysts", "role": "data-analyst", "type": random.choice(types),
        "salary": "null" if i % 4 == 0 else f"RM {lo:,} – RM {lo + 1000:,} per month",
        "listingDate": f"2024-0{random.choice([3, 4, 5, 6])}-1{random.randint(0, 9)}T10:00:00Z",
    })
C.RAW_MY_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(C.RAW_MY_DIR / "jobstreet.csv", index=False)
print(f"Synthetic test file with {len(rows)} rows -> {C.RAW_MY_DIR / 'jobstreet.csv'}")
