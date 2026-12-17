"""Sanity check of the LinkedIn -> JobStreet Malaysia transfer (there are no Malaysian applicant counts to test on).

If the transfer is sensible, the transfer model should reproduce on JobStreet the same directions that are
TRUE in the LinkedIn data: e.g. if remote LinkedIn jobs are more often crowded, remote JobStreet jobs should get a
higher predicted p_crowded. This compares, feature by feature, the real crowded rate on LinkedIn (test set) with the
predicted p_crowded on the Malaysian pool, plus Malaysia-only checks (Kuala Lumpur vs elsewhere, salary bands).
Usage:  python scripts/transfer_check.py          Writes eval/transfer_check.json
"""
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd import config as C  # noqa: E402


def main():
    te = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    li = te[te.label >= 0].copy()
    con = sqlite3.connect(C.MY_DB_PATH)
    my = pd.read_sql("SELECT * FROM pool", con)
    con.close()
    my = my[my.p_crowded.notna()].copy()
    out = {"linkedin_n": int(len(li)), "jobstreet_pool_n": int(len(my)),
           "levels": my.competition_level.value_counts().to_dict(), "shared": [], "malaysia_only": []}

    li["remote_g"] = li.remote.map({1: "remote", 0: "not remote"})
    my["remote_g"] = my.remote.map({1: "remote", 0: "not remote"})
    li["salary_g"] = li.has_salary.map({1: "salary stated", 0: "no salary"})
    my["salary_g"] = my.salary_value.notna().map({True: "salary stated", False: "no salary"})
    li["work_g"] = li.formatted_work_type
    my["work_g"] = my.work_type

    print(f"LinkedIn test postings with a label: {len(li)}; JobStreet pool postings scored: {len(my)}")
    print(f"JobStreet predicted levels: {out['levels']}\n")
    print("| Feature | Value | LinkedIn: actually crowded % (n) | JobStreet: mean predicted p_crowded (n) |")
    print("|---|---|---|---|")
    for col, label in (("remote_g", "Remote"), ("salary_g", "Salary"), ("work_g", "Work type")):
        for val in sorted(set(li[col].dropna()) | set(my[col].dropna())):
            a, b = li[li[col] == val], my[my[col] == val]
            if len(a) < 30 or len(b) < 10:
                continue
            rec = {"feature": label, "value": val, "linkedin_crowded_pct": round(100 * a.label.mean(), 1),
                   "linkedin_n": int(len(a)), "jobstreet_mean_p": round(b.p_crowded.mean(), 3),
                   "jobstreet_n": int(len(b))}
            out["shared"].append(rec)
            print(f"| {label} | {val} | {rec['linkedin_crowded_pct']} ({len(a)}) | {rec['jobstreet_mean_p']} ({len(b)}) |")

    print("\n| Malaysia only | Value | Postings | Mean predicted p_crowded | High % | Low % |\n|---|---|---|---|---|---|")
    my["place"] = my.location.fillna("").str.contains("Kuala Lumpur", case=False).map(
        {True: "Kuala Lumpur", False: "elsewhere"})
    my["hybrid_g"] = my.hybrid.map({1: "hybrid", 0: "not hybrid"})
    sal = my[my.salary_value.notna()].copy()
    if len(sal) >= 20:
        sal["band"] = pd.qcut(sal.salary_value, 3, labels=["lowest third", "middle third", "highest third"])
    for frame, col, label in ((my, "place", "Location"), (my, "hybrid_g", "Hybrid"),
                              (sal, "band", "Salary band (RM/month)")):
        if col not in frame:
            continue
        for val, g in frame.groupby(col, observed=True):
            rec = {"feature": label, "value": str(val), "n": int(len(g)), "mean_p": round(g.p_crowded.mean(), 3),
                   "high_pct": round(100 * (g.competition_level == "High").mean(), 1),
                   "low_pct": round(100 * (g.competition_level == "Low").mean(), 1)}
            if col == "band":
                rec["salary_range"] = [float(g.salary_value.min()), float(g.salary_value.max())]
            out["malaysia_only"].append(rec)
            print(f"| {label} | {val} | {len(g)} | {rec['mean_p']} | {rec['high_pct']} | {rec['low_pct']} |")

    agree = []
    for label in ("Remote", "Salary"):
        rs = [r for r in out["shared"] if r["feature"] == label]
        if len(rs) == 2:
            li_dir = rs[0]["linkedin_crowded_pct"] > rs[1]["linkedin_crowded_pct"]
            my_dir = rs[0]["jobstreet_mean_p"] > rs[1]["jobstreet_mean_p"]
            agree.append({"feature": label, "same_direction": bool(li_dir == my_dir)})
    out["direction_agreement"] = agree
    print(f"\nSame direction on LinkedIn (real) and JobStreet (predicted): {agree}")
    dest = C.EVAL_DIR / "transfer_check.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
