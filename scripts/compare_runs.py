"""Before/after comparison on the statistics questions: evaluation v2 vs the re-run with the SQL join-count check.

  python scripts/compare_runs.py eval/v2_results_gemini.json eval/results_gemini_<new>.json
Both files are scored with the corrected context rule (pool size is not a hallucination), so only the SQL fix differs.
Mode names: v2 'lesscrowd' (fast path for statistics too) = new 'lesscrowd_fast_all'; full loop = full loop.
Writes eval/sql_fix_comparison.json
"""
import json
import sys
from math import comb, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd.evaluation import _close, numbers_in_answer  # noqa: E402

PAIRS = [("lesscrowd", "lesscrowd_fast_all", "Fast path (in the app)"),
         ("lesscrowd_full_loop", "lesscrowd_full_loop", "Full agent loop")]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def rescore(rows, qs, pool_total):
    out = {}
    for r in rows:
        if "error" in r or r["type"] != "stats":
            continue
        q = qs[r["id"]]
        gold = [float(v) for v in q["gold"].values() if v is not None]
        nums = numbers_in_answer(r["answer"], q["question"])
        wrong = [x for x in nums if not any(_close(x, g) for g in gold) and not _close(x, pool_total)]
        key_ok = (q["key"] is None and all(any(_close(x, float(g)) for x in nums) for g in q["gold"].values())) or \
                 (q["key"] is not None and any(_close(x, float(q["gold"][q["key"]])) for x in nums))
        out[(r["mode"], r["id"])] = {"halluc": bool(wrong) or not key_ok, "correct": key_ok and not wrong,
                                     "calls": r.get("llm_calls") or 0}
    return out


def main(old_path, new_path, q_path=ROOT / "eval" / "questions.json"):
    qs = {q["id"]: q for q in json.loads(Path(q_path).read_text())}
    pool_total = max(float(q["gold"]["total"]) for q in qs.values() if q.get("gold") and q["gold"].get("total"))
    old = rescore(json.loads(Path(old_path).read_text())["rows"], qs, pool_total)
    new = rescore(json.loads(Path(new_path).read_text())["rows"], qs, pool_total)
    res = []
    print("| System (statistics questions) | Before: correct % | After: correct % | Before: hallucination % | "
          "After: hallucination % | Questions | Fixed / broken | McNemar p | LLM calls before → after |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m_old, m_new, label in PAIRS:
        ids = [i for (m, i) in old if m == m_old and (m_new, i) in new]
        if not ids:
            continue
        n = len(ids)
        ob = sum(old[(m_old, i)]["correct"] for i in ids)
        nb = sum(new[(m_new, i)]["correct"] for i in ids)
        oh = sum(old[(m_old, i)]["halluc"] for i in ids)
        nh = sum(new[(m_new, i)]["halluc"] for i in ids)
        fixed = sum(not old[(m_old, i)]["correct"] and new[(m_new, i)]["correct"] for i in ids)
        broken = sum(old[(m_old, i)]["correct"] and not new[(m_new, i)]["correct"] for i in ids)
        p = mcnemar(fixed, broken)
        co = sum(old[(m_old, i)]["calls"] for i in ids) / n
        cn = sum(new[(m_new, i)]["calls"] for i in ids) / n
        rec = {"system": label, "n": n, "correct_before_pct": round(100 * ob / n, 1),
               "correct_after_pct": round(100 * nb / n, 1),
               "correct_after_ci": [round(100 * x, 1) for x in wilson(nb, n)],
               "halluc_before_pct": round(100 * oh / n, 1), "halluc_after_pct": round(100 * nh / n, 1),
               "fixed": fixed, "broken": broken, "mcnemar_p": p,
               "calls_before": round(co, 2), "calls_after": round(cn, 2)}
        res.append(rec)
        print(f"| {label} | {rec['correct_before_pct']} | {rec['correct_after_pct']} | {rec['halluc_before_pct']} | "
              f"{rec['halluc_after_pct']} | {n} | {fixed} / {broken} | {p:.2g} | {co:.2f} → {cn:.2f} |")
    dest = ROOT / "eval" / "sql_fix_comparison.json"
    dest.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main(*sys.argv[1:])
