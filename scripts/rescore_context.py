"""Re-score an existing results file with the corrected rule for context numbers, without calling the LLM again.

Error analysis of evaluation v2 showed answers like "Out of 591 total entry-level data jobs, 129 state a salary"
counted as hallucinations because 591 (the pool size) was not in that question's gold answer. This keeps the
original (strict) score and adds the corrected one, so the report can show both.
Usage:  python scripts/rescore_context.py eval/v2_results_gemini.json eval/questions.json
Writes <results>_rescored.json and prints both tables.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd.evaluation import _close, numbers_in_answer, summarise  # noqa: E402

res_path = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/v2_results_gemini.json")
q_path = Path(sys.argv[2] if len(sys.argv) > 2 else "eval/questions.json")
data = json.loads(res_path.read_text())
qs = {q["id"]: q for q in json.loads(q_path.read_text())}
# the whole pool's size = the largest 'total' in any gold answer (591 for JobStreet Malaysia)
pool_total = max(float(q["gold"]["total"]) for q in qs.values() if q.get("gold") and q["gold"].get("total"))

changed = []
for r in data["rows"]:
    if "error" in r or r["type"] != "stats":
        continue
    q = qs[r["id"]]
    gold = [float(v) for v in q["gold"].values() if v is not None]
    nums = numbers_in_answer(r["answer"], q["question"])
    wrong_strict = [x for x in nums if not any(_close(x, g) for g in gold)]
    wrong = [x for x in wrong_strict if not _close(x, pool_total)]
    key_ok = (q["key"] is None and all(any(_close(x, float(g)) for x in nums) for g in q["gold"].values())) or \
             (q["key"] is not None and any(_close(x, float(q["gold"][q["key"]])) for x in nums))
    new_h = bool(wrong) or not key_ok
    r["hallucinated_strict"] = r["hallucinated"]
    if new_h != r["hallucinated"]:
        changed.append((r["mode"], r["id"]))
    r.update(hallucinated=new_h, correct=key_ok and not wrong, wrong_numbers=wrong)

strict = data["summary"]
data["summary"] = summarise(data["rows"], strict.get("llm", "?"))
data["summary"]["strict_summary"] = strict
dest = res_path.with_name(res_path.stem + "_rescored.json")
dest.write_text(json.dumps(data, indent=2))

print(f"pool size used as context: {pool_total:.0f}; answers re-scored: {len(changed)}")
for m, i in changed:
    print(f"  {m}: {i}")
print("\n| System | Hallucination strict % | Hallucination corrected % | Stats correct strict % | Stats correct corrected % |")
print("|---|---|---|---|---|")
for m in data["summary"]["modes"]:
    s, c = strict[m], data["summary"][m]
    print(f"| {m} | {s['hallucination_rate_pct']} | {c['hallucination_rate_pct']} | {s['stats_correct_pct']} | {c['stats_correct_pct']} |")
print(f"\nwrote {dest}")
