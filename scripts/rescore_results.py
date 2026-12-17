"""Clean an evaluation results file after a run where some requests failed (e.g. the internet dropped).

Answers that start with "ERROR" were never produced by a model, so they must not count as hallucinations.
This marks them as failed requests, recomputes the summary without them, and saves the file again.
Usage:  python scripts/rescore_results.py            (newest eval/results_*.json that is not a stub run)
        python scripts/rescore_results.py eval/results_gemini_XXXX.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd import config as C  # noqa: E402
from lesscrowd.evaluation import summarise  # noqa: E402

if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    files = sorted(C.EVAL_DIR.glob("results_*.json"), key=lambda p: p.stat().st_mtime)
    files = [f for f in files if "_stub_" not in f.name] or files
    if not files:
        sys.exit("No eval/results_*.json found - run scripts/evaluate.py first.")
    path = files[-1]

data = json.loads(path.read_text())
rows, failed = [], 0
for r in data["rows"]:
    if "error" not in r and str(r.get("answer", "")).startswith("ERROR"):
        r = {"id": r["id"], "type": r["type"], "mode": r["mode"], "error": r["answer"][:300]}
        failed += 1
    rows.append(r)
# a no-verifier row copies its LessCrowd answer, so drop it when that LessCrowd answer failed
bad = {(r["id"]) for r in rows if r["mode"] == "lesscrowd" and "error" in r}
rows = [r for r in rows if not (r["mode"] == "lesscrowd_no_verifier" and r["id"] in bad)]

data["rows"] = rows
data["summary"] = summarise(rows, data["summary"].get("llm", "?"))
path.write_text(json.dumps(data, indent=2))
print(f"{path.name}: {failed} failed requests excluded; {data['summary']['n_questions']} questions scored for LessCrowd")
print(json.dumps(data["summary"], indent=2))
