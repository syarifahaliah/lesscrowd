"""Step 6: build the 50-question test set and compare plain RAG with LessCrowd.

  python scripts/evaluate.py --build                 # (re)create eval/questions.json from the database
  python scripts/evaluate.py --llm ollama            # run both modes with your local LLM
  python scripts/evaluate.py --llm gemini --limit 10 # quick check
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lesscrowd.evaluation import build_question_set, run_evaluation

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--llm", default=None, help="ollama | gemini | stub")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--ablation", action="store_true", help="also run the ablation variants (about 2x more API calls)")
ap.add_argument("--modes", default=None,
                help="comma-separated systems to run, e.g. lesscrowd,lesscrowd_fast_all (fewer API calls)")
ap.add_argument("--types", default=None, help="comma-separated question types to run, e.g. stats")
ap.add_argument("--pause", type=float, default=0, help="seconds to wait between questions (free API tiers)")
a = ap.parse_args()
if a.build:
    print(f"Built {len(build_question_set())} questions -> eval/questions.json")
if a.llm:
    print(json.dumps(run_evaluation(a.llm, a.limit, a.pause, a.ablation, a.modes.split(",") if a.modes else None,
                                       a.types.split(",") if a.types else None), indent=2))
