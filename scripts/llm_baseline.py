"""Experiment A: can a large language model judge competition zero-shot, without training?

Gemini reads the same 200 test postings (a fixed, class-balanced-to-the-test-set random sample) and estimates the
probability that each was crowded. We compare its macro-F1 with our trained models on exactly the same postings.
This answers "why train a model instead of just asking an LLM?".

  set -a; source .env; set +a
  LESSCROWD_LLM=gemini python scripts/llm_baseline.py            # ~200 calls, ~15 minutes (paced for 15 per minute)
  python scripts/llm_baseline.py --n 50                          # a quicker, smaller run
Safe to stop and run again: answers already received are kept in eval/llm_baseline_raw.jsonl.
Writes eval/llm_baseline.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd import config as C  # noqa: E402
from lesscrowd.llm import get_llm, parse_json  # noqa: E402

SYSTEM = """You estimate competition for job postings on LinkedIn (April 2024, mostly United States).
A posting is CROWDED if it received 10 or more applicants, LESS CROWDED if it received only 1 or 2.
In this data about 32% of postings are crowded and 68% less crowded.
Read the posting and return JSON only: {"p_crowded": <probability between 0 and 1>, "reason": "<at most 15 words>"}"""


def describe(r):
    def v(x):
        return "not stated" if pd.isna(x) or x == "" else x
    return (f"Title: {r.title}\nWork type: {v(r.formatted_work_type)}\nExperience level: {v(r.formatted_experience_level)}\n"
            f"Location (state): {v(r.state)}\nRemote allowed: {'yes' if r.remote == 1 else 'no'}\n"
            f"Salary stated: {'yes' if r.has_salary == 1 else 'no'}\nApplication type: {v(r.application_type)}\n"
            f"Industry: {v(r.industry_name)}\nDescription (start): {str(r.text)[:1500]}")


class FakeLLM:
    """Offline stand-in to test the script without an API key."""
    def chat(self, messages, json_mode=False):
        return json.dumps({"p_crowded": random.random(), "reason": "fake"})


def boot_ci(y, pred, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    s = [f1_score(y[i], pred[i], average="macro") for i in (rng.integers(0, len(y), len(y)) for _ in range(reps))]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--pause", type=float, default=4.2, help="seconds between calls (15 per minute on the free tier)")
    ap.add_argument("--provider", default=None, help="gemini (default from LESSCROWD_LLM) or fake")
    ap.add_argument("--score-only", action="store_true", help="no new API calls: score the answers already saved")
    a = ap.parse_args()

    va = pd.read_csv(C.PROCESSED_DIR / "val.csv")
    te = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    mv, mt = va.label.values >= 0, te.label.values >= 0
    tev = te[mt].reset_index(drop=True)
    # same sample every run: stratified by class, random_state 42
    idx = (tev.groupby("label", group_keys=False)
           .apply(lambda g: g.sample(round(a.n * len(g) / len(tev)), random_state=42)).index.sort_values())
    sample = tev.loc[idx]

    raw_path = C.EVAL_DIR / ("llm_baseline_raw_fake.jsonl" if a.provider == "fake" else "llm_baseline_raw.jsonl")
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["job_id"]] = rec
    llm = FakeLLM() if a.provider == "fake" else (None if a.score_only else get_llm(a.provider))
    model_name = getattr(llm, "model", None) or C.GEMINI_MODEL
    todo = [] if a.score_only else [r for r in sample.itertuples() if int(r.job_id) not in done]
    print(f"{len(sample)} postings in the sample, {len(done)} already answered, {len(todo)} to ask ({model_name})")
    with raw_path.open("a") as f:
        for k, r in enumerate(todo, 1):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": describe(r)}]
            try:
                ans = parse_json(llm.chat(msgs, json_mode=True))
                if isinstance(ans, list):  # the model sometimes wraps its JSON object in a list
                    ans = ans[0] if ans and isinstance(ans[0], dict) else {}
                p = float(ans.get("p_crowded"))
                rec = {"job_id": int(r.job_id), "p_crowded": min(1.0, max(0.0, p)), "reason": str(ans.get("reason", ""))[:200]}
            except Exception as e:  # keep going; a failed posting is retried next run
                print(f"  [{k}/{len(todo)}] failed: {str(e)[:150]}")
                time.sleep(a.pause)
                continue
            done[rec["job_id"]] = rec
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 10 == 0:
                print(f"  [{k}/{len(todo)}] answered")
            if a.provider != "fake":
                time.sleep(a.pause)

    got = sample[sample.job_id.astype(int).isin(done)]
    if len(got) < 20:
        sys.exit("Too few answers yet - run again later.")
    y = got.label.values
    p_llm = np.array([done[int(j)]["p_crowded"] for j in got.job_id])

    # our models on the same postings
    b = joblib.load(C.COMPETITION_MODEL_DIR / "cpu_model.joblib")
    p_b = b.predict_proba(got)
    pos = got.index.values
    d_val = np.load(C.EVAL_DIR / "transformer_probs" / "distilbert_val_probs.npy")[mv]
    d_te = np.load(C.EVAL_DIR / "transformer_probs" / "distilbert_test_probs.npy")[mt]
    b_val = b.predict_proba(va[mv])
    ens_val = 0.65 * b_val + 0.35 * d_val
    ts = np.arange(0.30, 0.71, 0.01)
    yv = va.label.values[mv]
    t = float(max(ts, key=lambda x: f1_score(yv, (ens_val >= x).astype(int), average="macro")))
    p_ens = 0.65 * p_b + 0.35 * d_te[pos]

    rows = [("Gemini zero-shot (" + str(model_name) + ")", (p_llm >= 0.5).astype(int)),
            ("B. Gradient boosting (HGB)", (p_b >= 0.5).astype(int)),
            ("DistilBERT (fine-tuned)", (d_te[pos] >= 0.5).astype(int)),
            ("Ensemble: 0.65 HGB + 0.35 DistilBERT", (p_ens >= t).astype(int))]
    out = {"n": int(len(got)), "n_crowded": int(y.sum()), "llm": str(model_name), "results": []}
    print(f"\nSame {len(got)} test postings ({int(y.sum())} crowded):\n")
    print("| Model | Macro-F1 | 95% CI | Predicted crowded % |\n|---|---|---|---|")
    for name, pr in rows:
        f = f1_score(y, pr, average="macro")
        lo, hi = boot_ci(y, pr)
        out["results"].append({"model": name, "macro_f1": round(f, 4), "ci": [round(lo, 3), round(hi, 3)],
                               "pred_crowded_pct": round(100 * pr.mean(), 1)})
        print(f"| {name} | {f:.3f} | {lo:.3f}–{hi:.3f} | {100 * pr.mean():.1f} |")
    dest = C.EVAL_DIR / ("llm_baseline_fake.json" if a.provider == "fake" else "llm_baseline.json")
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
