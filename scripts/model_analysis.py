"""Evidence for the competition model: confidence intervals, paired comparisons and error analysis.

1. Bootstrap 95% confidence intervals of test macro-F1 for each model and the best ensemble (2,000 resamples).
2. Paired bootstrap: is the ensemble really better than model B, model A and DistilBERT on the same postings?
3. Error analysis of the ensemble: confusion matrix and macro-F1 / error rate by subgroup
   (work type, experience level, remote, salary stated, application type, description length).
Same split, weights and threshold rule as scripts/ensemble_experiment.py (tuned on validation only).
Usage:  python scripts/model_analysis.py          Writes eval/model_analysis.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd import config as C  # noqa: E402

PROB_DIR = C.EVAL_DIR / "transformer_probs"
W_B = 0.65          # ensemble weight chosen on validation in ensemble_experiment.py
B_RESAMPLES = 2000
rng = np.random.default_rng(42)


def mf1(y, p, t=0.5):
    return f1_score(y, (p >= t).astype(int), average="macro")


def tune_threshold(y, p):
    ts = np.arange(0.30, 0.71, 0.01)
    return float(max(ts, key=lambda t: mf1(y, p, t)))


def boot_ci(y, pred):
    n = len(y)
    s = []
    for _ in range(B_RESAMPLES):
        i = rng.integers(0, n, n)
        s.append(f1_score(y[i], pred[i], average="macro"))
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def paired_boot(y, pa, pb):
    """Difference macro-F1(a) - macro-F1(b) on the same resampled postings."""
    n = len(y)
    d = []
    for _ in range(B_RESAMPLES):
        i = rng.integers(0, n, n)
        d.append(f1_score(y[i], pa[i], average="macro") - f1_score(y[i], pb[i], average="macro"))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def main():
    tr = pd.read_csv(C.PROCESSED_DIR / "train.csv")
    va = pd.read_csv(C.PROCESSED_DIR / "val.csv")
    te = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    trb = tr[tr.label >= 0]
    mv, mt = va.label.values >= 0, te.label.values >= 0
    yv, yt = va.label.values[mv], te.label.values[mt]
    tev = te[mt].reset_index(drop=True)

    P = {}
    tf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
    lr = LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced").fit(tf.fit_transform(trb.text), trb.label)
    P["A. TF-IDF + logistic regression"] = (lr.predict_proba(tf.transform(va.text[mv]))[:, 1],
                                            lr.predict_proba(tf.transform(te.text[mt]))[:, 1])
    b = joblib.load(C.COMPETITION_MODEL_DIR / "cpu_model.joblib")
    P["B. Gradient boosting (HGB)"] = (b.predict_proba(va[mv]), b.predict_proba(te[mt]))
    for name, label in (("distilbert", "DistilBERT"), ("deberta-v3", "DeBERTa-v3-base")):
        fv, ft = PROB_DIR / f"{name}_val_probs.npy", PROB_DIR / f"{name}_test_probs.npy"
        if fv.exists() and ft.exists():
            P[label] = (np.load(fv)[mv], np.load(ft)[mt])
    if "DistilBERT" not in P:
        sys.exit("eval/transformer_probs/distilbert_*_probs.npy not found")

    preds = {k: (pt >= 0.5).astype(int) for k, (pv, pt) in P.items()}
    ev = W_B * P["B. Gradient boosting (HGB)"][0] + (1 - W_B) * P["DistilBERT"][0]
    et = W_B * P["B. Gradient boosting (HGB)"][1] + (1 - W_B) * P["DistilBERT"][1]
    t = tune_threshold(yv, ev)
    ENS = "Ensemble: 0.65 HGB + 0.35 DistilBERT"
    preds[ENS] = (et >= t).astype(int)

    out = {"n_test": int(len(yt)), "threshold": round(t, 2), "models": [], "paired": [], "subgroups": []}
    print(f"Test postings: {len(yt)} (crowded {int(yt.sum())}, less crowded {int((1 - yt).sum())}); "
          f"ensemble threshold {t:.2f} (tuned on validation)\n")
    print("| Model | Test macro-F1 | 95% CI (bootstrap) |\n|---|---|---|")
    for k, pr in preds.items():
        lo, hi = boot_ci(yt, pr)
        f = f1_score(yt, pr, average="macro")
        out["models"].append({"model": k, "macro_f1": round(f, 4), "ci": [round(lo, 3), round(hi, 3)]})
        print(f"| {k} | {f:.3f} | {lo:.3f}–{hi:.3f} |")

    print("\n| Comparison | Mean difference | 95% CI | Share of resamples with no gain |\n|---|---|---|---|")
    for other in ("B. Gradient boosting (HGB)", "A. TF-IDF + logistic regression", "DistilBERT"):
        m, lo, hi, p = paired_boot(yt, preds[ENS], preds[other])
        out["paired"].append({"a": ENS, "b": other, "mean_diff": round(m, 4), "ci": [round(lo, 4), round(hi, 4)],
                              "p_no_gain": round(p, 3)})
        print(f"| Ensemble vs {other} | {m:+.3f} | {lo:+.3f} to {hi:+.3f} | {p:.3f} |")

    cm = confusion_matrix(yt, preds[ENS])
    out["confusion"] = {"rows_actual_cols_predicted": ["less crowded", "crowded"], "matrix": cm.tolist()}
    print(f"\nConfusion matrix (rows = actual, columns = predicted; less crowded, crowded):\n{cm}")

    e = preds[ENS]
    tev = tev.assign(_y=yt, _p=e, _err=(e != yt).astype(int))
    tev["desc_length"] = pd.qcut(tev.desc_len, 4, labels=["shortest 25%", "short", "long", "longest 25%"])
    tev["salary_stated"] = tev.has_salary.map({1: "yes", 0: "no"})
    tev["remote_allowed"] = tev.remote.map({1: "yes", 0: "no"})
    groups = [("formatted_work_type", "Work type"), ("formatted_experience_level", "Experience level"),
              ("remote_allowed", "Remote allowed"), ("salary_stated", "Salary stated"),
              ("application_type", "Application type"), ("desc_length", "Description length")]
    print("\n| Group | Value | Postings | Actually crowded % | Error rate % | Macro-F1 |\n|---|---|---|---|---|---|")
    for col, label in groups:
        if col not in tev:
            continue
        for val, g in tev.groupby(col, observed=True):
            if len(g) < 40:
                continue
            f = f1_score(g._y, g._p, average="macro") if g._y.nunique() > 1 else float("nan")
            rec = {"group": label, "value": str(val), "n": int(len(g)), "crowded_pct": round(100 * g._y.mean(), 1),
                   "error_pct": round(100 * g._err.mean(), 1), "macro_f1": round(f, 3)}
            out["subgroups"].append(rec)
            print(f"| {label} | {val} | {len(g)} | {rec['crowded_pct']} | {rec['error_pct']} | {rec['macro_f1']} |")

    dest = C.EVAL_DIR / "model_analysis.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
