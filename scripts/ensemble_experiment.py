"""Ensemble experiment: combine the classical models with the fine-tuned transformers.

Inputs
  data/processed/val.csv, test.csv            (same split as Colab)
  models/competition/cpu_model.joblib          (model B, from run_baselines.py)
  eval/transformer_probs/<name>_{val,test}_probs.npy   (downloaded from Drive: LessCrowd/models/competition)
Every weight, threshold and stacker is chosen on the VALIDATION set only; the test set is scored once.
Writes eval/ensemble_results.json.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lesscrowd import config as C  # noqa: E402

PROB_DIR = C.EVAL_DIR / "transformer_probs"


def f1(y, p, t=0.5):
    return f1_score(y, (p >= t).astype(int), average="macro")


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main():
    tr = pd.read_csv(C.PROCESSED_DIR / "train.csv")
    va = pd.read_csv(C.PROCESSED_DIR / "val.csv")
    te = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    trb = tr[tr.label >= 0]
    mv, mt = va.label.values >= 0, te.label.values >= 0
    yv, yt = va.label.values[mv], te.label.values[mt]

    P = {}   # name -> (val probs on clear cases, test probs on clear cases)
    # A: TF-IDF + LR (refit, seconds)
    tf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
    lr = LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced").fit(tf.fit_transform(trb.text), trb.label)
    P["A_tfidf_lr"] = (lr.predict_proba(tf.transform(va.text[mv]))[:, 1], lr.predict_proba(tf.transform(te.text[mt]))[:, 1])
    # B: boosted trees with history encodings
    b = joblib.load(C.COMPETITION_MODEL_DIR / "cpu_model.joblib")
    P["B_hgb"] = (b.predict_proba(va[mv]), b.predict_proba(te[mt]))
    # transformers from Colab
    for name in ("distilbert", "deberta-v3", "modernbert"):
        fv, ft = PROB_DIR / f"{name}_val_probs.npy", PROB_DIR / f"{name}_test_probs.npy"
        if fv.exists() and ft.exists():
            pv, pt = np.load(fv), np.load(ft)
            if len(pv) != len(va) or len(pt) != len(te):
                sys.exit(f"{name}: probability files do not match val/test length - wrong split?")
            P[name] = (pv[mv], pt[mt])

    rows = []
    for k, (pv, pt) in P.items():
        rows.append({"model": k, "kind": "single", "val_macro_f1": f1(yv, pv), "test_macro_f1": f1(yt, pt),
                     "test_accuracy": accuracy_score(yt, pt >= 0.5)})

    def add(name, pv, pt, note):
        # threshold tuned on validation
        ts = np.arange(0.30, 0.71, 0.01)
        t = max(ts, key=lambda x: f1(yv, pv, x))
        rows.append({"model": name, "kind": "ensemble", "note": note, "threshold": round(float(t), 2),
                     "val_macro_f1": f1(yv, pv, t), "test_macro_f1": f1(yt, pt, t),
                     "test_accuracy": accuracy_score(yt, pt >= t)})

    trans = [k for k in ("distilbert", "deberta-v3", "modernbert") if k in P]
    # 1) weighted average of B and each transformer (weight tuned on val)
    for k in trans:
        ws = np.linspace(0, 1, 21)
        w = max(ws, key=lambda w: max(f1(yv, w * P["B_hgb"][0] + (1 - w) * P[k][0], t) for t in np.arange(0.3, 0.71, 0.02)))
        add(f"B + {k} (weighted avg, w_B={w:.2f})", w * P["B_hgb"][0] + (1 - w) * P[k][0],
            w * P["B_hgb"][1] + (1 - w) * P[k][1], "weight and threshold tuned on val")
    # 2) logistic-regression stacker over all model logits, trained with 5-fold CV on val, applied to test
    names = list(P)
    Xv = np.column_stack([logit(P[k][0]) for k in names])
    Xt = np.column_stack([logit(P[k][1]) for k in names])
    from sklearn.model_selection import cross_val_predict
    st = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    pv_cv = cross_val_predict(st, Xv, yv, cv=5, method="predict_proba")[:, 1]
    st.fit(Xv, yv)
    add(f"Stacker over {'+'.join(names)}", pv_cv, st.predict_proba(Xt)[:, 1], "LR stacker fitted on val (CV for threshold)")
    # 3) simple mean of B and all transformers
    if trans:
        add(f"Mean of B + {'+'.join(trans)}", np.mean([P[k][0] for k in ["B_hgb"] + trans], 0),
            np.mean([P[k][1] for k in ["B_hgb"] + trans], 0), "no weights; threshold tuned on val")

    df = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    pd.set_option("display.width", 200)
    print(df[["model", "kind", "val_macro_f1", "test_macro_f1", "test_accuracy"]].round(4).to_string(index=False))
    (C.EVAL_DIR / "ensemble_results.json").write_text(json.dumps(df.round(4).to_dict("records"), indent=2))
    print(f"\nwrote {C.EVAL_DIR / 'ensemble_results.json'}")


if __name__ == "__main__":
    main()
