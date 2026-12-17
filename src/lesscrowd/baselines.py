"""Step 2 (CPU): classical baselines and the CPU fallback competition model.

* Baseline A (from the proposal): TF-IDF of the posting text + Logistic Regression.
* Baseline B (stronger classical): TF-IDF->SVD text + posting attributes + company/title
  history encodings, with Histogram Gradient Boosting. This is also the model the
  app uses when no fine-tuned transformer is available.

Run:  python scripts/run_baselines.py
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import OneHotEncoder

from . import config as C
from .features import CAT_COLS, NUM_COLS, TRANSFER_CAT_COLS, TRANSFER_NUM_COLS


def badge(p):
    p = np.asarray(p)
    return np.where(p < C.BADGE_LOW_BELOW, 0, np.where(p > C.BADGE_HIGH_ABOVE, 2, 1))


def evaluate(name, p_test, test):
    """Binary metrics on clear cases + 3-level metrics on every test posting."""
    clean = test.label >= 0
    yb, pb = test.label[clean].values, (p_test[clean] >= 0.5).astype(int)
    lv_pred = badge(p_test)
    res = {
        "model": name,
        "binary_macro_f1": round(f1_score(yb, pb, average="macro"), 4),
        "binary_accuracy": round(accuracy_score(yb, pb), 4),
        "binary_confusion": confusion_matrix(yb, pb).tolist(),
        "binary_report": classification_report(yb, pb, target_names=["Less crowded", "Crowded"], output_dict=True),
        "level3_macro_f1_all_test": round(f1_score(test.level3, lv_pred, average="macro"), 4),
        "level3_confusion_all_test": confusion_matrix(test.level3, lv_pred).tolist(),
        "n_binary_test": int(clean.sum()), "n_all_test": int(len(test)),
    }
    print(f"{name:45s} binary macro-F1={res['binary_macro_f1']:.3f}  acc={res['binary_accuracy']:.3f}  "
          f"| 3-level macro-F1 (all test)={res['level3_macro_f1_all_test']:.3f}", flush=True)
    return res


class TabularTextModel:
    """TF-IDF->SVD + attributes + history encodings -> HistGradientBoosting. Picklable."""

    def __init__(self, n_svd=128):
        self.tfidf = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                     stop_words="english")
        self.svd = TruncatedSVD(n_svd, random_state=C.RANDOM_STATE)
        self.onehot = OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False)
        self.clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=63,
                                                  class_weight="balanced", early_stopping=True,
                                                  random_state=C.RANDOM_STATE)

    def _X(self, df, fit=False):
        text = df["title"].fillna("") + " . " + df["text"].fillna("")
        if fit:
            S = self.svd.fit_transform(self.tfidf.fit_transform(text))
            O = self.onehot.fit_transform(df[CAT_COLS].fillna("NA").astype(str))
        else:
            S = self.svd.transform(self.tfidf.transform(text))
            O = self.onehot.transform(df[CAT_COLS].fillna("NA").astype(str))
        te = df[["te_company_key", "te_title_norm"]].values.astype(float)
        return np.hstack([S, O, df[NUM_COLS].values.astype(float), te])

    def fit(self, df, y):
        self.clf.fit(self._X(df, fit=True), y)
        return self

    def predict_proba(self, df):
        return self.clf.predict_proba(self._X(df))[:, 1]


class TransferModel:
    """Shared-features model applied to Malaysian JobStreet postings.

    Uses only what both datasets have: title + description text, work type, remote flag,
    whether a salary is stated, description length and number of skills.
    """

    def __init__(self):
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        self.pipe = Pipeline([
            ("cols", ColumnTransformer([
                ("text", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                         stop_words="english"), "text_transfer"),
                ("cat", OneHotEncoder(handle_unknown="ignore"), TRANSFER_CAT_COLS),
                ("num", StandardScaler(), TRANSFER_NUM_COLS)])),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ])

    def fit(self, df, y):
        self.pipe.fit(df[["text_transfer"] + TRANSFER_CAT_COLS + TRANSFER_NUM_COLS].fillna({"formatted_work_type": "NA"}), y)
        return self

    def predict_proba(self, df):
        X = df[["text_transfer"] + TRANSFER_CAT_COLS + TRANSFER_NUM_COLS].fillna({"formatted_work_type": "NA"})
        return self.pipe.predict_proba(X)[:, 1]


def main():
    t0 = time.time()
    tr = pd.read_csv(C.PROCESSED_DIR / "train.csv")
    te = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    trb = tr[tr.label >= 0]
    results = []

    # ---- Baseline A: TF-IDF + Logistic Regression on text only
    tf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
    lr = LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced")
    lr.fit(tf.fit_transform(trb.text), trb.label)
    results.append(evaluate("A. TF-IDF + Logistic Regression (text)", lr.predict_proba(tf.transform(te.text))[:, 1], te))

    # ---- Baseline B: tabular + text + history encodings, gradient boosting
    m = TabularTextModel().fit(trb, trb.label)
    p_test = m.predict_proba(te)
    results.append(evaluate("B. Text-SVD + attributes + history (HGB)", p_test, te))

    # ---- C: transfer model (shared features only) - the one applied to Malaysian postings
    tm = TransferModel().fit(trb, trb.label)
    results.append(evaluate("C. Transfer model, shared features (for MY)", tm.predict_proba(te), te))

    C.COMPETITION_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, C.COMPETITION_MODEL_DIR / "cpu_model.joblib")
    joblib.dump(tm, C.COMPETITION_MODEL_DIR / "transfer_cpu_model.joblib")
    with open(C.EVAL_DIR / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved CPU model and results in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
