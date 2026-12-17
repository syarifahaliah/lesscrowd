"""Competition predictor used by the chatbot (tool: predict_competition).

Loads the fine-tuned transformer + fusion stacker exported from the Colab notebook
(models/competition/meta.json). If that is missing or PyTorch/transformers are not
installed, it falls back to the CPU gradient-boosting model from run_baselines.py.
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .features import add_basic_features, apply_target_encoding, load_encoders, serialize_for_transformer, \
    serialize_transfer, WORK_TYPE_MAP_MY
from .skills import extract_skills

LEVELS = ["Low", "Medium", "High"]


class CompetitionPredictor:
    def __init__(self, model_dir=C.COMPETITION_MODEL_DIR):
        self.dir = model_dir
        self.encoders = load_encoders(model_dir / "target_encoders.json")
        meta_path = model_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"type": "cpu"}
        self.low = self.meta.get("badge_low_below", C.BADGE_LOW_BELOW)
        self.high = self.meta.get("badge_high_above", C.BADGE_HIGH_ABOVE)
        self.kind = "cpu"
        if self.meta.get("type") == "transformer_fusion":
            try:
                import torch  # noqa: F401
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                bdir = model_dir / self.meta["backbone_dir"]
                self.tok = AutoTokenizer.from_pretrained(bdir)
                self.model = AutoModelForSequenceClassification.from_pretrained(bdir).eval()
                self.fusion = joblib.load(model_dir / "fusion.joblib")
                self.kind = f"transformer:{self.meta['backbone']}"
            except Exception as e:  # missing packages or files -> CPU model
                print(f"[competition] transformer unavailable ({e}); using CPU model")
        if self.kind == "cpu":
            self.cpu = joblib.load(model_dir / "cpu_model.joblib")
        # ---- transfer model (shared features) for Malaysian postings and pasted job ads
        self.transfer_kind, tmeta = "transfer-cpu", model_dir / "meta_transfer.json"
        self.tmeta = json.loads(tmeta.read_text()) if tmeta.exists() else {}
        if self.tmeta.get("type") == "transformer":
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                tdir = model_dir / self.tmeta["backbone_dir"]
                self.ttok = AutoTokenizer.from_pretrained(tdir)
                self.tmodel = AutoModelForSequenceClassification.from_pretrained(tdir).eval()
                self.transfer_kind = f"transfer-transformer:{self.tmeta['backbone']}"
            except Exception as e:
                print(f"[competition] transfer transformer unavailable ({e}); using CPU transfer model")
        if self.transfer_kind == "transfer-cpu":
            self.tcpu = joblib.load(model_dir / "transfer_cpu_model.joblib")
        self.tlow = self.tmeta.get("badge_low_below", self.low)
        self.thigh = self.tmeta.get("badge_high_above", self.high)

    # -------------------------------------------------------------- features
    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        for c in ["title", "description", "company_name", "location"]:
            df[c] = df.get(c, "").fillna("") if c in df else ""
        if "fine_skills" not in df:
            df["fine_skills"] = (df.title + " " + df.description).map(lambda s: ";".join(extract_skills(s)))
        if "state" not in df:
            df["state"] = df.location.fillna("").str.split(",").str[-1].str.strip().replace("", "NA")
        df = add_basic_features(df)
        te = apply_target_encoding(df, self.encoders)
        df["te_company_key"], df["te_title_norm"] = te[:, 0], te[:, 1]
        df["text"] = df.apply(serialize_for_transformer, axis=1)
        return df

    def _p_transformer(self, df):
        import torch
        ps = []
        with torch.no_grad():
            for i in range(0, len(df), 16):
                enc = self.tok(list(df.text.iloc[i:i + 16]), truncation=True, max_length=self.meta["max_len"],
                               padding=True, return_tensors="pt")
                ps.append(torch.softmax(self.model(**enc).logits, -1)[:, 1].numpy())
        p = np.concatenate(ps)
        f = self.fusion
        logit = np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1))
        X = np.hstack([logit[:, None], f["scaler"].transform(df[f["NUM"]].values),
                       f["onehot"].transform(df[f["CAT"]].fillna("NA").astype(str))])
        return f["stacker"].predict_proba(X)[:, 1]

    @staticmethod
    def _levels(p, lo, hi):
        out = []
        for prob in p:
            lvl = 0 if prob < lo else (2 if prob > hi else 1)
            out.append({"p_crowded": round(float(prob), 3), "competition_level": LEVELS[lvl]})
        return out

    def predict(self, rows: list[dict]) -> list[dict]:
        """Full model: LinkedIn postings with all posting attributes."""
        df = self._frame(rows)
        p = self._p_transformer(df) if self.kind != "cpu" else self.cpu.predict_proba(df)
        return self._levels(p, self.low, self.high)

    def predict_shared(self, rows: list[dict]) -> list[dict]:
        """Transfer model: shared features only. Used for Malaysian postings and pasted job ads."""
        df = pd.DataFrame(rows)
        for c in ("title", "description"):
            if c not in df:
                df[c] = ""
            df[c] = df[c].fillna("").astype(str)
        if "formatted_work_type" not in df:
            wt = df["work_type"] if "work_type" in df else pd.Series("NA", index=df.index)
            df["formatted_work_type"] = wt.map(lambda t: WORK_TYPE_MAP_MY.get(t, t) if isinstance(t, str) else "NA")
        if "normalized_salary" not in df:
            df["normalized_salary"] = df["salary_value"] if "salary_value" in df else np.nan
        if "fine_skills" not in df:
            df["fine_skills"] = (df.title + " " + df.description).map(lambda s: ";".join(extract_skills(s)))
        df = add_basic_features(df)
        df["text_transfer"] = df.apply(serialize_transfer, axis=1)
        if self.transfer_kind == "transfer-cpu":
            p = self.tcpu.predict_proba(df)
        else:
            import torch
            ps = []
            with torch.no_grad():
                for i in range(0, len(df), 16):
                    enc = self.ttok(list(df.text_transfer.iloc[i:i + 16]), truncation=True,
                                    max_length=self.tmeta.get("max_len", 512), padding=True, return_tensors="pt")
                    ps.append(torch.softmax(self.tmodel(**enc).logits, -1)[:, 1].numpy())
            p = np.concatenate(ps)
        return self._levels(p, self.tlow, self.thigh)

    def explain_inputs(self) -> str:
        return (f"model={self.kind}; badge thresholds Low<{self.low:.2f}, High>{self.high:.2f}; "
                "inputs are posting-time fields only (no views/applies)")


@lru_cache(maxsize=1)
def get_predictor() -> CompetitionPredictor:
    return CompetitionPredictor()
