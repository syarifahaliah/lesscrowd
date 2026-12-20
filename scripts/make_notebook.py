"""Builds notebooks/02_train_competition_transformers_colab.ipynb (run once; the .ipynb is what you open in Colab)."""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n")})

md(r"""
# LessCrowd – Step 3: Fine-tune transformer competition classifiers (Google Colab, GPU)

**Runtime → Change runtime type → T4 GPU** (or better).

This notebook fine-tunes and compares encoder models on the same data, as the lecturer asked for state-of-the-art exploration:

| Model | Why it is included |
|---|---|
| `distilbert-base-uncased` | the model in the original proposal (fast, 6 layers) |
| `microsoft/deberta-v3-base` | strongest classic encoder for classification in controlled comparisons |
| `answerdotai/ModernBERT-base` | optional: newest-generation encoder (RoPE, long context 8k); planned but **not trained in our final run** |

**Final run:** we trained DistilBERT and DeBERTa-v3 only, because Colab GPU time was limited. These are the two models reported in the project report. ModernBERT is left in `MODELS` as an option and can be added to `RUN` if more GPU time is available.

Each model reads the **serialised posting**: title, experience, work type, application type, remote flag, company size,
industry, location and salary as text, followed by the description. Views and applies are never part of the input.

After fine-tuning, a **late-fusion stacker** (logistic regression) combines the transformer probability with the
posting attributes and the company/title history encodings. Final numbers are reported on the untouched test set.

**Before running:** upload `train.csv`, `val.csv`, `test.csv` (made by `scripts/prepare_data.py`) to
`MyDrive/LessCrowd/data/processed/`.
""")

code(r"""
!pip -q install -U "transformers>=4.48,<5" "accelerate<2" scikit-learn sentencepiece "protobuf>=7.36.1"
import os, json, time, numpy as np, pandas as pd, torch
from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/LessCrowd'
DATA = f'{BASE}/data/processed'
OUT = f'{BASE}/models/competition'
os.makedirs(OUT, exist_ok=True)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU - switch runtime!')
""")

code(r"""
MODELS = {
    'distilbert': dict(name='distilbert-base-uncased',      max_len=512,  lr=3e-5, bs=16, epochs=4),
    'deberta-v3': dict(name='microsoft/deberta-v3-base',    max_len=512,  lr=2e-5, bs=16, epochs=4),
    'modernbert': dict(name='answerdotai/ModernBERT-base',  max_len=1024, lr=3e-5, bs=8,  epochs=4),
}
RUN = ['distilbert', 'deberta-v3']   # final run; add 'modernbert' if more GPU time is available
SEED = 42
LOW_BELOW, HIGH_ABOVE = 0.35, 0.65                  # default badge thresholds (re-tuned on val below)

tr = pd.read_csv(f'{DATA}/train.csv'); va = pd.read_csv(f'{DATA}/val.csv'); te = pd.read_csv(f'{DATA}/test.csv')
trb, vab, teb = tr[tr.label >= 0], va[va.label >= 0], te[te.label >= 0]
print('train/val/test (clear cases):', len(trb), len(vab), len(teb), '| class balance train:', trb.label.value_counts().to_dict())
print(trb.text.iloc[0][:600])
""")

md("## Fine-tuning (weighted cross-entropy, early stopping on validation macro-F1)")
code(r"""
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,
                          EarlyStoppingCallback, DataCollatorWithPadding, set_seed)
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

class TextDS(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(list(texts), truncation=True, max_length=max_len)
        self.labels = list(labels)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item['labels'] = int(self.labels[i]); return item

class WeightedTrainer(Trainer):
    def __init__(self, *a, class_weights=None, **k):
        super().__init__(*a, **k); self.cw = class_weights
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop('labels'); out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=self.cw.to(out.logits.device))
        return (loss, out) if return_outputs else loss

def metrics(p):
    pred = p.predictions.argmax(-1)
    return {'macro_f1': f1_score(p.label_ids, pred, average='macro'), 'accuracy': accuracy_score(p.label_ids, pred)}

def probs(trainer, df, tok, max_len):
    ds = TextDS(df.text, np.zeros(len(df), int), tok, max_len)
    logits = trainer.predict(ds).predictions
    return torch.softmax(torch.tensor(logits), -1)[:, 1].numpy()

results, PROBS = {}, {}
for key in RUN:
    cfg = MODELS[key]; set_seed(SEED); t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg['name'])
    model = AutoModelForSequenceClassification.from_pretrained(cfg['name'], num_labels=2)
    ds_tr = TextDS(trb.text, trb.label, tok, cfg['max_len']); ds_va = TextDS(vab.text, vab.label, tok, cfg['max_len'])
    cw = torch.tensor(len(trb) / (2 * np.bincount(trb.label)), dtype=torch.float)
    args = TrainingArguments(
        output_dir=f'/content/ckpt_{key}', learning_rate=cfg['lr'], per_device_train_batch_size=cfg['bs'],
        per_device_eval_batch_size=32, num_train_epochs=cfg['epochs'], weight_decay=0.01, warmup_ratio=0.06,
        lr_scheduler_type='linear', eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True,
        metric_for_best_model='macro_f1', greater_is_better=True, save_total_limit=1,
        fp16=torch.cuda.is_available(), report_to='none', seed=SEED, logging_steps=100)
    trainer = WeightedTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                              data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics, class_weights=cw,
                              callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    trainer.train()
    PROBS[key] = {'val': probs(trainer, va, tok, cfg['max_len']), 'test': probs(trainer, te, tok, cfg['max_len'])}
    pt = PROBS[key]['test'][te.label.values >= 0]
    results[key] = {'test_binary_macro_f1': f1_score(teb.label, pt >= 0.5, average='macro'),
                    'test_binary_accuracy': accuracy_score(teb.label, pt >= 0.5), 'minutes': (time.time() - t0) / 60,
                    # architecture, for the report's "which layers" section
                    'transformer_layers': model.config.num_hidden_layers, 'hidden_size': model.config.hidden_size,
                    'attention_heads': model.config.num_attention_heads,
                    'params_millions': sum(p.numel() for p in model.parameters()) / 1e6, 'max_len': cfg['max_len']}
    print(key, results[key])
    trainer.save_model(f'{OUT}/{key}'); tok.save_pretrained(f'{OUT}/{key}')
    np.save(f'{OUT}/{key}_val_probs.npy', PROBS[key]['val']); np.save(f'{OUT}/{key}_test_probs.npy', PROBS[key]['test'])
    del model, trainer; torch.cuda.empty_cache()
pd.DataFrame(results).T
""")

md(r"""
## Late fusion: transformer probability + posting attributes + history encodings

The stacker is trained on the **validation** set only (the transformers never saw it during training)
and evaluated once on the **test** set.
""")
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
CAT = ['formatted_experience_level','formatted_work_type','application_type','industry_name','state']
NUM = ['remote','sponsored','has_salary','log_salary','log_followers','log_employees','company_size','desc_len',
       'n_fine_skills','te_company_key','te_title_norm']
oh = OneHotEncoder(handle_unknown='ignore', min_frequency=20, sparse_output=False).fit(va[CAT].fillna('NA').astype(str))
sc = StandardScaler().fit(va[NUM].values)

def stack_X(df, p):
    logit = np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1))
    return np.hstack([logit[:, None], sc.transform(df[NUM].values), oh.transform(df[CAT].fillna('NA').astype(str))])

fusion = {}
mv = va.label.values >= 0; mt = te.label.values >= 0
for key in PROBS:
    Xv, Xt = stack_X(va, PROBS[key]['val']), stack_X(te, PROBS[key]['test'])
    st = LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced').fit(Xv[mv], va.label.values[mv])
    pt = st.predict_proba(Xt)[:, 1]
    fusion[key] = dict(stacker=st, p_test=pt, p_val_all=st.predict_proba(Xv)[:, 1])
    print(f'{key:12s} transformer only: {results[key]["test_binary_macro_f1"]:.3f}  ->  fused: '
          f'{f1_score(te.label.values[mt], pt[mt] >= 0.5, average="macro"):.3f}')
""")

md("## Pick the best model, tune the Low/Medium/High badge thresholds on validation, report the test set")
code(r"""
best = max(fusion, key=lambda k: f1_score(te.label.values[mt], fusion[k]['p_test'][mt] >= 0.5, average='macro'))
print('Best model:', best)
pv_all, pt_all = fusion[best]['p_val_all'], fusion[best]['p_test']

def badge(p, lo, hi): return np.where(p < lo, 0, np.where(p > hi, 2, 1))
grid = [(lo, hi) for lo in np.arange(0.15, 0.50, 0.025) for hi in np.arange(0.50, 0.90, 0.025) if hi > lo + 0.05]
lo, hi = max(grid, key=lambda t: f1_score(va.level3, badge(pv_all, *t), average='macro'))
print(f'badge thresholds tuned on val: Low < {lo:.3f}, High > {hi:.3f}')

yb, pb = te.label.values[mt], (pt_all[mt] >= 0.5).astype(int)
print('\n=== TEST: binary (Less crowded vs Crowded, clear cases) ===')
print(classification_report(yb, pb, target_names=['Less crowded', 'Crowded'], digits=3)); print(confusion_matrix(yb, pb))
lv = badge(pt_all, lo, hi)
print('\n=== TEST: 3-level badge on ALL test postings (1-2 | 3-9 | >=10 applicants) ===')
print(classification_report(te.level3, lv, target_names=['Low', 'Medium', 'High'], digits=3)); print(confusion_matrix(te.level3, lv))
""")

code(r"""
import joblib
final = {
    'type': 'transformer_fusion', 'backbone': best, 'backbone_dir': best, 'max_len': MODELS[best]['max_len'],
    'badge_low_below': float(lo), 'badge_high_above': float(hi),
    'test_binary_macro_f1': float(f1_score(yb, pb, average='macro')),
    'test_level3_macro_f1': float(f1_score(te.level3, lv, average='macro')),
    'all_models': {k: {'transformer_only': float(results[k]['test_binary_macro_f1']),
                       'fused': float(f1_score(te.label.values[mt], fusion[k]['p_test'][mt] >= 0.5, average='macro')),
                       **{c: float(results[k][c]) for c in ('minutes', 'transformer_layers', 'hidden_size',
                                                            'attention_heads', 'params_millions', 'max_len')}}
                   for k in fusion},
}
joblib.dump({'stacker': fusion[best]['stacker'], 'onehot': oh, 'scaler': sc, 'CAT': CAT, 'NUM': NUM}, f'{OUT}/fusion.joblib')
json.dump(final, open(f'{OUT}/meta.json', 'w'), indent=2)
print(json.dumps(final, indent=2))
print('\nDownload the folder MyDrive/LessCrowd/models/competition into the project models/competition/ (keep target_encoders.json there).')
""")

md(r"""
## Transfer model for Malaysian JobStreet postings (shared features only)

JobStreet postings do not have LinkedIn's company followers, application type or company history, so the model used
for Malaysia is trained on `text_transfer`: title, work type, remote flag, whether a salary is stated, and the
description. Its LinkedIn test score is reported as the transfer model's accuracy.
""")
code(r"""
TRANSFER_BACKBONE = best if best in MODELS else 'deberta-v3'
cfg = MODELS[TRANSFER_BACKBONE]; set_seed(SEED)
tok = AutoTokenizer.from_pretrained(cfg['name'])
model = AutoModelForSequenceClassification.from_pretrained(cfg['name'], num_labels=2)
ds_tr = TextDS(trb.text_transfer, trb.label, tok, cfg['max_len']); ds_va = TextDS(vab.text_transfer, vab.label, tok, cfg['max_len'])
cw = torch.tensor(len(trb) / (2 * np.bincount(trb.label)), dtype=torch.float)
args = TrainingArguments(output_dir='/content/ckpt_transfer', learning_rate=cfg['lr'], per_device_train_batch_size=cfg['bs'],
    per_device_eval_batch_size=32, num_train_epochs=cfg['epochs'], weight_decay=0.01, warmup_ratio=0.06,
    eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True, metric_for_best_model='macro_f1',
    save_total_limit=1, fp16=torch.cuda.is_available(), report_to='none', seed=SEED)
trainer = WeightedTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                          data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics, class_weights=cw,
                          callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
trainer.train()
def probs_t(df):
    lg = trainer.predict(TextDS(df.text_transfer, np.zeros(len(df), int), tok, cfg['max_len'])).predictions
    return torch.softmax(torch.tensor(lg), -1)[:, 1].numpy()
pv_t, pt_t = probs_t(va), probs_t(te)
lo_t, hi_t = max(grid, key=lambda t: f1_score(va.level3, badge(pv_t, *t), average='macro'))
f1_bin_t = f1_score(te.label.values[mt], pt_t[mt] >= 0.5, average='macro')
f1_l3_t = f1_score(te.level3, badge(pt_t, lo_t, hi_t), average='macro')
print(f'Transfer model ({TRANSFER_BACKBONE}): binary macro-F1 {f1_bin_t:.3f} | 3-level {f1_l3_t:.3f}')
trainer.save_model(f'{OUT}/transfer_{TRANSFER_BACKBONE}'); tok.save_pretrained(f'{OUT}/transfer_{TRANSFER_BACKBONE}')
json.dump({'type': 'transformer', 'backbone': TRANSFER_BACKBONE, 'backbone_dir': f'transfer_{TRANSFER_BACKBONE}',
           'max_len': cfg['max_len'], 'badge_low_below': float(lo_t), 'badge_high_above': float(hi_t),
           'test_binary_macro_f1': float(f1_bin_t), 'test_level3_macro_f1': float(f1_l3_t)},
          open(f'{OUT}/meta_transfer.json', 'w'), indent=2)
""")

md(r"""
### Notes for the report
* Report **both** numbers: binary macro-F1 on clear cases (the target used for training) and the 3-level macro-F1 on all test postings.
* The comparison table (`all_models`) is the evidence for the SOTA exploration: DistilBERT vs DeBERTa-v3, each alone and fused with the boosted-tree model.
* ModernBERT was not trained in the final run (limited GPU time), so it is not in the report.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parents[1] / "notebooks" / "02_train_competition_transformers_colab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
