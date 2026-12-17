# LessCrowd experiment results

## 1. Competition model (test set, binary: less crowded vs crowded)

| Model | Macro-F1 | Accuracy | 3-level macro-F1 | Architecture | Train min |
|---|---|---|---|---|---|
| A. TF-IDF + Logistic Regression (text) | 0.728 | 0.753 | 0.501 | classical ML | – |
| B. Text-SVD + attributes + history (HGB) | 0.741 | 0.763 | 0.497 | classical ML | – |
| C. Transfer model, shared features (for MY) | 0.727 | 0.751 | 0.496 | classical ML | – |
| distilbert (text only) | 0.72 | – | – | 6 layers, 768 hidden, 12 heads, 67M params, 512 tokens | 7.44 |
| distilbert + attributes (late fusion) | 0.723 | – | 0.491 | 6 layers, 768 hidden, 12 heads, 67M params, 512 tokens | 7.44 |
| deberta-v3 (text only) | 0.691 | – | – | 12 layers, 768 hidden, 12 heads, 184M params, 512 tokens | 29.1 |
| deberta-v3 + attributes (late fusion) | 0.708 | – | – | 12 layers, 768 hidden, 12 heads, 184M params, 512 tokens | 29.1 |

Best: **B. Text-SVD + attributes + history (HGB)** with macro-F1 **0.741** (below the 0.75 target).

![](figures/competition_models.png)

### Ensembles (weights, thresholds and stacker chosen on validation only)

| Model | Kind | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| B + DistilBERT (weighted avg, w_B=0.65) | ensemble | 0.728 | 0.749 | 0.769 |
| Stacker: A + B + DistilBERT + DeBERTa-v3 | ensemble | 0.729 | 0.748 | 0.769 |
| Mean of B + DistilBERT + DeBERTa-v3 | ensemble | 0.722 | 0.743 | 0.771 |
| B + DeBERTa-v3 (weighted avg, w_B=0.95) | ensemble | 0.722 | 0.742 | 0.761 |
| B. Boosted trees (text + attributes + history) | single | 0.718 | 0.741 | 0.763 |
| A. TF-IDF + Logistic Regression | single | 0.721 | 0.728 | 0.753 |
| DistilBERT (fine-tuned) | single | 0.713 | 0.72 | 0.742 |
| DeBERTa-v3 (fine-tuned) | single | 0.668 | 0.691 | 0.709 |

Best overall: **B + distilbert (weighted avg, w_B=0.65)**, test macro-F1 **0.749**.

![](figures/ensembles.png)

## 2. Chatbot evaluation

Source: `results_gemini_20261216_1740.json` · LLM: **gemini** · 49 questions

| System | Hallucination % | Statistics correct % | Precision@5 | Out-of-scope rejected % | Tool routing % | Avg seconds | Avg LLM calls |
|---|---|---|---|---|---|---|---|
| Plain RAG (baseline) | 83.7 | 0 | 0.743 | 80 | – | 3.74 | 1 |
| LessCrowd (fast path) | 25 | 64.5 | 0.975 | 100 | 100 | 21.4 | 1.63 |
| LessCrowd without verifier | 25 | 64.5 | 0.975 | 100 | 100 | 21.4 | 1.63 |
| LessCrowd, full agent loop | 16.3 | 76.7 | 0.925 | 100 | 100 | 17 | 2.69 |
| LessCrowd without SQL tool | 70.5 | 0 | 0.925 | 100 | 100 | 9.35 | 1.63 |

Hallucination % = share of answers containing a number, job or competition level that does not match the database. Lower is better.

![](figures/hallucination.png)
![](figures/efficiency.png)

Response time in seconds is reported in the table but not charted: network drops during the run added long retry waits, so LLM calls per question is the more reliable efficiency measure.

Ablation: the verifier removes **0.0 percentage points** of hallucination.
