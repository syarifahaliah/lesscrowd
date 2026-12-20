# LessCrowd

**An agentic RAG chatbot for finding less crowded early-career data jobs in Malaysia**

CSC649 Special Topics · Group A4CDCS2305A · Universiti Teknologi MARA
Lecturer: Ts. Dr. Zaaba bin Ahmad

| Member | Student ID |
|---|---|
| Alya Adriana binti Hamzani | 2024415362 |
| Ainun Fatma binti Mohd Tarmizi | 2024238694 |
| Syarifah Nuraliah binti Syed Badrul | 2024201798 |
| Umi Kalsum binti Jamaluddin | 2024234552 |

---

## What it does

Fresh graduates cannot see how many people have already applied for a job on JobStreet Malaysia, so they often apply
to the most crowded postings. LessCrowd:

1. **Predicts competition** for each posting (Low / Medium / High) with a trained model, before anyone applies.
2. **Recommends less crowded early-career data jobs** in Malaysia through a chatbot that remembers the user's skills.
3. **Answers statistics questions with exact numbers** computed from the database with SQL, and a **verifier** removes
   any number, job or competition level that a tool did not return.

## Key results

| Experiment | Result |
|---|---|
| Best competition model (HGB + DistilBERT ensemble) | **0.749 macro-F1** (95% CI 0.730–0.766), accuracy 0.770, on 2,321 unseen test postings |
| Zero-shot LLM (Gemini 3.5 Flash-Lite) on the same 200 postings | 0.530 macro-F1 vs 0.681 for the ensemble |
| Hallucination, Plain RAG baseline | 83.7% of answers |
| Hallucination, LessCrowd before the SQL fix | 25.0% (fast path), 16.3% (full agent loop) |
| Hallucination, LessCrowd after error analysis and fix | **2.3%** (fast path, used in the app), **0%** (full agent loop) |
| Statistics questions correct, before → after the fix | 71.0% → 96.8% (McNemar p = 0.021) |

Full tables: `eval/RESULTS.md` (evaluation v2, before the SQL fix). Re-run after the fix: `eval/results_gemini_20261216_2314.json`. Charts: `eval/figures/` (matplotlib, made by `scripts/make_results.py`).

![Single models vs ensembles](eval/figures/ensembles.png)
![Hallucination rate](eval/figures/hallucination.png)

## Datasets

| Dataset | Role | Link |
|---|---|---|
| LinkedIn Job Postings 2023–2024 (Kaggle, arshkon) | Trains and tests the competition model (it records applicants per posting) | https://www.kaggle.com/datasets/arshkon/linkedin-job-postings |
| JobStreet Malaysia job dataset (Hugging Face, azrai99) | The 591 Malaysian early-career data jobs the chatbot recommends | https://huggingface.co/datasets/azrai99/job-dataset |

The datasets, trained models and API keys are **not** in this repository (see `.gitignore`).
Download the datasets from the links above and follow "How to run".

**Label:** less crowded = 1–2 applicants, crowded = 10 or more (3–9 left out as unclear). In the app, the model's
probability becomes a badge: Low below 0.275, High above 0.675, Medium in between (tuned on validation data).

## How it works

```
Question → Router (rules for common requests) → Gemini agent (plans tool calls)
         → Tools: search_jobs (RAG retrieval) · compute_stats (text-to-SQL, self-correcting) · predict_competition · memory
         → Verifier (removes any number not returned by a tool) → Answer with Low / Medium / High badges
```

Main files:

| File | Purpose |
|---|---|
| `src/lesscrowd/agent.py` | The LessCrowd agent loop, fast-path router, and the Plain RAG baseline |
| `src/lesscrowd/sql_tool.py` | `compute_stats`: read-only text-to-SQL with self-correction and the join-count check from our error analysis |
| `src/lesscrowd/verifier.py` | Checks every number, job ID and competition level against tool results |
| `src/lesscrowd/competition.py` | `predict_competition`: model probability → Low / Medium / High |
| `src/lesscrowd/retrieval.py` | `search_jobs`: TF-IDF retrieval with optional dense (BGE) hybrid search |
| `src/lesscrowd/memory.py` | User profile (skills, jobs already shown) |
| `app/` | Flask web app |
| `notebooks/02_train_competition_transformers_colab.ipynb` | Fine-tunes DistilBERT and DeBERTa-v3 on a Colab T4 GPU |

## How to run (Mac or Linux, Python 3.10+)

We ran the project with Python 3.12 and scikit-learn 1.10. A saved model can only be loaded with the scikit-learn version it was trained with, so train the models on the same machine that runs the app.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Data: put the Kaggle LinkedIn files in data/raw/ (postings.csv + companies/ jobs/ mappings/)
python scripts/prepare_data.py          # LinkedIn -> data/processed/ (database + train/val/test)
python scripts/run_baselines.py         # models A (TF-IDF + LR), B (gradient boosting), C (transfer)
python scripts/download_jobstreet.py    # JobStreet Malaysia -> data/raw_my/
python scripts/prepare_jobstreet.py     # Malaysian job pool database
python scripts/score_pool.py            # Low / Medium / High for every pool job

# 2. Transformers (optional, Google Colab GPU): run the notebook, then copy models/competition/ back
python scripts/ensemble_experiment.py   # single models vs ensembles

# 3. Tests
python -m pytest tests -q
```

### Start the chatbot

Create a Gemini API key at https://aistudio.google.com/apikey, then:

```bash
export LESSCROWD_LLM=gemini
export GEMINI_API_KEY=your-key-here          # never commit this
export GEMINI_MODEL=gemini-3.5-flash-lite
export LESSCROWD_FAST_STATS=on
python app/app.py                            # open http://127.0.0.1:5000
```

Other options: `LESSCROWD_LLM=ollama` (free local model, `ollama pull qwen2.5:7b-instruct`) or
`LESSCROWD_LLM=stub` (offline rule-based demo, for testing only).

## Reproduce the experiments

```bash
python scripts/evaluate.py --build --llm gemini --pause 20             # Plain RAG vs LessCrowd, 50 questions
python scripts/evaluate.py --llm gemini --pause 20 --ablation          # also without fast path / SQL tool
python scripts/significance.py                                         # Wilson 95% CIs + McNemar tests
python scripts/compare_runs.py                                         # statistics questions before vs after the SQL fix
python scripts/model_analysis.py                                       # bootstrap CIs, confusion matrix, subgroups
python scripts/llm_baseline.py                                         # zero-shot LLM vs trained model (200 postings)
python scripts/transfer_check.py                                       # plausibility of the LinkedIn → JobStreet transfer
python scripts/make_results.py                                         # eval/RESULTS.md + eval/figures/*.png
```

The gold answers for the chatbot evaluation come from hand-written SQL, not from the agent.

## Limitations

* Competition labels come from LinkedIn (mostly US postings); Malaysian applicant counts are not published, so the
  Malaysian badges are transferred estimates.
* Remote jobs are the hardest to predict (macro-F1 0.63); entry-level jobs the easiest (0.78).
* 591 Malaysian data jobs from March–June 2024; the free Gemini API has daily limits.

See the project report for the full methodology, experiments and discussion.
`docs/development_notes.md` keeps our earlier development notes (label pilots, consultation comments, changes from the proposal).
