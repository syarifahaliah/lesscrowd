# LessCrowd – development notes (earlier README, kept for transparency)

An agentic RAG chatbot that recommends **less-crowded early-career data jobs in Malaysia** to Malaysian fresh graduates.
It predicts each posting's competition with deep learning, answers numeric questions with **exact, verified figures**
from the whole dataset, and measures how much it hallucinates compared with a plain RAG chatbot.

**Two datasets, two roles**

| Dataset | Role | Why |
|---|---|---|
| *LinkedIn Job Postings (2023–2024)*, Kaggle `arshkon/linkedin-job-postings` | **Training and testing** the competition model | The only public data with applicants per posting |
| *JobStreet Malaysia*, Hugging Face `azrai99/job-dataset` (about 59k postings, 2024) | **What the chatbot recommends and answers statistics about** | Real Malaysian jobs, locations and RM salaries, but no applicant counts |

The model applied to Malaysian postings is a **transfer model** that only uses features both datasets have
(title, description, work type, remote flag, whether a salary is stated). Its accuracy is measured on the LinkedIn test
set; on Malaysian postings its Low/Medium/High labels are **estimates** (see `scripts/validate_my_manual.py` for a small
manual check). Set `LESSCROWD_MARKET=US` to run everything on LinkedIn postings instead.

---

## 1. How the consultation comments are addressed

| Comment | What we did in the code |
|---|---|
| **A. Uniqueness comparison is enough** | Kept as is. |
| **B. Explore the most SOTA approach** | **Classifier:** compare DistilBERT (proposal), **DeBERTa-v3-base** and **ModernBERT-base** (1,024-token context), then a late-fusion stacker with posting attributes (`notebooks/02_…colab.ipynb`). **compute_stats:** an **agentic text-to-SQL** tool with execution-feedback self-correction (up to 3 rounds) on a read-only database, instead of hand-written pandas. **Retrieval:** hybrid lexical + dense (`BAAI/bge-small-en-v1.5`) with Reciprocal Rank Fusion and an optional cross-encoder re-ranker (`BAAI/bge-reranker-base`). |
| **C. Target macro-F1 ≥ 0.75** | Pilot tests showed the proposal's 3 equal classes are not reachable (≈0.50 macro-F1, see §2). The model is now trained on a **clear binary target** (Less crowded: 1–2 applicants vs Crowded: ≥10) with ≥0.75 as the target. Classical models already reach **0.736**; the transformers are expected to pass 0.75. The Low/Medium/High badge comes from the predicted probability, and its 3-level score is reported too. |
| **D. State Malaysian data as scope; check availability** | Checked (see §5): Malaysian data exists (JobStreet, ~59k postings) but has **no applicant counts**. So the model is trained on LinkedIn, and the chatbot now recommends **real Malaysian JobStreet jobs** using a transfer model on shared features. The limitation is stated in the scope. |

## 2. Findings from the data (put these in the report)

* **Missing `applies` ≈ zero or untracked.** Only 22,160 of 111,001 cleaned postings record applicants. Postings without
  a count have far fewer views (median 3–4 vs 20–27), so missing values are not random. We train only on postings
  with a recorded count and do **not** treat missing as zero.
* **Time-normalising does not help.** All postings were collected within about two weeks of April 2024, and applicant
  counts are not correlated with posting age (r ≈ 0.00). "Applications per day" only added noise (macro-F1 0.48), so the
  label uses the recorded count.
* **Label pilot (CPU, same features):**

  | Label design | Macro-F1 |
  |---|---|
  | 3 equal classes of applications/day (proposal) | 0.48 |
  | 3 classes 1–2 / 3–9 / ≥10 applicants | 0.50 |
  | **Binary: 1–2 vs ≥10 applicants, middle excluded** | **0.73** |

* **Baselines on the held-out test set** (`python scripts/run_baselines.py`):

  | Model | Binary macro-F1 | 3-level macro-F1 (all test postings) |
  |---|---|---|
  | A. TF-IDF + Logistic Regression | 0.725 | 0.500 |
  | B. Text-SVD + attributes + company/title history (gradient boosting) | 0.736 | 0.490 |

* **Transfer model (shared features only):** binary macro-F1 **0.724** on the LinkedIn test set, nearly the same as
  the full model, so little accuracy is lost by using only features Malaysian postings also have.
* **LinkedIn recommendation pool (US mode):** only 90 postings are *remote + entry level + data title*, which is too small. The pool is now
  **early-career data roles** (Entry level, Internship, Associate; senior titles removed): **511 postings, 121 remote**.
  Remote-only is the default filter, and users can switch it off.
* **Predictions make sense:** pool postings the CPU model labels Low / Medium / High had on average 3.6 / 8.1 / 40.9
  recorded applicants.

## 3. Project structure

```
lesscrowd/
├── data/raw/                  <- unzip the Kaggle dataset here (postings.csv, companies/, jobs/, mappings/)
├── src/lesscrowd/
│   ├── config.py              all paths and settings (labels, pool rules, LLM, retrieval)
│   ├── data_prep.py           cleaning, skills, labels, splits, SQLite database
│   ├── features.py            posting-time features, history encodings, text serialisation (no leakage)
│   ├── skills.py              fine-grained skill dictionary (SQL, Python, Power BI ...)
│   ├── baselines.py           TF-IDF+LR and gradient-boosting baselines (also the CPU fallback model)
│   ├── competition.py         predict_competition: fine-tuned transformer + fusion, or CPU model
│   ├── retrieval.py           search_jobs: hybrid TF-IDF + dense, RRF, optional re-ranker, filters
│   ├── sql_tool.py            compute_stats: text-to-SQL, read-only, self-correction
│   ├── memory.py              SQLite profile (skills, viewed jobs) + session history
│   ├── agent.py               the LessCrowd agent loop + the plain-RAG baseline
│   ├── verifier.py            verification layer (recompute SQL, check every number and job ID)
│   ├── llm.py / stub.py       Ollama, Gemini, and a rule-based stub for offline tests
│   └── evaluation.py          50-question test set and scoring
├── scripts/                   prepare_data · run_baselines · score_pool · evaluate · make_notebook
├── notebooks/02_train_competition_transformers_colab.ipynb
├── app/                       Flask app (app.py, templates/index.html, static/app.js, style.css)
└── tests/test_pipeline.py
```

## 4. Run it (Mac)

```bash
cd lesscrowd
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the Kaggle files in data/raw/  (postings.csv + companies/ jobs/ mappings/ folders)

python scripts/prepare_data.py       # ~3-4 min: LinkedIn -> data/processed/lesscrowd.db + train/val/test.csv
python scripts/run_baselines.py      # ~1 min: models A, B and C (transfer) + eval/baseline_results.json
python scripts/download_jobstreet.py # JobStreet Malaysia -> data/raw_my/jobstreet.csv
python scripts/prepare_jobstreet.py  # -> data/processed/lesscrowd_my.db (Malaysian job pool)
python scripts/score_pool.py         # predicted Low/Medium/High for every Malaysian pool job
python -m pytest tests -q            # smoke tests (no LLM needed)
```
If `download_jobstreet.py` cannot download, open https://huggingface.co/datasets/azrai99/job-dataset →
*Files and versions*, download the data file(s) into `data/raw_my/`, and run the script again (it converts them).
Check `data/processed/my_prep_report.json`: if the Malaysian pool is small, widen `DATA_ROLE_PATTERN` or the
`MY_EARLY_*` patterns in `config.py`.

### Train the transformers (Google Colab, T4 GPU)
1. Upload `data/processed/train.csv`, `val.csv`, `test.csv` to `MyDrive/LessCrowd/data/processed/`.
2. Open `notebooks/02_train_competition_transformers_colab.ipynb` in Colab, choose a GPU runtime, run all cells.
   It trains DistilBERT, DeBERTa-v3 and ModernBERT, fuses each with posting attributes, picks the best model, tunes the
   badge thresholds on validation, and prints the test results.
3. Download `MyDrive/LessCrowd/models/competition/` into the project's `models/competition/`
   (keep `target_encoders.json` and `cpu_model.joblib` there).
4. Run `python scripts/score_pool.py` again. The app now uses the transformer models
   (`meta.json` = full model for LinkedIn, `meta_transfer.json` = transfer model for Malaysian jobs).

### Choose the LLM
* **Ollama (free, local):** install from ollama.com, then `ollama pull qwen2.5:7b-instruct`
  (or `llama3.1:8b` with `export OLLAMA_MODEL=llama3.1:8b`).
* **Gemini API:** `export LESSCROWD_LLM=gemini` and `export GEMINI_API_KEY=...`
* **Offline demo without an LLM:** `export LESSCROWD_LLM=stub` (rule-based; only for testing the pipeline).

### Start the web app
```bash
python app/app.py      # open http://127.0.0.1:5000
```
Chat, job cards with Low/Medium/High badges, a profile panel (remote-only switch, clear), thumbs up/down, a
"how this answer was made" panel showing tools, SQL and the verification report, and a **Compare: plain RAG**
switch for live demos.

### Evaluate (the numbers for the report)
```bash
python scripts/evaluate.py --build --llm ollama     # 50 questions, plain RAG vs LessCrowd, same LLM
```
Results go to `eval/results_<llm>_<time>.json`: hallucination rate, stats accuracy, precision@5, tool-routing accuracy,
out-of-scope rejection and response time. The gold answers come from hand-written SQL, not from the agent.
*(A run with the stub LLM is only a pipeline check, so do not report it.)*

## 5. Malaysian data check (comment D)

* `azrai99/job-dataset` on Hugging Face: 59,306 JobStreet Malaysia postings (2024), 11 columns including RM salary
  ranges, **no applicant count**. Licence shown as CC BY 4.0 on the card (apache-2.0 in the header): cite it.
  **Used as the chatbot's Malaysian job pool.**
* DOSM *Job Market Insights*: quarterly totals of online vacancies only, no per-posting data.
* Commercial archives and paid scrapers (Techmap on AWS, Apify JobStreet actors) exist. Some scrapers claim JobStreet shows applicant
  counts after a threshold, but this would mean scraping against the site's terms, paying, and collecting data ourselves. That is outside this project.

**Scope statement for the report:** *"The competition model is trained and evaluated on LinkedIn postings (mostly US)
because no public Malaysian job dataset records applicants per posting. The chatbot recommends Malaysian JobStreet
postings, whose competition levels are estimated by a transfer model that uses only features available in both datasets;
these estimates cannot be fully validated without Malaysian applicant counts."*

## 6. Changes from the proposal (be transparent about these)

| Proposal | Now | Why |
|---|---|---|
| 3 equal classes of applications/day, F1 ≥ 0.60 | Binary clear-case target, F1 ≥ 0.75; 3-level badge reported separately | Lecturer's 0.75 target; pilot evidence in §2 |
| "Days listed" from listing to expiry | Recorded applicant count | Expiry is a default 30 days; collection window is ~2 weeks; age not correlated |
| DistilBERT + dense head with features | DistilBERT vs DeBERTa-v3 vs ModernBERT, attributes serialised into the text, then a late-fusion stacker | SOTA exploration (comment B), simpler and stronger fusion |
| compute_stats = pandas | Text-to-SQL agent with self-correction, read-only | SOTA exploration (comment B) and works for any question |
| all-MiniLM-L6-v2 + Chroma/FAISS | Hybrid TF-IDF + bge-small, RRF, optional re-ranker, in memory (pool is small) | Better retrieval, fewer dependencies |
| Remote entry-level data roles (LinkedIn) | Early-career data roles from **JobStreet Malaysia**; remote filter off by default (few Malaysian remote jobs) | Malaysian relevance (comment D); LinkedIn remote+entry pool was only 90 postings |
| One model | Full model (LinkedIn) + transfer model on shared features (Malaysia, pasted job ads) | JobStreet lacks LinkedIn-only fields |
| Added | Company and title history features (out-of-fold), senior-title filter, `update_profile` tool | Accuracy and usability |

## 7. Limitations
Malaysian competition levels are transferred estimates (different country, platform and possibly language);
applicant counts exist for only ~20% of LinkedIn postings; data are a two-week US snapshot from April 2024; "remote" does not
guarantee that employers hire from Malaysia; the skill dictionary is keyword-based; the verifier checks that figures are
**traceable** to tool results (it cannot detect a wrong SQL query that answers a different question, so the gold-answer
evaluation remains essential).


## Experiments for the report (sections 4–5 of the project guidelines)

```bash
python scripts/evaluate.py --build --llm gemini --pause 20             # Plain RAG vs LessCrowd (+ no-verifier ablation)
python scripts/evaluate.py --llm gemini --pause 20 --ablation          # also: without fast path, without SQL tool
python scripts/make_results.py                                         # eval/RESULTS.md + eval/figures/*.png
```
`make_results.py` also picks up `eval/baseline_results.json` and the Colab transformer results in
`models/competition/meta.json` (macro-F1, training minutes, layers, hidden size, attention heads, parameters).
