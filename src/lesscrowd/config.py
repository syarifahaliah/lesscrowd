"""Central configuration for LessCrowd.

Every path and tunable setting lives here so the scripts, the Flask app and the
Colab notebook all agree. Values can be overridden with environment variables.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("LESSCROWD_ROOT", Path(__file__).resolve().parents[2]))

RAW_DIR = ROOT / "data" / "raw"            # unzip the Kaggle LinkedIn dataset here (training data)
RAW_MY_DIR = ROOT / "data" / "raw_my"      # JobStreet Malaysia dataset (scripts/download_jobstreet.py)
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
EVAL_DIR = ROOT / "eval"

# MARKET decides which jobs the chatbot recommends and answers statistics about:
#   MY = JobStreet Malaysia postings (default)   US = LinkedIn postings
# The competition model is always TRAINED on LinkedIn, the only data with applicant counts.
MARKET = os.environ.get("LESSCROWD_MARKET", "MY").upper()
US_DB_PATH = PROCESSED_DIR / "lesscrowd.db"
MY_DB_PATH = PROCESSED_DIR / "lesscrowd_my.db"
DB_PATH = MY_DB_PATH if MARKET == "MY" else US_DB_PATH   # job data the chatbot reads (read-only)
MEMORY_DB_PATH = PROCESSED_DIR / "memory.db"      # user profiles, viewed jobs, chat history
COMPETITION_MODEL_DIR = MODELS_DIR / "competition"
INDEX_DIR = MODELS_DIR / "index"

RANDOM_STATE = 42

# ---------------------------------------------------------------- labels
# Pilot experiments (see README, "Label design") showed that predicting three
# equal-sized competition classes from posting text reaches only ~0.50 macro F1
# with classical models, while a clean two-class target reaches ~0.73 before
# transformers. The default target is therefore binary on clear cases, and the
# three display levels are derived from the predicted probability.
LABEL_LOW_MAX_APPLIES = 2      # 1-2 applicants recorded  -> Less crowded (0)
LABEL_HIGH_MIN_APPLIES = 10    # >=10 applicants recorded -> Crowded (1)
LEVEL3_CUTS = (3, 10)          # reporting only: 1-2 | 3-9 | >=10

# Probability thresholds that turn P(crowded) into the Low / Medium / High badge.
BADGE_LOW_BELOW = 0.35
BADGE_HIGH_ABOVE = 0.65

# ---------------------------------------------------------------- pool
DATA_ROLE_PATTERN = (
    r"\b(?:data analyst|data analytics|business intelligence|bi analyst|bi developer|"
    r"reporting analyst|data scientist|analytics|business analyst|data engineer|"
    r"insights analyst|marketing analyst|financial analyst|sql analyst|sql developer|power bi|tableau|"
    r"data specialist|data coordinator|data associate)\b"
)
# titles that signal a senior role even when LinkedIn's experience level says otherwise
SENIOR_TITLE_PATTERN = r"\b(?:senior|sr\.?|lead|principal|manager|director|head|staff|chief|vp|ii|iii|iv)\b"
EARLY_CAREER_LEVELS = ("Entry level", "Internship", "Associate")
REMOTE_TEXT_PATTERN = (
    r"\b(?:fully remote|100% remote|remote position|work from home|remote-first|this is a remote)\b"
)

# Malaysian postings have no LinkedIn experience level, so early-career is read from the text
MY_EARLY_TITLE_PATTERN = (r"\b(?:junior|jr\.?|graduate|fresh grad(?:uate)?s?|entry[- ]level|intern(?:ship)?|trainee|"
                          r"executive|associate|assistant)\b")
MY_EARLY_DESC_PATTERN = (r"fresh graduates?|entry[- ]level|\b0\s*[-–to]+\s*[12]\s*years?|\b1\s*[-–to]+\s*2\s*years?|"
                         r"no (?:working )?experience (?:is )?(?:required|needed)|graduates? (?:are )?(?:welcome|encouraged)")
MY_REMOTE_PATTERN = r"\b(?:remote|work from home|wfh|hybrid)\b"

# ---------------------------------------------------------------- retrieval
EMBEDDING_MODEL = os.environ.get("LESSCROWD_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.environ.get("LESSCROWD_RERANK_MODEL", "BAAI/bge-reranker-base")
USE_DENSE = os.environ.get("LESSCROWD_USE_DENSE", "auto")      # auto | on | off
USE_RERANKER = os.environ.get("LESSCROWD_USE_RERANKER", "off")  # on | off
TOP_K = 5

# ---------------------------------------------------------------- LLM
# LLM_PROVIDER: ollama | gemini | stub   (stub = offline rule-based demo, no LLM)
LLM_PROVIDER = os.environ.get("LESSCROWD_LLM", "ollama")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LLM_TEMPERATURE = 0.0

AGENT_MAX_STEPS = 6
# Fast path: for common requests (save skills, recommend, ask about a job, statistics) run the obvious tools
# directly and use ONE LLM call to write the answer, instead of letting the LLM pick each tool (fewer calls).
FAST_PATH = os.environ.get("LESSCROWD_FAST_PATH", "on").lower() not in ("0", "off", "false", "no")
# Hybrid router (v3): statistics questions go to the full agent loop, which was more accurate in evaluation v2
# (16.3% vs 25.0% hallucination); recommendations, skills and job questions keep the fast path.
# Set LESSCROWD_FAST_STATS=on to send statistics through the fast path too (the v2 behaviour).
FAST_STATS = os.environ.get("LESSCROWD_FAST_STATS", "off").lower() in ("1", "on", "true", "yes")
SQL_MAX_ATTEMPTS = 3       # text-to-SQL self-correction rounds
# Semantic check added after error analysis of evaluation v2: reject COUNT(*) over a join with job_skills
# (it counts job-skill pairs, e.g. 1859, instead of jobs, 591) and ask the LLM to repair it.
SQL_SEMANTIC_CHECK = os.environ.get("LESSCROWD_SQL_CHECK", "on").lower() not in ("0", "off", "false", "no")
SQL_ROW_LIMIT = 50
SQL_TIMEOUT_SECONDS = 5

for d in (PROCESSED_DIR, MODELS_DIR, LOGS_DIR, EVAL_DIR):
    d.mkdir(parents=True, exist_ok=True)
