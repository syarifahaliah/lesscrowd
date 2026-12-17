"""Download the JobStreet Malaysia dataset (Hugging Face: azrai99/job-dataset) to data/raw_my/jobstreet.csv.

  pip install datasets
  python scripts/download_jobstreet.py

Alternative: download the files manually from https://huggingface.co/datasets/azrai99/job-dataset
(Files and versions tab), and save them as data/raw_my/jobstreet.csv (or .parquet: this script converts it).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from lesscrowd import config as C

C.RAW_MY_DIR.mkdir(parents=True, exist_ok=True)
out = C.RAW_MY_DIR / "jobstreet.csv"

local = [p for p in C.RAW_MY_DIR.glob("*") if p.suffix in (".parquet", ".json", ".jsonl") or
         (p.suffix == ".csv" and p.name != "jobstreet.csv")]
if local:
    print("Converting local files:", [p.name for p in local])
    frames = [pd.read_parquet(p) if p.suffix == ".parquet" else
              pd.read_json(p, lines=p.suffix == ".jsonl") if p.suffix != ".csv" else pd.read_csv(p) for p in local]
    df = pd.concat(frames, ignore_index=True)
else:
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("Run `pip install datasets` first, or download the files manually into data/raw_my/.")
    print("Downloading azrai99/job-dataset from Hugging Face ...")
    df = load_dataset("azrai99/job-dataset", split="train").to_pandas()

df.to_csv(out, index=False)
print(f"Saved {len(df):,} rows, columns {list(df.columns)} -> {out}")
