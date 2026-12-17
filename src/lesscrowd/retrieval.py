"""search_jobs tool: hybrid retrieval over the recommendation pool.

* Lexical: TF-IDF cosine (always available, no downloads).
* Dense: sentence-transformers embeddings (BAAI/bge-small-en-v1.5 by default) when installed.
* Fusion: Reciprocal Rank Fusion (RRF) of the two ranked lists.
* Optional cross-encoder re-ranking (BAAI/bge-reranker-base) with LESSCROWD_USE_RERANKER=on.
Filters run in SQL first: remote only, competition levels, and jobs the user has already seen.
"""
import os
import sqlite3
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config as C

RRF_K = 60
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _load_pool():
    con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
    cols = {r[1] for r in con.execute("PRAGMA table_info(postings)")}
    sal = "salary_value, salary_unit" if "salary_value" in cols else "normalized_salary AS salary_value, 'USD/year' AS salary_unit"
    pool = pd.read_sql("SELECT job_id, title, company_name, location, remote, experience_level, work_type, "
                       f"{sal}, competition_level, p_crowded, applies, job_posting_url, description "
                       "FROM pool", con)
    skills = pd.read_sql("SELECT job_id, GROUP_CONCAT(skill, ', ') AS skills FROM job_skills "
                         "WHERE job_id IN (SELECT job_id FROM pool) GROUP BY job_id", con)
    con.close()
    pool = pool.merge(skills, on="job_id", how="left")
    pool["skills"] = pool.skills.fillna("")
    pool["doc"] = (pool.title + ". " + pool.company_name.fillna("") + ". Skills: " + pool.skills + ". "
                   + pool.description.fillna("").str[:1500])
    return pool.reset_index(drop=True)


class HybridRetriever:
    def __init__(self):
        self.pool = _load_pool()
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        self.X = self.tfidf.fit_transform(self.pool.doc)
        self.dense = self.reranker = None
        if C.USE_DENSE != "off":
            try:
                from sentence_transformers import SentenceTransformer
                self.dense = SentenceTransformer(C.EMBEDDING_MODEL, device="cpu")
                cache = C.INDEX_DIR / f"pool_embeddings_{C.MARKET}.npy"
                C.INDEX_DIR.mkdir(parents=True, exist_ok=True)
                if cache.exists() and np.load(cache).shape[0] == len(self.pool):
                    self.E = np.load(cache)
                else:
                    self.E = self.dense.encode(self.pool.doc.tolist(), normalize_embeddings=True, batch_size=32)
                    np.save(cache, self.E)
            except Exception as e:
                if C.USE_DENSE == "on":
                    raise
                print(f"[retrieval] dense retrieval off ({type(e).__name__}); using TF-IDF only")
                self.dense = None
        if C.USE_RERANKER == "on":
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(C.RERANKER_MODEL, device="cpu")

    @property
    def mode(self):
        return "hybrid (TF-IDF + dense, RRF)" if self.dense is not None else "lexical (TF-IDF)"

    def search(self, query, top_k=C.TOP_K, remote_only=False, levels=None, exclude_ids=()):
        mask = np.ones(len(self.pool), bool)
        if remote_only:
            mask &= self.pool.remote.values == 1
        if levels:
            mask &= self.pool.competition_level.isin(levels).values
        if exclude_ids:
            mask &= ~self.pool.job_id.isin(list(exclude_ids)).values
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        lex = (self.X[idx] @ self.tfidf.transform([query]).T).toarray().ravel()
        ranks = [idx[np.argsort(-lex)]]
        if self.dense is not None:
            q = self.dense.encode([query], normalize_embeddings=True)[0]
            ranks.append(idx[np.argsort(-(self.E[idx] @ q))])
        score = {}
        for r in ranks:
            for pos, i in enumerate(r[:100]):
                score[i] = score.get(i, 0) + 1 / (RRF_K + pos + 1)
        cand, seen = [], set()
        for i in sorted(score, key=score.get, reverse=True):      # skip re-posts of the same job
            key = (self.pool.title.iloc[i].lower(), str(self.pool.company_name.iloc[i]).lower())
            if key not in seen:
                seen.add(key)
                cand.append(i)
            if len(cand) >= max(top_k * 4, 20):
                break
        if self.reranker is not None:
            s = self.reranker.predict([(query, self.pool.doc.iloc[i]) for i in cand])
            cand = [cand[j] for j in np.argsort(-s)]
        return [self._card(i) for i in cand[:top_k]]

    def _card(self, i):
        r = self.pool.iloc[i]
        sal = r.salary_value
        return {
            "job_id": int(r.job_id), "title": r.title, "company": r.company_name, "location": r.location,
            "remote": bool(r.remote), "experience_level": r.experience_level, "work_type": r.work_type,
            "salary": None if pd.isna(sal) else round(float(sal)), "salary_unit": r.salary_unit,
            "competition_level": r.competition_level, "p_crowded": None if pd.isna(r.p_crowded) else float(r.p_crowded),
            "skills": r.skills, "url": r.job_posting_url,
        }


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()
