"""Memory: SQLite profile store (across sessions) + short session history (follow-up questions)."""
import json
import sqlite3
import time

from . import config as C
from .skills import normalise_skill

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (user_id TEXT PRIMARY KEY, name TEXT, skills TEXT, qualification TEXT,
    preferred_role TEXT, remote_only INTEGER DEFAULT 1, updated_at REAL);
CREATE TABLE IF NOT EXISTS viewed (user_id TEXT, job_id INTEGER, ts REAL, PRIMARY KEY(user_id, job_id));
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, user_id TEXT,
    role TEXT, content TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS feedback (message_id INTEGER, session_id TEXT, rating INTEGER, comment TEXT, ts REAL);
"""


class Memory:
    def __init__(self, path=C.MEMORY_DB_PATH):
        self.path = path
        with self._con() as con:
            con.executescript(SCHEMA)

    def _con(self):
        return sqlite3.connect(self.path)

    # ---------------- profile (long-term)
    def get_profile(self, user_id):
        with self._con() as con:
            r = con.execute("SELECT name, skills, qualification, preferred_role, remote_only FROM profiles "
                            "WHERE user_id=?", (user_id,)).fetchone()
            viewed = [x[0] for x in con.execute("SELECT job_id FROM viewed WHERE user_id=? ORDER BY ts", (user_id,))]
        if not r:
            return {"user_id": user_id, "name": None, "skills": [], "qualification": None, "preferred_role": None,
                    "remote_only": C.MARKET == "US", "viewed_job_ids": viewed}
        return {"user_id": user_id, "name": r[0], "skills": json.loads(r[1] or "[]"), "qualification": r[2],
                "preferred_role": r[3], "remote_only": bool(r[4]), "viewed_job_ids": viewed}

    def update_profile(self, user_id, skills=None, add_skills=None, remove_skills=None, name=None,
                       qualification=None, preferred_role=None, remote_only=None):
        p = self.get_profile(user_id)
        cur = list(p["skills"]) if skills is None else []
        for s in (skills or []) + (add_skills or []):
            n = normalise_skill(s) or s.strip().title()
            if n and n not in cur:
                cur.append(n)
        for s in remove_skills or []:
            n = normalise_skill(s) or s.strip().title()
            cur = [x for x in cur if x != n]
        vals = (user_id, name or p["name"], json.dumps(cur), qualification or p["qualification"],
                preferred_role or p["preferred_role"],
                int(p["remote_only"] if remote_only is None else remote_only), time.time())
        with self._con() as con:
            con.execute("INSERT OR REPLACE INTO profiles VALUES (?,?,?,?,?,?,?)", vals)
        return self.get_profile(user_id)

    def clear_profile(self, user_id):
        with self._con() as con:
            con.execute("DELETE FROM profiles WHERE user_id=?", (user_id,))
            con.execute("DELETE FROM viewed WHERE user_id=?", (user_id,))

    def mark_viewed(self, user_id, job_ids):
        with self._con() as con:
            con.executemany("INSERT OR IGNORE INTO viewed VALUES (?,?,?)", [(user_id, int(j), time.time()) for j in job_ids])

    # ---------------- session history (short-term)
    def add_message(self, session_id, user_id, role, content):
        with self._con() as con:
            cur = con.execute("INSERT INTO messages (session_id, user_id, role, content, ts) VALUES (?,?,?,?,?)",
                              (session_id, user_id, role, content, time.time()))
            return cur.lastrowid

    def history(self, session_id, n=6):
        with self._con() as con:
            rows = con.execute("SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                               (session_id, n)).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def add_feedback(self, message_id, session_id, rating, comment=None):
        with self._con() as con:
            con.execute("INSERT INTO feedback VALUES (?,?,?,?,?)", (message_id, session_id, rating, comment, time.time()))
