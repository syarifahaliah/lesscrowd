"""LessCrowd Flask web app.

  export LESSCROWD_LLM=ollama        # or gemini (set GEMINI_API_KEY) or stub (offline demo)
  python app/app.py                  # then open http://127.0.0.1:5000

REST endpoints
  POST /api/chat      {message, session_id, user_id, mode: "lesscrowd" | "plain_rag"}
  GET  /api/profile?user_id=...      POST /api/profile {user_id, skills, qualification, preferred_role, remote_only}
  POST /api/profile/clear {user_id}
  POST /api/predict   {title, description}
  POST /api/feedback  {message_id, session_id, rating: 1 | -1}
  GET  /api/health
"""
import json
import math
import sys
import traceback
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flask import Flask, jsonify, render_template, request

from lesscrowd import config as C
from lesscrowd.agent import LessCrowdAgent, plain_rag_answer
from lesscrowd.competition import get_predictor
from lesscrowd.memory import Memory
from lesscrowd.retrieval import get_retriever

app = Flask(__name__)


def clean(o):
    """Make any result JSON-safe: NaN/inf -> null, numpy numbers -> Python numbers."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            o = o.item()
        except Exception:
            return str(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


def safe_json(obj, status=200):
    return app.response_class(json.dumps(clean(obj), allow_nan=False), status=status, mimetype="application/json")
memory = Memory()
_agent = None


def agent():
    global _agent
    if _agent is None:
        _agent = LessCrowdAgent(memory=memory)
    return _agent


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    model = get_predictor().transfer_kind if C.MARKET == "MY" else get_predictor().kind
    return jsonify(ok=True, llm=C.LLM_PROVIDER, market=C.MARKET, competition_model=model,
                   retrieval=get_retriever().mode, pool_size=len(get_retriever().pool))


@app.post("/api/chat")
def chat():
    d = request.get_json(force=True)
    msg = (d.get("message") or "").strip()
    if not msg:
        return jsonify(error="Empty message"), 400
    sid, uid = d.get("session_id") or str(uuid.uuid4()), d.get("user_id") or "guest"
    try:
        if d.get("mode") == "plain_rag":
            res = plain_rag_answer(msg, llm=agent().llm)
        else:
            res = agent().answer(msg, session_id=sid, user_id=uid)
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500
    res["session_id"] = sid
    res["profile"] = memory.get_profile(uid)
    try:
        return safe_json(res)
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"Could not send the answer: {type(e).__name__}: {e}"), 500


@app.route("/api/profile", methods=["GET", "POST"])
def profile():
    if request.method == "GET":
        return jsonify(memory.get_profile(request.args.get("user_id", "guest")))
    d = request.get_json(force=True)
    p = memory.update_profile(d.get("user_id", "guest"), skills=d.get("skills"), qualification=d.get("qualification"),
                              preferred_role=d.get("preferred_role"), remote_only=d.get("remote_only"), name=d.get("name"))
    return jsonify(p)


@app.post("/api/profile/clear")
def clear_profile():
    memory.clear_profile(request.get_json(force=True).get("user_id", "guest"))
    return jsonify(ok=True)


@app.post("/api/predict")
def predict():
    d = request.get_json(force=True)
    out = get_predictor().predict_shared([{"title": d.get("title", ""), "description": d.get("description", "")}])[0]
    return jsonify(out | {"model": get_predictor().transfer_kind})


@app.post("/api/feedback")
def feedback():
    d = request.get_json(force=True)
    memory.add_feedback(d.get("message_id"), d.get("session_id"), int(d.get("rating", 0)), d.get("comment"))
    return jsonify(ok=True)


if __name__ == "__main__":
    print(f"LessCrowd starting | market={C.MARKET} | LLM={C.LLM_PROVIDER} | competition model="
          f"{get_predictor().transfer_kind if C.MARKET == 'MY' else get_predictor().kind} | "
          f"retrieval={get_retriever().mode}")
    app.run(host="127.0.0.1", port=5000, debug=False)
