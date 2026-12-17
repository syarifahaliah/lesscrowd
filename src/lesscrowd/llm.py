"""LLM clients. Only the Python standard library is needed (urllib).

* OllamaLLM - free, runs locally (default model qwen2.5:7b-instruct; llama3.1:8b also works)
* GeminiLLM - Google Gemini API (set GEMINI_API_KEY)
* stub      - see stub.py: a rule-based stand-in for offline demos and automated tests

Every client exposes chat(messages, json_mode=False) -> str.
"""
import json
import re
import os
import ssl
import time
import urllib.error
import urllib.request

from . import config as C


class LLMError(RuntimeError):
    pass


def _ssl_context():
    """Use certifi's certificates when available (fixes CERTIFICATE_VERIFY_FAILED on python.org Mac installs)."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _post(url, payload, headers=None, timeout=180, retries=4):
    """POST JSON. On 429 (rate limit) or 5xx, wait and retry with growing delays."""
    data = json.dumps(payload).encode()
    ctx = _ssl_context() if url.startswith("https") else None
    for attempt in range(max(retries, 6) + 1):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = e.headers.get("Retry-After")
                wait = float(wait) if wait and wait.replace(".", "").isdigit() else 5 * 2 ** attempt
                print(f"[llm] HTTP {e.code}, retrying in {wait:.0f}s ({attempt + 1}/{retries})", flush=True)
                time.sleep(min(wait, 60))
                continue
            hint = " (rate limit: wait a minute, or set GEMINI_MODEL to a model with a higher free quota)" if e.code == 429 else ""
            detail = ""
            try:
                body = json.loads(e.read().decode())
                detail = " - " + str(body.get("error", {}).get("message", ""))[:300]
            except Exception:
                pass
            raise LLMError(f"LLM request failed at {url.split('?')[0]}: HTTP {e.code} {e.reason}{detail}{hint}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            # internet dropped or Wi-Fi switching: wait and try again (up to ~2.5 minutes in total)
            if attempt < max(retries, 6):
                wait = min(10 * (attempt + 1), 40)
                print(f"[llm] network problem ({type(e).__name__}), retrying in {wait}s", flush=True)
                time.sleep(wait)
                continue
            raise LLMError(f"Cannot reach LLM at {url.split('?')[0]}: {e}") from e


class OllamaLLM:
    name = "ollama"

    def __init__(self, model=C.OLLAMA_MODEL, url=C.OLLAMA_URL):
        self.model, self.url = model, url.rstrip("/")

    def chat(self, messages, json_mode=False):
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": C.LLM_TEMPERATURE, "num_ctx": 8192}}
        if json_mode:
            payload["format"] = "json"
        return _post(f"{self.url}/api/chat", payload)["message"]["content"]


class GeminiLLM:
    name = "gemini"

    def __init__(self, model=C.GEMINI_MODEL, api_key=C.GEMINI_API_KEY):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.model, self.key = model, api_key
        # Gemini "thinking" adds many seconds per call. Our steps are short and tool-grounded, so keep it low.
        # LESSCROWD_THINKING=default leaves the model's own setting.
        mode = os.environ.get("LESSCROWD_THINKING", "low").lower()
        if mode == "default":
            self.thinking = None
        elif re.search(r"gemini-(?:[3-9]|flash-latest|flash-lite-latest|pro-latest)", model):
            self.thinking = {"thinkingLevel": "low"}
        else:
            self.thinking = {"thinkingBudget": 0}

    def chat(self, messages, json_mode=False):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        payload = {"contents": contents, "generationConfig": {"temperature": C.LLM_TEMPERATURE}}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        t0 = time.time()
        while True:
            if self.thinking:
                payload["generationConfig"]["thinkingConfig"] = self.thinking
            try:
                out = _post(url, payload, headers={"x-goog-api-key": self.key})
                break
            except LLMError as e:
                if self.thinking and "HTTP 400" in str(e):
                    # this model does not accept the setting: try the other form once, then none
                    nxt = {"thinkingBudget": 0} if "thinkingLevel" in self.thinking else None
                    print(f"[llm] {self.model} rejected thinkingConfig {self.thinking}; trying {nxt}", flush=True)
                    self.thinking = nxt
                    payload["generationConfig"].pop("thinkingConfig", None)
                    continue
                raise
        print(f"[llm] {self.model} answered in {time.time() - t0:.1f}s", flush=True)
        try:
            parts = out["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected Gemini response: {str(out)[:300]}") from e


def parse_json(text: str) -> dict:
    """Parse a JSON object from an LLM reply, tolerating code fences or extra prose."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):] if "{" in t else t
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise


def get_llm(provider: str | None = None):
    provider = (provider or C.LLM_PROVIDER).lower()
    if provider == "ollama":
        return OllamaLLM()
    if provider == "gemini":
        return GeminiLLM()
    if provider == "stub":
        from .stub import StubLLM
        return StubLLM()
    raise ValueError(f"Unknown LLM provider {provider}")
