"""Thin, observable wrapper around the Gemini API (google-genai SDK), built for the free tier.

* JSON-schema constrained output for every agent, so downstream code never parses free text.
* Client-side rate limiting (params.agents.requests_per_minute) and retries with back-off.
* Model fallback chain: if a model is missing (404) or its daily free quota is used up (429), the next
  model in params.agents.models is tried (e.g. Flash -> Flash-Lite -> Gemma 3).
* Disk cache keyed on (model, prompt, image, schema): re-running an evaluation costs no extra quota.
* Offline mode (no GEMINI_API_KEY, or CLAIMSENSE_OFFLINE=1): every agent uses its rule-based fallback,
  so CI, tests and the demo still work with no key and no network. Such outputs are marked degraded.
* Telemetry: one JSON line per call (agent, model, latency, tokens, status) in reports/agent_traces.jsonl.

Billing note: a key created in Google AI Studio for a project without a billing account can only use
the free tier; when the quota is exhausted the API returns 429 and we fall back, it never charges.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

from claimsense.config import REPORTS, ROOT, params

TRACE_FILE = REPORTS / "agent_traces.jsonl"
CACHE_DIR = ROOT / ".llm_cache"


@dataclass
class CallRecord:
    run_id: str
    agent: str
    model: str
    status: str            # ok | cached | fallback | error
    latency_s: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: str = ""


@dataclass
class Telemetry:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    calls: list = field(default_factory=list)

    def add(self, rec: CallRecord):
        self.calls.append(rec)
        TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(TRACE_FILE, "a") as f:
            f.write(json.dumps({"ts": time.time(), **asdict(rec)}) + "\n")

    def summary(self) -> dict:
        live = [c for c in self.calls if c.status in ("ok", "cached")]
        return {"llm_calls": len(self.calls), "live_calls": len(live),
                "fallback_calls": sum(c.status in ("fallback", "error") for c in self.calls),
                "tokens": sum(c.prompt_tokens + c.output_tokens for c in self.calls),
                "llm_latency_s": round(sum(c.latency_s for c in self.calls), 2),
                "models": sorted({c.model for c in live})}


def _strip_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


class LLM:
    def __init__(self, api_key: str | None = None, offline: bool | None = None):
        ap = params()["agents"]
        self.models = list(os.environ.get("GEMINI_MODELS", ",".join(ap["models"])).split(","))
        self.temperature = ap["temperature"]
        self.min_interval = 60.0 / ap["requests_per_minute"]
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        env_off = os.environ.get("CLAIMSENSE_OFFLINE", "0") == "1"
        self.offline = bool(offline if offline is not None else (env_off or not self.api_key))
        self.exhausted: set[str] = set()
        self._last = 0.0
        self._lock = threading.Lock()
        self.client = None
        self._started_live = not self.offline
        if not self.offline:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)
        CACHE_DIR.mkdir(exist_ok=True)

    @property
    def mode(self) -> str:
        return "offline" if (self.offline and not getattr(self, "_started_live", False)) else (
            "live" if not self.offline else "live-degraded")

    def _discover(self):
        """Once per run: ask the API which models this key may use and append Flash-family ones.

        Google retires model names and some are not offered to new keys, so a fixed list goes stale."""
        if getattr(self, "_discovered", False) or self.client is None:
            return
        self._discovered = True
        try:
            names = [m.name.removeprefix("models/") for m in self.client.models.list()
                     if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])]
        except Exception as e:  # noqa: BLE001
            print("model discovery failed:", str(e)[:120])
            return
        flash = [n for n in names if "flash" in n and not any(t in n for t in ("tts", "image", "audio", "live",
                                                                               "embedding", "preview"))]
        flash.sort(key=lambda n: ("lite" not in n, n), reverse=False)  # lite models have the largest free quota
        new = [n for n in flash if n not in self.models]
        self.models.extend(new)
        if new:
            print("Gemini models available to this key, added to the fallback chain:", new[:5])

    def _wait(self):
        with self._lock:
            gap = time.time() - self._last
            if gap < self.min_interval:
                time.sleep(self.min_interval - gap)
            self._last = time.time()

    def _cache_key(self, model, prompt, image_bytes, schema) -> str:
        h = hashlib.sha256()
        for part in (model, prompt, json.dumps(schema, sort_keys=True) if schema else ""):
            h.update(part.encode())
        if image_bytes:
            h.update(image_bytes)
        return h.hexdigest()[:32]

    def _call(self, model: str, prompt: str, image_bytes: bytes | None, schema: dict | None):
        from google.genai import types

        is_gemma = model.startswith("gemma")
        contents = []
        if image_bytes:
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))
        cfg = {"temperature": self.temperature}
        if schema and not is_gemma:
            cfg.update(response_mime_type="application/json", response_schema=schema)
        elif schema:  # Gemma on the Gemini API has no constrained decoding: ask for JSON explicitly
            prompt += "\n\nReturn ONLY one JSON object matching this schema, no prose:\n" + json.dumps(schema)
        if model.startswith("gemini-2.5-flash"):  # 2.5 accepts a zero thinking budget
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)  # lower latency and token use
        contents.append(prompt)
        resp = self.client.models.generate_content(model=model, contents=contents,
                                                   config=types.GenerateContentConfig(**cfg))
        um = resp.usage_metadata
        tokens = (getattr(um, "prompt_token_count", 0) or 0, getattr(um, "candidates_token_count", 0) or 0)
        return (_strip_json(resp.text) if schema else {"text": resp.text}), tokens

    def generate(self, agent: str, prompt: str, schema: dict | None, fallback, telemetry: Telemetry,
                 image=None) -> dict:
        """Return the model's JSON (or fallback() if offline / every model fails), logging the call."""
        image_bytes = None
        if image is not None:
            buf = io.BytesIO()
            image.convert("RGB").save(buf, "JPEG", quality=88)
            image_bytes = buf.getvalue()
        if self.offline:
            telemetry.add(CallRecord(telemetry.run_id, agent, "rule-based", "fallback", 0.0))
            return {**fallback(), "_degraded": True}
        last_err = ""
        for model in self.models:
            if model in self.exhausted:
                continue
            key = self._cache_key(model, prompt, image_bytes, schema)
            cpath = CACHE_DIR / f"{key}.json"
            if cpath.exists():
                telemetry.add(CallRecord(telemetry.run_id, agent, model, "cached", 0.0))
                return json.loads(cpath.read_text())
            for attempt in range(3):
                self._wait()
                t0 = time.time()
                try:
                    out, (pt, ot) = self._call(model, prompt, image_bytes, schema)
                    telemetry.add(CallRecord(telemetry.run_id, agent, model, "ok", round(time.time() - t0, 3), pt, ot))
                    cpath.write_text(json.dumps(out))
                    return out
                except Exception as e:  # noqa: BLE001
                    code = getattr(e, "code", None)
                    msg = str(e)
                    last_err = f"{model}: {code} {msg[:160]}"
                    if code in (400, 401, 403) and ("key" in msg.lower() or "permission" in msg.lower()
                                                    or "unauthenticated" in msg.lower()):
                        # invalid/blocked key: retrying or switching model cannot help -> go offline at once
                        print(f"Gemini rejected the API key ({code}); continuing with rule-based agents. {msg[:120]}")
                        self.offline = True
                        telemetry.add(CallRecord(telemetry.run_id, agent, "rule-based", "fallback", 0.0, error=last_err))
                        return {**fallback(), "_degraded": True}
                    if code == 404 or "not found" in msg.lower():
                        self.exhausted.add(model)  # retired or not offered to this key
                        self._discover()  # appends currently offered models; the loop picks them up
                        break
                    if code == 429:
                        if "PerDay" in msg or "per day" in msg.lower() or attempt == 2:
                            self.exhausted.add(model)
                            break
                        time.sleep(min(60, 15 * (attempt + 1)))
                        continue
                    if isinstance(e, (json.JSONDecodeError, ValueError)) and attempt < 2:
                        continue
                    time.sleep(2 ** attempt)
        telemetry.add(CallRecord(telemetry.run_id, agent, "rule-based", "fallback", 0.0, error=last_err))
        return {**fallback(), "_degraded": True}


# Gemini response schemas (OpenAPI subset: upper-case types)
def obj(props: dict, required: list | None = None) -> dict:
    return {"type": "OBJECT", "properties": props, "required": required or list(props)}


S, N, B = {"type": "STRING"}, {"type": "NUMBER"}, {"type": "BOOLEAN"}


def arr(item):
    return {"type": "ARRAY", "items": item}


def enum(*vals):
    return {"type": "STRING", "enum": list(vals)}
