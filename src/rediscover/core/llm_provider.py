"""Unified Layer-2 LLM Provider for Rediscover (Local Lemonade + OpenRouter).

Supports seamless switching between:
  - ``lemonade``   : Local Lemonade Server (``http://192.168.86.208:8000/api/v1/chat/completions``)
  - ``openrouter`` : OpenRouter OpenAI-compatible API (``https://openrouter.ai/api/v1/chat/completions``),
                     defaulting to dense ``google/gemma-4-31b-it`` ($0.055/M in, $0.093/M out, 262k ctx).

Scientific rigor & security invariants:
  - Layer 2 ONLY (translations, digests, structured entity/graph extraction). NEVER use cloud API
    outputs to distill training weights for publicly sharable HTR models.
  - API keys are read ONLY from ``OPENROUTER_API_KEY`` env var, gitignored ``.env``, or gitignored
    ``data/private/openrouter.local.json`` — never hardcoded or logged.
  - Thinking/reasoning is disabled by default for structured JSON / translation calls to avoid
    truncation loops and wasted reasoning tokens.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PRIVATE_KEY_FILE = ROOT / "data/private/openrouter.local.json"
DOTENV_FILE = ROOT / ".env"

LEMONADE_CHAT_URL = "http://192.168.86.208:8000/api/v1/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"

DEFAULT_LEMONADE_MODEL = "Gemma-4-26B-A4B-it-MTP-GGUF"
DEFAULT_OPENROUTER_MODEL = "google/gemma-4-31b-it"

# Reference pricing ($ per 1M tokens) used as fallback if response omits usage.cost
MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "google/gemma-4-31b-it": (0.055, 0.093),
    "google/gemma-4-26b-a4b-it": (0.075, 0.225),
    "google/gemma-4-31b-it:free": (0.0, 0.0),
    "google/gemma-4-26b-a4b-it:free": (0.0, 0.0),
}


@dataclass
class UsageTracker:
    """Thread-safe cumulative token & cost accounting across parallel workers."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    calls_ok: int = 0
    calls_retried: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(self, usage: dict[str, Any] | None, model: str, provider: str) -> None:
        if not usage:
            with self._lock:
                self.calls_ok += 1
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cost = usage.get("cost")
        if cost is None and provider == "openrouter":
            in_rate, out_rate = MODEL_PRICING_PER_M.get(model, (0.0, 0.0))
            cost = (pt * in_rate + ct * out_rate) / 1_000_000.0
        with self._lock:
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.total_cost_usd += float(cost or 0.0)
            self.calls_ok += 1

    def record_retry(self) -> None:
        with self._lock:
            self.calls_retried += 1

    def summary(self) -> str:
        with self._lock:
            return (
                f"calls={self.calls_ok} (retries={self.calls_retried}) | "
                f"tokens={self.prompt_tokens:,} in / {self.completion_tokens:,} out | "
                f"est_cost=${self.total_cost_usd:.4f}"
            )


def _read_key_from_dotenv(path: Path = DOTENV_FILE) -> str:
    if not path.exists():
        return ""
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "OPENROUTER_API_KEY":
            return v.strip().strip('"').strip("'")
    return ""


def get_openrouter_api_key(
    *,
    key_file: Path = PRIVATE_KEY_FILE,
    dotenv_file: Path = DOTENV_FILE,
) -> str:
    """Resolve OpenRouter API key strictly from env -> .env -> gitignored data/private/openrouter.local.json."""
    env_val = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if env_val:
        return env_val
    dotenv_val = _read_key_from_dotenv(dotenv_file)
    if dotenv_val:
        return dotenv_val
    if key_file.exists():
        try:
            data = json.loads(key_file.read_text(encoding="utf-8"))
            val = str(data.get("api_key") or data.get("openrouter_api_key") or "").strip()
            if val:
                return val
        except Exception:
            pass
    return ""


def save_openrouter_api_key(api_key: str, *, key_file: Path = PRIVATE_KEY_FILE) -> Path:
    """Persist OpenRouter API key to gitignored ``data/private/openrouter.local.json``."""
    clean = api_key.strip()
    if not clean:
        raise ValueError("OpenRouter API key cannot be empty.")
    key_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "api_key": clean,
        "default_model": DEFAULT_OPENROUTER_MODEL,
        "note": "Local gitignored OpenRouter credentials for Rediscover Layer 2 translations. NEVER commit.",
    }
    key_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return key_file


def default_model_for_provider(provider: str) -> str:
    return DEFAULT_OPENROUTER_MODEL if provider == "openrouter" else DEFAULT_LEMONADE_MODEL


def build_chat_request(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 4096,
    temperature: float = 0.15,
    disable_thinking: bool = True,
    api_key: str | None = None,
    lemonade_url: str = LEMONADE_CHAT_URL,
    provider_sort: str | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Build (url, headers, JSON payload) for either local Lemonade or OpenRouter."""
    prov = provider.lower().strip()
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "RediscoverResearch/1.0",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if prov == "openrouter":
        key = (api_key if api_key is not None else get_openrouter_api_key()).strip()
        if not key:
            raise RuntimeError(
                "OpenRouter API key not configured! Set OPENROUTER_API_KEY env var or run: "
                ".venv\\Scripts\\python.exe scripts/setup_openrouter.py --key <YOUR_KEY>"
            )
        headers["Authorization"] = f"Bearer {key}"
        headers["HTTP-Referer"] = "https://github.com/Flokey82/rediscover"
        headers["X-Title"] = "Rediscover Archival Translation"
        if disable_thinking:
            # OpenRouter standard reasoning control (prevents Gemma-4 / reasoning models from burning tokens)
            payload["reasoning"] = {"effort": "none", "exclude": True}
        if provider_sort:
            # OpenRouter provider routing preference (e.g. "price", "throughput", "latency")
            payload["provider"] = {"sort": provider_sort}
        return OPENROUTER_CHAT_URL, headers, payload

    if prov == "lemonade":
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return lemonade_url, headers, payload

    raise ValueError(f"Unsupported LLM provider: {provider!r} (expected 'lemonade' or 'openrouter')")


_REP_LOOP_RE = re.compile(r"(\b\w{2,15}\b)(?:[\s,;:.]+\1){8,}", re.IGNORECASE)


def is_degenerate_repetition_loop(text: str) -> bool:
    """Detect quantized-provider degenerate repetition loops (e.g. 'our our our our...')."""
    s = (text or "").strip()
    if not s:
        return False
    if _REP_LOOP_RE.search(s):
        return True
    toks = re.findall(r"\b\w{2,15}\b", s.lower())
    if len(toks) >= 24:
        top_cnt = max((toks.count(w) for w in set(toks[:20])), default=0)
        if (top_cnt / float(len(toks))) >= 0.65:
            return True
    return False


def chat_completion_text(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 4096,
    temperature: float = 0.15,
    disable_thinking: bool = True,
    timeout: int = 240,
    max_retries: int = 5,
    tracker: UsageTracker | None = None,
    api_key: str | None = None,
    provider_sort: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Send a chat completion request with robust retries and return (content_text, raw_response).

    If a cheap price-sorted OpenRouter endpoint triggers a degenerate repetition loop
    (e.g. 'our our our...'), retries automatically drop `provider_sort` and nudge temperature
    so OpenRouter routes to a different healthy backend and breaks the loop immediately.
    """
    last_err: Exception | None = None
    cur_sort = provider_sort
    cur_temp = temperature

    for attempt in range(1, max_retries + 1):
        url, headers, payload = build_chat_request(
            provider=provider,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=cur_temp,
            disable_thinking=disable_thinking,
            api_key=api_key,
            provider_sort=cur_sort,
        )
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if "error" in body and body["error"]:
                raise RuntimeError(f"Provider API error: {body['error']}")
            choice = body["choices"][0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "").strip()
            if not content:
                finish = choice.get("finish_reason")
                raise ValueError(f"Empty completion content returned (finish_reason={finish})")
            if is_degenerate_repetition_loop(content):
                # Switch off cheapest provider & bump temperature so next attempt breaks the loop
                cur_sort = None
                cur_temp = max(cur_temp, 0.35)
                raise ValueError(f"Degenerate repetition loop detected: {content[:120]}")
            if tracker is not None:
                tracker.record(body.get("usage"), model=model, provider=provider)
            return content, body
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            if exc.code in (401, 402, 403, 404):
                # Auth / insufficient credit / bad model — fail fast without pointless retries
                raise last_err from exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait_s = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else min(30.0, 2.5 * (2 ** (attempt - 1)))
            if tracker is not None:
                tracker.record_retry()
            if attempt >= 2:
                cur_sort = None
            if attempt < max_retries:
                time.sleep(wait_s)
        except Exception as exc:
            last_err = exc
            if tracker is not None:
                tracker.record_retry()
            if attempt >= 2:
                cur_sort = None
                cur_temp = max(cur_temp, 0.35)
            if attempt < max_retries:
                time.sleep(min(20.0, 2.0 * attempt))

    raise RuntimeError(f"{provider} call failed ({model}) after {max_retries} attempts: {last_err}")


def extract_json_object(raw: str) -> dict[str, Any]:
    """Strip markdown fences if present and parse the outermost JSON object."""
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from completion: {s[:200]}")


def chat_completion_json(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    required_any_keys: tuple[str, ...] = (),
    max_tokens: int = 4096,
    temperature: float = 0.15,
    disable_thinking: bool = True,
    timeout: int = 240,
    max_retries: int = 4,
    tracker: UsageTracker | None = None,
    api_key: str | None = None,
    provider_sort: str | None = None,
) -> dict[str, Any]:
    """Call chat completion and return a validated JSON dict (retrying on malformed JSON)."""
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        # On retry, drop cheapest-provider pinning and nudge temperature to escape quantized loops
        eff_sort = provider_sort if attempt == 1 else None
        eff_temp = temperature if attempt == 1 else max(temperature, 0.35)
        try:
            text, _ = chat_completion_text(
                provider=provider,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=eff_temp,
                disable_thinking=disable_thinking,
                timeout=timeout,
                max_retries=2,
                tracker=tracker,
                api_key=api_key,
                provider_sort=eff_sort,
            )
            parsed = extract_json_object(text)
            if required_any_keys and not any(parsed.get(k) for k in required_any_keys):
                raise ValueError(f"Missing required JSON keys {required_any_keys}: {text[:160]}")
            return parsed
        except RuntimeError as exc:
            # Fail fast on auth/credit errors
            if any(code in str(exc) for code in ("HTTP 401", "HTTP 402", "HTTP 403", "not configured")):
                raise
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"{provider} JSON call failed ({model}) after {max_retries} attempts: {last_err}")


def check_openrouter_account(api_key: str | None = None) -> dict[str, Any]:
    """Query OpenRouter `/api/v1/key` to verify key validity and remaining credit (never returns key)."""
    key = (api_key if api_key is not None else get_openrouter_api_key()).strip()
    if not key:
        raise RuntimeError("No OpenRouter API key found.")
    req = urllib.request.Request(
        OPENROUTER_KEY_URL,
        headers={
            "Authorization": f"Bearer {key}",
            "User-Agent": "RediscoverResearch/1.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))
