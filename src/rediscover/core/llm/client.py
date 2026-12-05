"""Unified LLM & Embedding client: LemonadeSDK (local OpenAI-compatible) + optional Gemini escalation."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import httpx

DEFAULT_LEMONADE_URL = os.environ.get("LEMONADE_BASE_URL", "http://192.168.86.208:8000/api/v1")

# Ordered model preference lists per pipeline role (auto-selects best downloaded on Lemonade)
ROLE_PREFERENCES: dict[str, tuple[str, ...]] = {
    "triage": (
        "Gemma-4-26B-A4B-it-MTP-GGUF",
        "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL",
        "Qwen3.6-35B-A3B-MTP-GGUF",
        "Gemma-4-26B-A4B-it-GGUF",
        "Qwen3-30B-A3B-GGUF",
        "Gemma-4-12B-it-GGUF",
        "granite-4.0-h-tiny-GGUF",
    ),
    "dossier": (
        "Gemma-4-26B-A4B-it-MTP-GGUF",
        "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL",
        "Qwen3.6-35B-A3B-MTP-GGUF",
        "Qwen3.6-27B-MTP-GGUF",
        "Gemma-4-31B-it-MTP-GGUF",
        "Qwen3-Next-80B-A3B-Instruct-GGUF",
        "Qwen3-30B-A3B-GGUF",
    ),
    "agent": (
        "Gemma-4-31B-it-MTP-GGUF",
        "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL",
        "Qwen3.6-27B-MTP-GGUF",
        "Qwen3-Next-80B-A3B-Instruct-GGUF",
        "Qwen3.6-35B-A3B-MTP-GGUF",
        "Gemma-4-26B-A4B-it-MTP-GGUF",
    ),
    "embeddings": (
        "Qwen3-Embedding-8B-GGUF",
        "Qwen3-Embedding-4B-GGUF",
        "Qwen3-Embedding-0.6B-GGUF",
    ),
    "vision": (
        "Gemma-4-26B-A4B-it-MTP-GGUF",
        "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL",
        "Gemma-4-31B-it-MTP-GGUF",
        "Qwen3.6-27B-MTP-GGUF",
        "Qwen3-VL-8B-Instruct-GGUF",
    ),
}

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _strip_think(text: str) -> str:
    s = THINK_BLOCK_RE.sub("", text)
    # If an unclosed <think> precedes a JSON object or trails at the end, strip it cleanly
    if "<think>" in s.lower():
        s = UNCLOSED_THINK_RE.sub("", s)
    return s.strip()


def _try_parse_json_dict(raw: str) -> dict[str, Any] | None:
    for candidate in (raw, TRAILING_COMMA_RE.sub(r"\1", raw)):
        try:
            parsed = json.loads(candidate, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _salvage_truncated_json_dict(raw: str) -> dict[str, Any] | None:
    """Attempt safe structural closure on a JSON object truncated near the end (e.g. mid passage_translations)."""
    start = raw.find("{")
    if start == -1:
        return None
    s = raw[start:].rstrip()
    # Walk string state and open bracket stack to know exactly what needs closing
    in_str = False
    escape = False
    stack: list[str] = []
    last_good_pos = 0
    for idx, ch in enumerate(s):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
                last_good_pos = idx + 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
                last_good_pos = idx + 1
    if not stack:
        return _try_parse_json_dict(s)

    # Try closing directly from current end (closing open quote if needed), then backing off to last comma
    candidates: list[str] = []
    tail = s
    if in_str:
        if tail.endswith("\\"):
            tail = tail[:-1]
        tail = tail + '"'
    candidates.append(tail.rstrip(", \t\r\n") + "".join(reversed(stack)))
    # Also try trimming back to last comma before an incomplete key/value pair
    cut = s.rfind(",")
    if cut > 0:
        prefix = s[:cut]
        # Recompute open brackets for prefix
        p_in = False
        p_esc = False
        p_stack: list[str] = []
        for ch in prefix:
            if p_in:
                if p_esc:
                    p_esc = False
                elif ch == "\\":
                    p_esc = True
                elif ch == '"':
                    p_in = False
                continue
            if ch == '"':
                p_in = True
            elif ch == "{":
                p_stack.append("}")
            elif ch == "[":
                p_stack.append("]")
            elif ch in ("}", "]") and p_stack and p_stack[-1] == ch:
                p_stack.pop()
        if not p_in and p_stack:
            candidates.append(prefix.rstrip(", \t\r\n") + "".join(reversed(p_stack)))
    if last_good_pos > 0 and last_good_pos < len(s):
        candidates.append(s[:last_good_pos].rstrip(", \t\r\n") + "".join(reversed(stack)))

    for cand in candidates:
        parsed = _try_parse_json_dict(cand)
        if parsed and parsed.get("english_gloss"):
            return parsed
    return None


def extract_json_object(text: str, allow_truncated_salvage: bool = False) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM output (handling <think> blocks, fences, and trailing commas)."""
    cleaned = _strip_think(text)
    fence = JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    parsed = _try_parse_json_dict(cleaned)
    if parsed is not None:
        return parsed

    # Fallback: slice outermost { ... }
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = _try_parse_json_dict(cleaned[start : end + 1])
        if parsed is not None:
            return parsed

    if allow_truncated_salvage:
        salvaged = _salvage_truncated_json_dict(cleaned)
        if salvaged is not None:
            return salvaged

    preview = cleaned[:220] + (f" ... [len={len(cleaned)}, tail={cleaned[-120:]!r}]" if len(cleaned) > 260 else "")
    raise ValueError(f"Could not parse JSON object from model response: {preview}")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class LLMRouter:
    """Routes chat and embedding calls to local Lemonade Server (or Gemini API on escalation)."""

    def __init__(
        self,
        lemonade_url: str = DEFAULT_LEMONADE_URL,
        lemonade_api_key: str | None = None,
        gemini_api_key: str | None = None,
        timeout: float = 240.0,
    ) -> None:
        self.lemonade_url = lemonade_url.rstrip("/")
        self.lemonade_api_key = lemonade_api_key or os.environ.get("LEMONADE_API_KEY", "local")
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout = timeout

    def _lemonade_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.lemonade_api_key:
            headers["Authorization"] = f"Bearer {self.lemonade_api_key}"
        return headers

    def list_downloaded_models(self) -> list[dict[str, Any]]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{self.lemonade_url}/models", headers=self._lemonade_headers())
            resp.raise_for_status()
            data = resp.json().get("data", [])
        return [m for m in data if m.get("downloaded")]

    def pick_best_model(self, role: str = "dossier", requested: str | None = None) -> str:
        if requested:
            return requested
        downloaded = self.list_downloaded_models()
        ids = {m["id"] for m in downloaded}
        for candidate in ROLE_PREFERENCES.get(role, ()):
            if candidate in ids:
                return candidate
        # Fallback to any downloaded chat/embedding model
        for m in downloaded:
            labels = set(m.get("labels", []))
            if role == "embeddings" and "embeddings" in labels:
                return str(m["id"])
            if role != "embeddings" and "chat" in labels:
                return str(m["id"])
        raise RuntimeError(f"No suitable downloaded Lemonade model found for role '{role}'.")

    def chat_messages(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        role: str = "dossier",
        provider: str = "lemonade",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
        disable_thinking: bool = True,
        stream: bool = True,
    ) -> tuple[str, str]:
        """Run a multi-turn chat completion (streaming SSE by default on Lemonade)."""
        if provider == "gemini":
            sys_txt = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
            usr_txt = "\n\n".join(
                f"{m.get('role', 'user').upper()}: {m.get('content', '')}"
                for m in messages
                if m.get("role") != "system"
            )
            return self._chat_gemini(
                system_prompt=sys_txt,
                user_prompt=usr_txt,
                model=model or "gemini-2.5-flash",
                temperature=temperature,
                max_tokens=max_tokens,
            )

        chosen = self.pick_best_model(role=role, requested=model)
        payload: dict[str, Any] = {
            "model": chosen,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_budget"] = 0

        timeout_cfg = httpx.Timeout(connect=15.0, read=self.timeout, write=30.0, pool=15.0)
        if not stream:
            with httpx.Client(timeout=timeout_cfg) as client:
                resp = client.post(
                    f"{self.lemonade_url}/chat/completions",
                    headers=self._lemonade_headers(),
                    json=payload,
                )
                resp.raise_for_status()
                body = resp.json()
            msg = body["choices"][0]["message"]
            content = msg.get("content") or ""
            if not content.strip() and msg.get("reasoning_content"):
                content = str(msg["reasoning_content"])
            return THINK_BLOCK_RE.sub("", content).strip(), chosen

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        with httpx.Client(timeout=timeout_cfg) as client:
            with client.stream(
                "POST",
                f"{self.lemonade_url}/chat/completions",
                headers=self._lemonade_headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(str(delta["reasoning_content"]))

        content = "".join(content_parts)
        if not content.strip() and reasoning_parts:
            content = "".join(reasoning_parts)
        return THINK_BLOCK_RE.sub("", content).strip(), chosen

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        role: str = "dossier",
        provider: str = "lemonade",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
        disable_thinking: bool = False,
        stream: bool = True,
    ) -> tuple[str, str]:
        """Run a chat completion (streaming by default on Lemonade to avoid long-prompt timeouts)."""
        return self.chat_messages(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=model,
            role=role,
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            disable_thinking=disable_thinking,
            stream=stream,
        )

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        role: str = "dossier",
        provider: str = "lemonade",
        temperature: float = 0.15,
        max_tokens: int = 4096,
        disable_thinking: bool = True,
    ) -> tuple[dict[str, Any], str]:
        last_err: Exception | None = None
        last_text = ""
        last_chosen = ""
        for attempt in range(2):
            # Attempt 0 avoids GBNF json_object grammar which stalls llama.cpp MTP speculative decoding.
            # On retry (attempt 1), bump max_tokens and add a conciseness reminder so long dossiers don't truncate.
            u_prompt = (
                user_prompt
                if attempt == 0
                else (
                    user_prompt
                    + "\n\nCRITICAL: Return ONLY one complete, valid JSON object. "
                    "Keep summary and each passage_translation concise (1-2 sentences) so the JSON closes cleanly with `}`."
                )
            )
            tok_budget = max_tokens if attempt == 0 else max(max_tokens, 6144)
            text, chosen = self.chat_text(
                system_prompt=system_prompt,
                user_prompt=u_prompt,
                model=model,
                role=role,
                provider=provider,
                temperature=temperature,
                max_tokens=tok_budget,
                json_mode=(attempt == 1),
                disable_thinking=disable_thinking,
                stream=True,
            )
            last_text, last_chosen = text, chosen
            try:
                return extract_json_object(text, allow_truncated_salvage=(attempt == 1)), chosen
            except Exception as exc:
                last_err = exc
        # Last-resort salvage of attempt 0 if attempt 1 returned empty/worse
        try:
            return extract_json_object(last_text, allow_truncated_salvage=True), last_chosen
        except Exception:
            pass
        raise ValueError(f"Model failed to return valid JSON after retry: {last_err}")

    def embed(
        self,
        texts: list[str],
        model: str | None = None,
    ) -> tuple[list[list[float]], str]:
        """Compute multilingual embeddings locally via Lemonade Server (e.g., Qwen3-Embedding-8B-GGUF)."""
        if not texts:
            return [], ""
        chosen = self.pick_best_model(role="embeddings", requested=model)
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.lemonade_url}/embeddings",
                headers=self._lemonade_headers(),
                json={"model": chosen, "input": texts},
            )
            resp.raise_for_status()
            body = resp.json()
        vectors = [item["embedding"] for item in sorted(body["data"], key=lambda d: d["index"])]
        return vectors, chosen

    def _chat_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str]:
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in environment.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, params={"key": self.gemini_api_key}, json=payload)
            resp.raise_for_status()
            body = resp.json()
        parts = body["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
        return text, f"gemini:{model}"
