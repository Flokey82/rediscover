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
        "Qwen3.6-35B-A3B-MTP-GGUF",
        "Gemma-4-26B-A4B-it-GGUF",
        "Qwen3-30B-A3B-GGUF",
        "Gemma-4-12B-it-GGUF",
        "granite-4.0-h-tiny-GGUF",
    ),
    "dossier": (
        "Gemma-4-26B-A4B-it-MTP-GGUF",
        "Qwen3.6-35B-A3B-MTP-GGUF",
        "Qwen3.6-27B-MTP-GGUF",
        "Gemma-4-31B-it-MTP-GGUF",
        "Qwen3-Next-80B-A3B-Instruct-GGUF",
        "Qwen3-30B-A3B-GGUF",
    ),
    "embeddings": (
        "Qwen3-Embedding-8B-GGUF",
        "Qwen3-Embedding-4B-GGUF",
        "Qwen3-Embedding-0.6B-GGUF",
    ),
    "vision": (
        "Qwen3-VL-8B-Instruct-GGUF",
        "Gemma-4-26B-A4B-it-MTP-GGUF",
        "Qwen3.6-27B-MTP-GGUF",
        "Gemma-4-31B-it-MTP-GGUF",
    ),
}

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM output (handling <think> blocks and markdown fences)."""
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    fence = JSON_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: slice outermost { ... }
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON object from model response: {cleaned[:300]}")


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
        if provider == "gemini":
            return self._chat_gemini(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model or "gemini-2.5-flash",
                temperature=temperature,
                max_tokens=max_tokens,
            )

        chosen = self.pick_best_model(role=role, requested=model)
        payload: dict[str, Any] = {
            "model": chosen,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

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

        # Streaming SSE mode prevents Lemonade/llama-server idle proxy timeouts on long prompts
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

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        role: str = "dossier",
        provider: str = "lemonade",
        temperature: float = 0.15,
        max_tokens: int = 2500,
        disable_thinking: bool = True,
    ) -> tuple[dict[str, Any], str]:
        last_err: Exception | None = None
        for attempt in range(2):
            # Attempt 0 avoids GBNF json_object grammar which stalls llama.cpp MTP speculative decoding
            text, chosen = self.chat_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model,
                role=role,
                provider=provider,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=(attempt == 1),
                disable_thinking=disable_thinking,
                stream=True,
            )
            try:
                return extract_json_object(text), chosen
            except Exception as exc:
                last_err = exc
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
