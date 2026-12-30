#!/usr/bin/env python3
"""Configure and verify OpenRouter (google/gemma-4-31b-it) for fast, low-cost Layer 2 translations.

Stores the API key strictly in gitignored `data/private/openrouter.local.json` (never tracked in git)
and runs a tiny archival JSON smoke test to verify latency, thinking-disabled output, and cost.

Usage:
  .venv\\Scripts\\python.exe scripts/setup_openrouter.py --key sk-or-v1-...
  .venv\\Scripts\\python.exe scripts/setup_openrouter.py --test-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.core.llm_provider import (
    DEFAULT_OPENROUTER_MODEL,
    PRIVATE_KEY_FILE,
    UsageTracker,
    chat_completion_json,
    check_openrouter_account,
    get_openrouter_api_key,
    save_openrouter_api_key,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Save & smoke-test OpenRouter API key for Rediscover Layer 2")
    ap.add_argument("--key", type=str, default="", help="OpenRouter API key (sk-or-v1-...)")
    ap.add_argument("--model", type=str, default=DEFAULT_OPENROUTER_MODEL)
    ap.add_argument("--test-only", action="store_true", help="Skip saving; verify existing key only")
    args = ap.parse_args()

    if args.key and not args.test_only:
        dest = save_openrouter_api_key(args.key)
        print(f"[SAVED] OpenRouter key written to gitignored {dest}", flush=True)

    key = get_openrouter_api_key()
    if not key:
        print(
            f"[MISSING] No OpenRouter API key found in OPENROUTER_API_KEY, .env, or {PRIVATE_KEY_FILE}.\n"
            "Pass --key sk-or-v1-... to save it locally.",
            flush=True,
        )
        return 1

    print("[1/2] Checking OpenRouter account / credit limits...", flush=True)
    info = check_openrouter_account(key)
    data = info.get("data") or info
    print(
        f"      label={data.get('label', '')!r} | limit={data.get('limit')} | "
        f"usage=${float(data.get('usage') or 0.0):.4f} | limit_remaining={data.get('limit_remaining')} | "
        f"is_free_tier={data.get('is_free_tier')}",
        flush=True,
    )

    print(f"[2/2] Running live archival JSON smoke test on '{args.model}' (reasoning=none)...", flush=True)
    tracker = UsageTracker()
    t0 = time.perf_counter()
    res = chat_completion_json(
        provider="openrouter",
        model=args.model,
        system_prompt=(
            "You are an expert 18th-century archival translator. "
            'Return ONLY valid JSON: {"language": "...", "english_translation": "...", "modern_german": "..."}'
        ),
        user_prompt="Translate diplomatically: '306 bques vin Rouge ........ 67625 lt. Estat de la vente fait à Léogâne le 14 Mars 1744.'",
        required_any_keys=("english_translation",),
        max_tokens=300,
        tracker=tracker,
    )
    dt = time.perf_counter() - t0
    print(f"      OK in {dt:.2f}s | {tracker.summary()}", flush=True)
    print(f"      EN: {res.get('english_translation')}", flush=True)
    print(f"      DE: {res.get('modern_german')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
