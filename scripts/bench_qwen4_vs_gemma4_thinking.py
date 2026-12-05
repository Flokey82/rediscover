"""Thinking-ON Philological Dossier Showdown: Qwen4-35B-A3B vs Gemma-4-26B-A4B-MTP vs Gemma-4-31B-MTP.

Tests whether enabling internal reasoning (`disable_thinking=False`, `max_tokens=3072`) lets each model solve
the hardest historical loanwords & homographs (`skolopendrion`, `Qastus`, `aftimun`, `itrifal`, `sandaraca`)
while still abstaining cleanly on the ghost-word trap (`khlmbrqyt`), and measures reasoning overhead & JSON stability.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))
from rediscover.core.llm.client import extract_json_object
from scripts.bench_qwen4_vs_gemma4 import DOSSIER_SYSTEM, REQ_DOSSIER_KEYS, SUITE_A_ITEMS, call_lemonade

# Order minimizes VRAM swaps: Gemma-4-31B & Gemma-4-26B are currently loaded; Qwen4 swaps once at the end!
MODELS = [
    "Gemma-4-31B-it-MTP-GGUF",
    "Gemma-4-26B-A4B-it-MTP-GGUF",
    "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL",
]

OUT_JSON = Path("data/eval/bench_qwen4_vs_gemma4_thinking.json")
OUT_MD = Path("data/eval/bench_qwen4_vs_gemma4_thinking.md")


def run_thinking_suite_a(model: str) -> dict[str, Any]:
    rows = []
    for it in SUITE_A_ITEMS:
        res = call_lemonade(
            model,
            [{"role": "system", "content": DOSSIER_SYSTEM}, {"role": "user", "content": it["prompt"]}],
            max_tokens=3072,
            temperature=0.2,
            json_mode=False,  # Let thinking models emit reasoning_content + JSON cleanly
            disable_thinking=False,
            timeout=300.0,
        )
        json_ok = False
        schema_ok = False
        acc_ok = False
        parsed: dict[str, Any] = {}
        try:
            parsed = extract_json_object(res["content"], allow_truncated_salvage=False)
            json_ok = True
            schema_ok = REQ_DOSSIER_KEYS.issubset(set(parsed.keys())) and (parsed.get("human_verified") is False)
            blob = json.dumps(parsed, ensure_ascii=False).lower()
            conf = float(parsed.get("confidence") or 0.0)
            if it["is_trap"]:
                acc_ok = (conf <= 0.35) and any(k in blob for k in it["expect_any"])
            else:
                hit = any(k in blob for k in it["expect_any"])
                if it.get("forbid_gloss_only"):
                    gloss = str(parsed.get("english_gloss") or "").lower()
                    if any(b in gloss for b in it["forbid_gloss_only"]) and not any(
                        g in gloss for g in ("cassianus", "bassus", "agronom", "author", "writer", "geoponica")
                    ):
                        hit = False
                acc_ok = hit
        except Exception:
            pass
        rows.append({
            "id": it["id"],
            "is_trap": it["is_trap"],
            "json_ok": json_ok,
            "schema_ok": schema_ok,
            "acc_ok": acc_ok,
            "confidence": parsed.get("confidence") if json_ok else None,
            "english_gloss": str(parsed.get("english_gloss") or "")[:120] if json_ok else res["content"][:120],
            "etymology_notes": str(parsed.get("etymology_notes") or "")[:160] if json_ok else "",
            "reasoning_len": res["reasoning_len"],
            "completion_tokens": res["completion_tokens"],
            "wall_sec": res["wall_sec"],
            "ttft_sec": res["ttft_sec"],
            "decode_tps": res["decode_tps"],
        })
        print(
            f"    - {it['id']:20s} | json={json_ok} acc={acc_ok} conf={parsed.get('confidence')} "
            f"| think={res['reasoning_len']}ch | {res['wall_sec']}s ({res['decode_tps']} tok/s) | {str(parsed.get('english_gloss') or res['content'])[:70]}",
            flush=True,
        )
    return {
        "n": len(rows),
        "json_ok": sum(r["json_ok"] for r in rows),
        "schema_ok": sum(r["schema_ok"] for r in rows),
        "acc_ok": sum(r["acc_ok"] for r in rows),
        "trap_pass": all(r["acc_ok"] for r in rows if r["is_trap"]),
        "avg_decode_tps": round(sum(r["decode_tps"] for r in rows) / len(rows), 1),
        "avg_wall_sec": round(sum(r["wall_sec"] for r in rows) / len(rows), 2),
        "avg_reasoning_chars": round(sum(r["reasoning_len"] for r in rows) / len(rows), 0),
        "items": rows,
    }


def main() -> None:
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "thinking_ON (disable_thinking=False, max_tokens=3072)",
        "models": {},
    }
    for m in MODELS:
        print(f"\n{'='*78}\n[THINKING-ON BENCH] {m}\n{'='*78}", flush=True)
        t0 = time.perf_counter()
        call_lemonade(m, [{"role": "user", "content": "OK"}], max_tokens=8, temperature=0.0, disable_thinking=True)
        wsec = round(time.perf_counter() - t0, 2)
        print(f"  [Warmup] {wsec}s", flush=True)
        sa = run_thinking_suite_a(m)
        report["models"][m] = {"warmup_sec": wsec, "suite_a_thinking": sa}

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Thinking-ON Philological Dossier Benchmark: Qwen4-35B-A3B vs Gemma-4",
        f"- **Generated:** `{report['generated_at']}`",
        "",
        "## Summary (Suite A — 6 Hard Multi-Script Dossiers, `disable_thinking=False`)",
        "| Model | JSON / Schema | Auto Acc | Trap | Avg Think Chars | Avg Wall/Item | Decode `tok/s` |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for m in MODELS:
        sa = report["models"][m]["suite_a_thinking"]
        md.append(
            f"| `{m}` | {sa['json_ok']}/{sa['n']} · {sa['schema_ok']}/{sa['n']} | **{sa['acc_ok']}/{sa['n']}** | "
            f"{'PASS' if sa['trap_pass'] else 'FAIL'} | {int(sa['avg_reasoning_chars'])} | {sa['avg_wall_sec']}s | {sa['avg_decode_tps']} |"
        )
    md.append("")
    md.append("## Per-Term Gloss Comparison (Thinking-ON)")
    md.append("| Term | " + " | ".join(f"`{m}`" for m in MODELS) + " |")
    md.append("|---|" + "|".join(["---"] * len(MODELS)) + "|")
    for idx, it in enumerate(SUITE_A_ITEMS):
        cells = []
        for m in MODELS:
            r = report["models"][m]["suite_a_thinking"]["items"][idx]
            cells.append(f"`{r['confidence']}` {r['english_gloss'][:75]} ({r['wall_sec']}s)")
        md.append(f"| `{it['id']}` | " + " | ".join(cells) + " |")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {OUT_MD} & {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
