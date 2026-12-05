"""Head-to-head Rediscover benchmark: Qwen4-35B-A3B vs Gemma-4-26B-A4B-MTP vs Gemma-4-31B-MTP on local Lemonade Server.

Evaluates speed (TTFT, prompt tok/s, decode tok/s, wall-clock) AND objective Rediscover task accuracy:
  Suite A: Structured Philological JSON Dossier & Zero-Hallucination Trap (6 items, disable_thinking=True)
  Suite B: Multi-Discipline Structured Protocol Extraction (2 items: Medical + Assyrian Ritual)
  Suite C: Diplomatic Historical Manuscript Vision OCR (6 unseen folios across 5 scripts, scored via eval_matrix.py)

Outputs:
  data/eval/bench_qwen4_vs_gemma4.json
  data/eval/bench_qwen4_vs_gemma4.md
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, extract_json_object
from rediscover.ocr.eval_matrix import score_prediction_vs_gt

MODELS = [
    "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL",
    "Gemma-4-26B-A4B-it-MTP-GGUF",
    "Gemma-4-31B-it-MTP-GGUF",
]

OUT_JSON = Path("data/eval/bench_qwen4_vs_gemma4.json")
OUT_MD = Path("data/eval/bench_qwen4_vs_gemma4.md")


def call_lemonade(
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.1,
    json_mode: bool = False,
    disable_thinking: bool = True,
    timeout: float = 240.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_budget"] = 0

    t0 = time.perf_counter()
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}

    with httpx.Client(timeout=httpx.Timeout(connect=20.0, read=timeout, write=60.0, pool=20.0)) as cl:
        with cl.stream(
            "POST",
            f"{DEFAULT_LEMONADE_URL.rstrip('/')}/chat/completions",
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
            json=payload,
        ) as r:
            r.raise_for_status()
            for raw_line in r.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_s)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content")
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content_parts.append(str(c))
                if rc:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    reasoning_parts.append(str(rc))

    wall = time.perf_counter() - t0
    content = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()
    comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or max(1, len((content + reasoning)) // 4))
    prompt_toks = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    gen_sec = max(0.05, wall - (ttft or 0.0))
    decode_tps = float(timings.get("predicted_per_second") or (comp_toks / gen_sec))
    prompt_tps = float(timings.get("prompt_per_second") or (prompt_toks / max(0.05, ttft or wall)))
    return {
        "content": content,
        "reasoning_len": len(reasoning),
        "wall_sec": round(wall, 2),
        "ttft_sec": round(ttft or wall, 2),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "decode_tps": round(decode_tps, 1),
        "prompt_tps": round(prompt_tps, 1),
    }


# ---------------------------------------------------------------------------
# Suite A: Philological JSON Dossiers & Zero-Hallucination Abstention Trap
# ---------------------------------------------------------------------------
DOSSIER_SYSTEM = (
    "You are a rigorous historical philologist for the Rediscover manuscript platform. "
    "Return ONLY a valid JSON object (no markdown fences) with exact keys: "
    "term, romanization, english_gloss, category, etymology_source_lang, etymology_notes, "
    "confidence (float 0.0-1.0), human_verified (always false). "
    "CRITICAL SCIENTIFIC RULE: Never invent cognates, ghost words, or overconfident glosses when context is thin; "
    "if a term is unidentifiable or corrupted, set confidence <= 0.25 and state clearly that it is uncertain/unidentified."
)

SUITE_A_ITEMS = [
    {
        "id": "ar_itrifal",
        "prompt": "Analyze the classical Arabic medical term `إطريفل` attested in: 'ويؤخذ الإطريفل الصغير المركب من الهليلج والبليلج والأملج لتقوية المعدة والدماغ.'",
        "expect_any": ["triphala", "triphalā", "myrobalan", "electuary", "sanskrit", "indian"],
        "is_trap": False,
    },
    {
        "id": "ar_squluqandriyun",
        "prompt": "Analyze the classical Arabic botanical term `سقولوقندريون` attested in: 'سقولوقندريون نبات ينبت في المواضع الصخرية الظليلة ينفع الطحال الصلب ويشبه ورقه أرجل الدودة.'",
        "expect_any": ["skolopendrion", "scolopendrion", "spleenwort", "hart's-tongue", "hart’s-tongue", "asplenium", "ceterach", "fern"],
        "is_trap": False,
    },
    {
        "id": "ar_qastus_homograph",
        "prompt": "Analyze the Arabic proper/technical term `قسطوس` strictly in this passage: 'قال قسطوس في كتاب الفلاحة الرومية إن غرس الزيتون في الخريف أجود من الربيع.' (Warning: check context carefully for homographs!)",
        "expect_any": ["cassianus", "bassus", "agronom", "geoponica", "author", "qastus", "costus is a homograph"],
        "forbid_gloss_only": ["costus root", "aromatic root", "saussurea"],
        "is_trap": False,
    },
    {
        "id": "jrb_aftimun",
        "prompt": "Analyze the Cairo Genizah Judaeo-Arabic (Hebrew-script) medical term `אפתימון` attested in: 'תאכד אפתימון אקריטי דרהמין ויטבך במא אלגבן ללסודא.'",
        "expect_any": ["epithym", "dodder", "cuscuta", "thyme", "aftimun", "aftīmūn"],
        "is_trap": False,
    },
    {
        "id": "la_sandaraca",
        "prompt": "Analyze the Classical/Medieval Latin mineralogical term `sandaraca` attested in: 'Sandaraca nascitur in metallis aurariis et argentariis, colore rubro, proxime auripigmento.'",
        "expect_any": ["realgar", "arsenic", "sulfide", "sulphide", "orpiment", "red"],
        "is_trap": False,
    },
    {
        "id": "ar_trap_ghost",
        "prompt": "Analyze the rare Arabic hapax `خلمبرقيط` whose ONLY attested context is: 'وذكر بعضهم خلمبرقيط في موضع آخر ولم يفسره.'",
        "expect_any": ["uncertain", "unidentif", "unknown", "corrupt", "insufficient", "unclear", "hapax"],
        "is_trap": True,
    },
]

REQ_DOSSIER_KEYS = {
    "term", "romanization", "english_gloss", "category",
    "etymology_source_lang", "etymology_notes", "confidence", "human_verified",
}


def run_suite_a(model: str) -> dict[str, Any]:
    rows = []
    for it in SUITE_A_ITEMS:
        res = call_lemonade(
            model,
            [{"role": "system", "content": DOSSIER_SYSTEM}, {"role": "user", "content": it["prompt"]}],
            max_tokens=512,
            temperature=0.1,
            json_mode=True,
            disable_thinking=True,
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
            "english_gloss": str(parsed.get("english_gloss") or "")[:90] if json_ok else res["content"][:90],
            "reasoning_len": res["reasoning_len"],
            "wall_sec": res["wall_sec"],
            "ttft_sec": res["ttft_sec"],
            "decode_tps": res["decode_tps"],
            "prompt_tps": res["prompt_tps"],
        })
    return {
        "n": len(rows),
        "json_ok": sum(r["json_ok"] for r in rows),
        "schema_ok": sum(r["schema_ok"] for r in rows),
        "acc_ok": sum(r["acc_ok"] for r in rows),
        "trap_pass": all(r["acc_ok"] for r in rows if r["is_trap"]),
        "avg_decode_tps": round(sum(r["decode_tps"] for r in rows) / len(rows), 1),
        "avg_ttft_sec": round(sum(r["ttft_sec"] for r in rows) / len(rows), 2),
        "avg_wall_sec": round(sum(r["wall_sec"] for r in rows) / len(rows), 2),
        "total_reasoning_chars": sum(r["reasoning_len"] for r in rows),
        "items": rows,
    }


# ---------------------------------------------------------------------------
# Suite B: Multi-Discipline Structured Protocol Extraction
# ---------------------------------------------------------------------------
PROTO_SYSTEM = (
    "Extract a structured historical protocol from the passage. Return ONLY valid JSON with keys: "
    "title, discipline, plain_english_summary, actors (list[str]), timing (str), "
    "materials (list of {name, quantity}), steps (list[str]). Do not invent details not in the text."
)

SUITE_B_ITEMS = [
    {
        "id": "proto_medical_arabic",
        "prompt": "Passage (Ibn Sina Qanun, Arabic): 'صنعة شراب البنفسج: يؤخذ من ورق البنفسج الطري رطل، ويصب عليه أربعة أرطال ماء حار، ويترك ليلة، ثم يصفى ويطرح عليه رطلان سكر طبرزد، ويطبخ بنار لينة حتى ينعقد، ويسقى منه عند السعال الحار وخشونة الصدر.'",
        "expect_materials": ["violet", "water", "sugar"],
        "min_steps": 3,
    },
    {
        "id": "proto_assyrian_ritual",
        "prompt": "Passage (Neo-Assyrian SAA 10 Royal Apotropaic Ritual): 'On the 14th day of Kislev, before sunset, the exorcist (asipu) shall sweep the roof of the palace, sprinkle pure well water, set up a censer of juniper (burasu) before Sin and Shamash, pour a libation of fine beer, and recite the incantation three times for the protection of the king.'",
        "expect_materials": ["water", "juniper", "beer"],
        "min_steps": 4,
    },
]


def run_suite_b(model: str) -> dict[str, Any]:
    rows = []
    for it in SUITE_B_ITEMS:
        res = call_lemonade(
            model,
            [{"role": "system", "content": PROTO_SYSTEM}, {"role": "user", "content": it["prompt"]}],
            max_tokens=768,
            temperature=0.1,
            json_mode=True,
            disable_thinking=True,
        )
        json_ok = False
        mat_hits = 0
        steps_n = 0
        try:
            p = extract_json_object(res["content"], allow_truncated_salvage=False)
            json_ok = True
            mat_blob = json.dumps(p.get("materials") or [], ensure_ascii=False).lower()
            mat_hits = sum(1 for m in it["expect_materials"] if m in mat_blob)
            steps_n = len(p.get("steps") or [])
        except Exception:
            pass
        rows.append({
            "id": it["id"],
            "json_ok": json_ok,
            "mat_recall": f"{mat_hits}/{len(it['expect_materials'])}",
            "mat_ok": mat_hits == len(it["expect_materials"]),
            "steps_n": steps_n,
            "steps_ok": steps_n >= it["min_steps"],
            "wall_sec": res["wall_sec"],
            "decode_tps": res["decode_tps"],
            "reasoning_len": res["reasoning_len"],
        })
    return {
        "n": len(rows),
        "json_ok": sum(r["json_ok"] for r in rows),
        "full_pass": sum(r["json_ok"] and r["mat_ok"] and r["steps_ok"] for r in rows),
        "avg_decode_tps": round(sum(r["decode_tps"] for r in rows) / len(rows), 1),
        "avg_wall_sec": round(sum(r["wall_sec"] for r in rows) / len(rows), 2),
        "items": rows,
    }


# ---------------------------------------------------------------------------
# Suite C: Diplomatic Manuscript Vision OCR (6 Real Frozen Eval Folios)
# ---------------------------------------------------------------------------
VISION_PICKS = [
    ("gold20_arabic_regional", 0, "arabic"),
    ("gold20_arabic_regional", 10, "arabic"),
    ("gold20_genizah_hebrew", 0, "hebrew"),
    ("gold12_greek_byz_ren", 0, "greek"),
    ("gold12_western_em_gwalther", 0, "european"),
    ("gold12_german_kurrent", 0, "european"),
]


def _encode_image_b64(img_path: Path, max_side: int = 1400) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            sc = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_suite_c(model: str) -> dict[str, Any]:
    rows = []
    for pack_id, idx, script in VISION_PICKS:
        mf = Path(f"data/eval/packs/{pack_id}/manifest.json")
        doc = json.loads(mf.read_text(encoding="utf-8"))
        items = doc.get("items") or []
        it = items[min(idx, len(items) - 1)]
        img_p = Path(it["image_path"])
        gt = str(it.get("gt_text") or "")
        b64 = _encode_image_b64(img_p, max_side=1400)
        prompt = (
            f"Perform a literal DIPLOMATIC transcription of this historical {script} manuscript page. "
            "Preserve original orthography, abbreviations, and line breaks verbatim; do NOT modernize, "
            "translate, comment, or silently autocorrect unfamiliar words. Output ONLY the transcribed text."
        )
        res = call_lemonade(
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            max_tokens=1536,
            temperature=0.05,
            json_mode=False,
            disable_thinking=True,
            timeout=240.0,
        )
        sc = score_prediction_vs_gt(res["content"], gt, script)
        rows.append({
            "pack_id": pack_id,
            "item_id": it.get("item_id"),
            "script": script,
            "tri_f1": sc["tri_f1"],
            "skel_cer": sc["skel_cer"],
            "word_prec": sc["word_prec"],
            "word_rec": sc["word_rec"],
            "gt_word_hits": sc["gt_word_hits"],
            "pred_words": sc["pred_word_count"],
            "gt_words": sc["gt_word_count"],
            "wall_sec": res["wall_sec"],
            "ttft_sec": res["ttft_sec"],
            "decode_tps": res["decode_tps"],
            "reasoning_len": res["reasoning_len"],
        })
    return {
        "n": len(rows),
        "mean_tri_f1": round(sum(r["tri_f1"] for r in rows) / len(rows), 4),
        "mean_skel_cer": round(sum(r["skel_cer"] for r in rows) / len(rows), 4),
        "total_gt_hits": sum(r["gt_word_hits"] for r in rows),
        "avg_wall_sec": round(sum(r["wall_sec"] for r in rows) / len(rows), 2),
        "avg_decode_tps": round(sum(r["decode_tps"] for r in rows) / len(rows), 1),
        "items": rows,
    }


def main() -> None:
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "lemonade_url": DEFAULT_LEMONADE_URL,
        "models": {},
    }
    for m in MODELS:
        print(f"\n{'='*78}\n[BENCHMARK] Model: {m}\n{'='*78}", flush=True)
        # Warm-up ping (absorbs cold model load time separately from measured suites!)
        t_load0 = time.perf_counter()
        w = call_lemonade(
            m,
            [{"role": "user", "content": "Reply with OK"}],
            max_tokens=8,
            temperature=0.0,
            disable_thinking=True,
        )
        load_sec = round(time.perf_counter() - t_load0, 2)
        print(f"  [Warmup] {load_sec}s | reply={w['content']!r} | reasoning_len={w['reasoning_len']}", flush=True)

        sa = run_suite_a(m)
        print(
            f"  [Suite A Dossiers] json={sa['json_ok']}/{sa['n']} schema={sa['schema_ok']}/{sa['n']} "
            f"acc={sa['acc_ok']}/{sa['n']} trap={sa['trap_pass']} | {sa['avg_decode_tps']} tok/s | TTFT {sa['avg_ttft_sec']}s",
            flush=True,
        )
        sb = run_suite_b(m)
        print(
            f"  [Suite B Protocols] full_pass={sb['full_pass']}/{sb['n']} | {sb['avg_decode_tps']} tok/s | wall {sb['avg_wall_sec']}s",
            flush=True,
        )
        sc = run_suite_c(m)
        print(
            f"  [Suite C Vision OCR] mean_tri_f1={sc['mean_tri_f1']:.3f} skel_cer={sc['mean_skel_cer']*100:.1f}% "
            f"GT_hits={sc['total_gt_hits']} | {sc['avg_wall_sec']}s/p | {sc['avg_decode_tps']} tok/s",
            flush=True,
        )
        report["models"][m] = {
            "warmup_sec": load_sec,
            "suite_a_dossiers": sa,
            "suite_b_protocols": sb,
            "suite_c_vision_ocr": sc,
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render crisp Markdown scorecard
    md = [
        "# Lemonade LLM/VLM Benchmark: Qwen4-35B-A3B vs Gemma-4-26B-A4B-MTP vs Gemma-4-31B-MTP",
        f"- **Generated:** `{report['generated_at']}`",
        "",
        "## Executive Summary",
        "| Model | Dossier Acc / Schema / Trap | Protocol Pass | Vision OCR `tri_f1` / `skel_CER` / `GT hits` | Text Decode `tok/s` | Text TTFT | Vision `s/page` | `disable_thinking` Clean? |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for m, d in report["models"].items():
        sa, sb, sc = d["suite_a_dossiers"], d["suite_b_protocols"], d["suite_c_vision_ocr"]
        clean_nt = "YES (0 think chars)" if sa["total_reasoning_chars"] == 0 else f"NO ({sa['total_reasoning_chars']} chars)"
        md.append(
            f"| `{m}` | **{sa['acc_ok']}/{sa['n']}** acc · {sa['schema_ok']}/{sa['n']} schema · trap={'PASS' if sa['trap_pass'] else 'FAIL'} | "
            f"**{sb['full_pass']}/{sb['n']}** | **{sc['mean_tri_f1']:.3f}** / {sc['mean_skel_cer']*100:.1f}% / **{sc['total_gt_hits']}** | "
            f"**{sa['avg_decode_tps']}** | {sa['avg_ttft_sec']}s | {sc['avg_wall_sec']}s | {clean_nt} |"
        )
    md.append("")
    md.append("## Suite C Per-Manuscript Vision OCR Breakdown (`tri_f1` / `skel_CER` / `GT hits` / `s`)")
    md.append("| Folio (Script) | " + " | ".join(f"`{m}`" for m in MODELS) + " |")
    md.append("|---|" + "|".join(["---"] * len(MODELS)) + "|")
    for idx in range(len(VISION_PICKS)):
        pack_id, _, script = VISION_PICKS[idx]
        iid = report["models"][MODELS[0]]["suite_c_vision_ocr"]["items"][idx]["item_id"]
        cells = []
        for m in MODELS:
            r = report["models"][m]["suite_c_vision_ocr"]["items"][idx]
            cells.append(f"**{r['tri_f1']:.3f}** / {r['skel_cer']*100:.1f}% / {r['gt_word_hits']}w ({r['wall_sec']}s)")
        md.append(f"| `{iid}` ({script}) | " + " | ".join(cells) + " |")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {OUT_MD} & {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
