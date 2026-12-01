"""Seeded random wild-manuscript blind OCR audit & automatic gap detector (Wave 2 / Wave 3).

Randomly samples untranscribed / strictly unseen folios across all 8 historical domains
(excluding Wave 1 folios when `--exclude-wave1` is set), runs the completely blind
end-to-end Rediscover pipeline (`script="auto"`, `auto_route=True`, `use_beam=True`),
and emits a structured JSON + Markdown Gap Report flagging every routing mismatch,
low-lex3 anomaly, slow folio, or Stage-2 language disagreement.

Usage:
  python scripts/wild_sanity_audit.py --sample-size 30 --seed 42 --out data/eval/wild_audit_wave2
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from rediscover.ocr.escalation import escalate_ocr_page
from rediscover.ocr.lexicon import lexicon_hits
from rediscover.ocr.script_router import TextLanguageSorter, default_router_model_dir

WAVE1_EXCLUDED_SUBSTRINGS = (
    "dent_ar_wellcome_ms_ar_47_p012",
    "dent_ar_wellcome_ms_ar_127_p030",
    "dent_med_pgp_10293",
    "dent_med_pgp_11138",
    "syriac_vatsir112_f30",
    "syriac_vatsir111_f20",
    "dent_grk_ubb_AN_III_11_p040",
    "dent_grk_wellcome_gr_354_p025",
    "dent_lat_csg_751_p040",
    "dent_lat_ubb_D_III_14_p025",
    "phase5_bilingual_basel_a_vii_3_f015",
    "gold12_german_kanzlei_u_17_0020_0",
    "gold12_german_kurrent_HGB_1_001_034_0",
    "gold12_western_em_gwalther_00_em_gwalther_16c_humanist_1111764",
    "108_8ed48_default",
)


def _is_wave1(p: Path) -> bool:
    s = p.as_posix()
    return any(tok in s for tok in WAVE1_EXCLUDED_SUBSTRINGS)


def collect_domain_pools(
    data_root: Path,
    *,
    exclude_wave1: bool = True,
    excluded_paths: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build candidate pools of untranscribed or strictly unseen folios across all domains."""
    excl_norm = {Path(p).resolve().as_posix().lower() for p in (excluded_paths or set())}
    pools: dict[str, list[dict[str, Any]]] = {
        "arabic": [],
        "hebrew": [],
        "syriac": [],
        "greek": [],
        "latin": [],
        "german_kanzlei": [],
        "german_kurrent": [],
        "western_humanist_16c": [],
        "european_early_modern": [],
    }
    scans = data_root / "scans"

    def _add(domain: str, path: Path, expected_script: str, source_tag: str) -> None:
        if not path.exists() or path.stat().st_size < 40_000:
            return
        if exclude_wave1 and _is_wave1(path):
            return
        if path.resolve().as_posix().lower() in excl_norm:
            return
        pools[domain].append(
            {
                "domain": domain,
                "expected_script": expected_script,
                "source": source_tag,
                "path": str(path),
                "id": f"{domain}:{path.parent.name}_{path.stem}"[:64],
            }
        )

    # 1. Arabic untranscribed Wellcome medical codices
    for d in sorted(scans.glob("dent_ar_wellcome_*")):
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            _add("arabic", img, "arabic", f"untranscribed:{d.name}")
            break

    # 2. Hebrew / Judaeo-Arabic untranscribed Genizah medical fragments (>150KB readable folios)
    for d in sorted(scans.glob("dent_med_pgp_*")):
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            if img.stat().st_size >= 160_000:
                _add("hebrew", img, "hebrew", f"untranscribed:{d.name}")
            break

    # 3. Greek untranscribed Basel & Wellcome medical codices + Vatican Greek Uncial
    for d in sorted(scans.glob("dent_grk_*")):
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            _add("greek", img, "greek", f"untranscribed:{d.name}")
            break
    unc_dir = data_root / "corpora_htr" / "greek_uncial_vaticanus_iiif" / "extracted"
    if unc_dir.exists():
        for img in sorted(unc_dir.rglob("*.jpg"))[:8]:
            _add("greek", img, "greek", f"untranscribed_uncial:{img.stem}")

    # 4. Medieval Latin untranscribed St. Gallen, Basel & FMB medical codices
    for d in sorted(scans.glob("dent_lat_*")):
        for img in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png")):
            _add("latin", img, "latin", f"untranscribed:{d.name}")
            break

    # 5. Syriac strictly held-out Serto + 12th-c. Estrangelo (gold24) + wild Vatican Syriac scans
    syr_g24 = data_root / "eval" / "packs" / "gold24_syriac_serto_estrangelo" / "manifest.json"
    if syr_g24.exists():
        for it in json.loads(syr_g24.read_text(encoding="utf-8")).get("items") or []:
            ip = Path(str(it.get("image_path") or ""))
            if not ip.is_absolute():
                ip = REPO / ip
            tag = "heldout_estrangelo" if "stmarks" in str(it.get("source_corpus", "")).lower() or "estrangelo" in str(it.get("language", "")).lower() else "heldout_serto"
            _add("syriac", ip, "syriac", f"{tag}:{ip.stem[:28]}")
    else:
        syr_dir = data_root / "corpora_htr" / "syriac_onb_syr1" / "extracted"
        if syr_dir.exists():
            syr_imgs = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif") for p in syr_dir.rglob(ext))
            for img in syr_imgs[-12:]:
                _add("syriac", img, "syriac", f"heldout_serto:{img.stem}")
    wild_dir = scans / "wild_sanity_check"
    if wild_dir.exists():
        for img in sorted(wild_dir.glob("syriac_*.jpg")):
            _add("syriac", img, "syriac", f"untranscribed_estrangelo:{img.stem}")

    # 6. Strictly unseen German Kanzlei, German Kurrent, 16th-c. Humanist Latin, 17th-c. Early Modern
    pack_specs = [
        ("german_kanzlei", "gold12_german_kanzlei", "german"),
        ("german_kurrent", "gold12_german_kurrent", "german"),
        ("western_humanist_16c", "gold12_western_em_gwalther", "latin"),
        ("european_early_modern", "gold20_early_modern", "european"),
    ]
    for dom, pack_name, exp_sc in pack_specs:
        mf = data_root / "eval" / "packs" / pack_name / "manifest.json"
        if not mf.exists():
            continue
        em_reserved = ("lettres-de-bossuet", "pensées-sur-la-religion", "recueil-lettres")
        for it in json.loads(mf.read_text(encoding="utf-8")).get("items") or []:
            if pack_name == "gold20_early_modern":
                sh = str(it.get("shelfmark") or "").lower()
                if not any(sh.startswith(pref) for pref in em_reserved):
                    continue
            ip = Path(str(it.get("image_path") or ""))
            if not ip.is_absolute():
                ip = REPO / ip
            _add(dom, ip, exp_sc, f"unseen:{pack_name}")

    return pools


def stratified_sample(pools: dict[str, list[dict[str, Any]]], sample_size: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    non_empty = {k: list(v) for k, v in pools.items() if v}
    for v in non_empty.values():
        rng.shuffle(v)
    picked: list[dict[str, Any]] = []
    keys = sorted(non_empty.keys())
    idx = 0
    while len(picked) < sample_size and any(non_empty.values()):
        k = keys[idx % len(keys)]
        if non_empty[k]:
            picked.append(non_empty[k].pop(0))
        idx += 1
    return picked


def run_audit(
    sample_size: int = 30,
    seed: int = 42,
    *,
    out_prefix: Path,
    exclude_wave1: bool = True,
    exclude_json: Path | None = None,
    allow_stage2: bool = True,
    allow_stage3: bool = False,
    use_beam: bool = True,
) -> dict[str, Any]:
    data_root = REPO / "data"
    excl_paths: set[str] = set()
    if exclude_json and exclude_json.exists():
        prev = json.loads(exclude_json.read_text(encoding="utf-8"))
        for r in prev.get("records") or []:
            if r.get("path"):
                excl_paths.add(str(r["path"]))
    pools = collect_domain_pools(data_root, exclude_wave1=exclude_wave1, excluded_paths=excl_paths)
    sample = stratified_sample(pools, sample_size=sample_size, seed=seed)
    print(
        f"[WildAudit] Sampled {len(sample)} random folios (seed={seed}) across "
        f"{len({s['domain'] for s in sample})} domains: "
        + ", ".join(f"{k}={sum(1 for s in sample if s['domain']==k)}" for k in sorted(pools)),
        flush=True,
    )

    sorter = None
    sp = default_router_model_dir(data_root) / "text_sorter_v1.json"
    if sp.exists():
        sorter = TextLanguageSorter.load(sp)

    records: list[dict[str, Any]] = []
    out_json = out_prefix.with_suffix(".json")
    out_md = out_prefix.with_suffix(".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(sample, 1):
        t0 = time.perf_counter()
        print(f"\n[{i:02d}/{len(sample)}] {item['id']} ({item['source']})", flush=True)
        try:
            res = escalate_ocr_page(
                Path(item["path"]),
                script="auto",
                auto_route=True,
                use_beam=use_beam,
                allow_stage2_contrast=allow_stage2,
                allow_stage3_edge_cases=allow_stage3,
                enable_line_rescue=False,
            )
            dt = round(time.perf_counter() - t0, 1)
            ar = res.get("auto_route") or {}
            det_script = str(res.get("detected_script") or "")
            text = (res.get("combined_text") or "").strip()
            lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("===")]
            eval_sc = det_script.split("+")[0] if "+" in det_script else det_script
            lh = (
                lexicon_hits(text, eval_sc)
                if eval_sc in {"hebrew", "arabic", "syriac", "greek", "latin", "german", "european"}
                else {}
            )
            lex_ratio = round(float(lh.get("lex3_ratio", 0.0)), 3) if lh else 0.0
            s2 = sorter.classify_text(text) if (sorter and text) else {}

            # Automatic gap flags!
            exp_sc = item["expected_script"]
            latin_family = {"latin", "german", "european"}
            script_ok = (exp_sc in det_script.split("+")) or (
                exp_sc in latin_family and any(s in latin_family for s in det_script.split("+"))
            )
            exact_script_ok = exp_sc in det_script.split("+")
            gaps: list[str] = []
            if not script_ok:
                gaps.append(f"WRONG_SCRIPT(exp={exp_sc},got={det_script})")
            elif not exact_script_ok:
                gaps.append(f"SUBSCRIPT_DRIFT(exp={exp_sc},got={det_script})")
            if lex_ratio < 0.25 and int(res.get("total_words") or 0) >= 15:
                gaps.append(f"LOW_LEX3({lex_ratio:.2f})")
            if int(res.get("total_words") or 0) < 10:
                gaps.append(f"SPARSE_OCR({res.get('total_words')}w)")
            if res.get("needs_investigation"):
                gaps.append("NEEDS_INVESTIGATION")
            if dt > 90.0:
                gaps.append(f"SLOW({dt}s)")

            rec = {
                **item,
                "elapsed_s": dt,
                "route": ar.get("route"),
                "route_conf": round(float(ar.get("confidence") or 0.0), 3),
                "tiebreaker_flipped": bool((ar.get("tiebreaker") or {}).get("flipped", False)),
                "detected_script": det_script,
                "model_used": res.get("model_used"),
                "mode": res.get("mode"),
                "words": int(res.get("total_words") or 0),
                "lex3": int(res.get("total_lex3") or 0),
                "lex3_ratio": lex_ratio,
                "mean_conf": round(float(res.get("mean_confidence") or 0.0), 3),
                "needs_investigation": bool(res.get("needs_investigation", False)),
                "stage2_lang": s2.get("language") if isinstance(s2, dict) else None,
                "script_ok": script_ok,
                "exact_script_ok": exact_script_ok,
                "gaps": gaps,
                "sample_lines": lines[:6],
            }
            print(
                f"    route={rec['route']} ({rec['route_conf']}) -> {rec['model_used']} | "
                f"words={rec['words']} lex3={rec['lex3']} ({rec['lex3_ratio']}) conf={rec['mean_conf']} "
                f"({dt}s) | gaps={rec['gaps'] or 'OK'}",
                flush=True,
            )
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 1)
            rec = {**item, "elapsed_s": dt, "error": str(exc), "script_ok": False, "exact_script_ok": False, "gaps": [f"ERROR:{exc}"]}
            print(f"    [ERROR] {exc} ({dt}s)", flush=True)
        records.append(rec)
        out_json.write_text(json.dumps({"seed": seed, "n": len(records), "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary & Markdown report
    n = max(1, len(records))
    n_script_ok = sum(1 for r in records if r.get("script_ok"))
    n_exact_ok = sum(1 for r in records if r.get("exact_script_ok"))
    n_clean = sum(1 for r in records if not r.get("gaps"))
    times = sorted(float(r.get("elapsed_s") or 0.0) for r in records)
    med_s = times[len(times) // 2] if times else 0.0
    summary = {
        "seed": seed,
        "n_folios": len(records),
        "script_family_acc": round(n_script_ok / n, 4),
        "exact_script_acc": round(n_exact_ok / n, 4),
        "zero_gap_folios": n_clean,
        "median_elapsed_s": round(med_s, 1),
        "records": records,
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Wild Random Manuscript Audit (N={len(records)}, seed={seed})",
        "",
        f"- **Script Family Accuracy:** `{n_script_ok}/{len(records)}` (`{n_script_ok/n*100:.1f}%`)",
        f"- **Exact Script Accuracy:** `{n_exact_ok}/{len(records)}` (`{n_exact_ok/n*100:.1f}%`)",
        f"- **Zero-Gap Clean Folios:** `{n_clean}/{len(records)}` | **Median Time:** `{med_s:.1f}s/folio`",
        "",
        "| # | Domain | Route (Conf) | Model Used | Words / `lex3` (`ratio`) | Conf | Time | Gap Flags | Sample Excerpt |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(records, 1):
        snip = " / ".join(r.get("sample_lines", [])[:2]).replace("|", "¦")[:100]
        gstr = ", ".join(r.get("gaps") or []) or "OK"
        md_lines.append(
            f"| {idx} | `{r['domain']}` | `{r.get('route')}` ({r.get('route_conf')}) | `{r.get('model_used')}` | "
            f"{r.get('words',0)} / {r.get('lex3',0)} (`{r.get('lex3_ratio',0)}`) | `{r.get('mean_conf',0)}` | "
            f"{r.get('elapsed_s',0)}s | {gstr} | {snip} |"
        )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[WildAudit] Summary: script={n_script_ok}/{len(records)} exact={n_exact_ok}/{len(records)} clean={n_clean}/{len(records)} med={med_s:.1f}s -> {out_md}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Seeded random wild-manuscript blind OCR audit.")
    ap.add_argument("--sample-size", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=REPO / "data/eval/wild_audit_wave2")
    ap.add_argument("--exclude-json", type=Path, default=None, help="Exclude folios already audited in a previous wave JSON")
    ap.add_argument("--include-wave1", action="store_true")
    ap.add_argument("--no-stage2", action="store_true")
    ap.add_argument("--no-beam", action="store_true")
    args = ap.parse_args()
    run_audit(
        sample_size=args.sample_size,
        seed=args.seed,
        out_prefix=args.out,
        exclude_wave1=not args.include_wave1,
        exclude_json=args.exclude_json,
        allow_stage2=not args.no_stage2,
        use_beam=not args.no_beam,
    )
