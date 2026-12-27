"""Wave 10b: Full-Page-Parity Visual Script Router v5b (`script_router_cnn_v5b.onnx`, 26 Routes, 12 Scripts).

Fixes the train/test strip-extraction distribution gap identified in v5:
  - Starts cleanly from proven `cnn_train_strips_v3.pkl` (Wild W1+W2=16/20, Wild W3=5/7, Fraktur=6/6)
    instead of unvalidated `v4.pkl`.
  - Renders ALL new Round 1-8 boosts as realistic FULL PAGES (`1500x2100` / `1600x2200`) and runs
    the EXACT SAME `_page_img_to_strip_records()` (and Stage-0 `isolate_mounted_papyrus_and_mask_tags()`
    for papyri!) used at live inference time:
      1. NEW 26th route `modern_typewriter_print`: 36 full-page archival typewriter letters (18 ALL-CAPS +
         18 mixed-case, 22-34pt mono fonts across 1600x2200 stationery -> 30-46px tall x 1450px wide strips!,
         worn black carbon + faded purple/violet ribbons, slight scan blur & paper grain).
      2. `modern_cursive_19_20c`: 12 full-page violet aniline, blue ballpoint, and soft-graphite uphill
         letters from `CATMuS-Modern` EN+FR `train/` (strictly disjoint from `test/`!).
      3. `coptic_codex`: 10 full-page mounted brown Coptic papyri (`coptic_comm_train.arrow` ->
         `compose_mounted_papyrus_with_decoy_tag` -> `isolate_mounted_papyrus_and_mask_tags` -> strips).
      4. `german_kurrent`: 10 full-page cramped 18c/19c Kurrent + inline Antiqua & postal-cancelled pages
         (`swiss19c` + `dresden` + `bullinger` — zero leakage from ÖNB/WBR!).
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.layout import isolate_mounted_papyrus_and_mask_tags
from rediscover.ocr.script_router import (
    REGION_CLASSES,
    ROUTE_NAMES,
    ROUTER_ROUTES,
    SCRIPT_FAMILIES,
    PaleographicCnnRouter,
    TextLanguageSorter,
    default_router_model_dir,
)
from rediscover.ocr.synthetic.archival_artifacts import (
    apply_aniline_ink_and_pencil_style,
    apply_postal_cancellation_and_stamp,
    compose_mounted_papyrus_with_decoy_tag,
)
from rediscover.ocr.synthetic.bleedthrough_dense import synthesize_high_density_page
from scripts.train_script_router import evaluate_heldout
from scripts.train_script_router_cnn_v2 import evaluate_new_routes
from scripts.train_script_router_cnn_v3 import (
    _page_img_to_strip_records,
    evaluate_fraktur_heldout,
    evaluate_wild_suite,
)
from scripts.train_script_router_cnn_v4 import evaluate_wave3_suite

TW_MIXED = [
    "Wien, am 14. November 1924. Sehr geehrter Herr Direktor!",
    "In Erwiderung Ihres geschätzten Schreibens vom 3. d. M. beehre ich mich,",
    "Ihnen mitzuteilen, dass die betreffenden Akten bereits im Archiv vorliegen.",
    "Mit vorzüglicher Hochachtung zeichnet ergebenst Dr. Franz Obermayer.",
    "Dear Sir, I beg to acknowledge receipt of your letter dated May 12, 1919.",
    "The committee has examined the enclosed manuscript catalogue carefully.",
    "Monsieur le Directeur, j'ai l'honneur de vous informer par la présente",
    "que les documents demandés seront expédiés demain matin par courrier.",
    "K. k. Ministerium für Cultus und Unterricht — Zahl 18429 / Abtheilung IV.",
    "Betreff: Anstellung eines provisorischen Hilfsbeamten in Graz und Linz.",
    "Rechnung Nr. 482 über gelieferte Schreibmaterialien: 145 Kronen 50 Heller.",
    "Bitte um baldige Rücksendung der beigeschlossenen Quittung samt Beilagen.",
    "Prag, den 27. Februar 1913. Werther Freund! Besten Dank für Ihre Karte.",
    "Akademie der Wissenschaften — Sitzungsbericht vom 19. Jänner 1928.",
    "Beiliegend übersende ich Ihnen die gewünschten Abschriften der Briefe.",
    "Hochachtungsvoll verbleibe ich Ihr stets ergebener Mitarbeiter.",
]

TW_ALLCAPS = [
    "LENINGRAD, DEN 28. OKTOBER 1927. SEHR GEEHRTER HERR PROFESSOR!",
    "HERZLICHEN DANK FUER IHRE SENDUNG DER PHOTOGRAPHIEN UND BERICHTE.",
    "DIE AKADEMIE DER WISSENSCHAFTEN ERBITTET BALDIGE ANTWORT PER POST.",
    "WIENER STAATSARCHIV - ABTEILUNG III - AKTENVERMERK NR. 4021/1926.",
    "TELEGRAMM AUS BUDAPEST: ANKUNFT DONNERSTAG FRUEH UM ACHT UHR.",
    "BETRIFFT: KORRESPONDENZ UEBER ORIENTALISCHE HANDSCHRIFTEN IN WIEN.",
    "DEAR COLLEAGUE, PLEASE CONFIRM RECEIPT OF THE SECOND PACKAGE TODAY.",
    "MONSIEUR LE PROFESSEUR, NOUS AVONS BIEN RECU VOTRE COMMUNICATION.",
    "VERZEICHNIS DER EINGELANGTEN BUECHER UND ZEITSCHRIFTEN JAHRGANG 1925.",
    "QUITTUNG UEBER ZWEIHUNDERT SCHILLING EMPFANGEN AM 12. APRIL 1929.",
    "DIREKTION DER OESTERREICHISCHEN NATIONALBIBLIOTHEK - JOSEFSPLATZ 1.",
    "ABSENDER: INSTITUT FUER GESCHICHTSFORSCHUNG, UNIVERSITAET WIEN.",
    "BITTE UM BESTAETIGUNG DES EMPFANGS DER UEBERWIESENEN MANUSKRIPTE.",
    "MIT FREUNDLICHEN GRUESSEN UND BESTEN WUENSCHEN FUER DAS NEUE JAHR.",
]


def _render_fullpage_typewriter_records(kw: dict[str, dict[str, int]], n_pages: int = 36) -> list[dict[str, Any]]:
    """Render full-page (1600x2200) archival typewriter letters and slice via `_page_img_to_strip_records`."""
    mono_fonts = [
        p for p in [
            "C:/Windows/Fonts/cour.ttf",
            "C:/Windows/Fonts/courbd.ttf",
            "C:/Windows/Fonts/lucon.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "C:/Windows/Fonts/CascadiaMono.ttf",
        ]
        if Path(p).exists()
    ]
    rng = random.Random(60501)
    nrng = np.random.default_rng(60502)
    records: list[dict[str, Any]] = []

    for pid in range(n_pages):
        all_caps = (pid % 2 == 1)
        font_path = mono_fonts[pid % len(mono_fonts)]
        ribbon = ["black_worn", "faded_purple_ribbon", "violet_aniline", "black_worn"][pid % 4]
        pw = rng.choice([1500, 1650, 1800])
        ph = rng.choice([2000, 2150, 2280])
        # Real ÖNB typewriter scans at W=1800 have line strip height 32-44 px -> font size 24-36 px!
        fsize = rng.randint(24, 36)
        font = ImageFont.truetype(font_path, fsize)
        pool = TW_ALLCAPS if all_caps else TW_MIXED

        bg_c = (rng.randint(212, 240), rng.randint(218, 242), rng.randint(220, 245))
        pil = Image.new("RGB", (pw, ph), (bg_c[2], bg_c[1], bg_c[0]))
        draw = ImageDraw.Draw(pil)

        margin_l = rng.randint(int(pw * 0.09), int(pw * 0.16))
        margin_r = pw - rng.randint(int(pw * 0.08), int(pw * 0.14))
        line_step = int(round(fsize * rng.uniform(1.65, 2.55)))  # authentic single & 1.5/double typewriter spacing!
        y_cur = rng.randint(150, 280)
        adv = max(12, int(round(fsize * rng.uniform(0.58, 0.66))))
        n_lines = rng.randint(16, 28)

        for li in range(n_lines):
            if y_cur > ph - 180:
                break
            txt = rng.choice(pool)
            if rng.random() < 0.35:
                txt = txt + " " + rng.choice(pool)[:22]
            x_cur = margin_l + (rng.randint(60, 140) if li in (0, 6, 13) else 0)
            for ch in txt:
                if x_cur > margin_r - adv:
                    break
                dy = rng.choice([-1, 0, 0, 0, 1])
                ink_v = rng.randint(36, 108)
                draw.text((x_cur, y_cur + dy), ch, font=font, fill=(ink_v, ink_v, ink_v))
                if rng.random() < 0.18:
                    draw.text((x_cur + 1, y_cur + dy), ch, font=font, fill=(ink_v + 38, ink_v + 38, ink_v + 38))
                x_cur += adv
            y_cur += line_step
            if rng.random() < 0.16:
                y_cur += int(line_step * 0.7)  # paragraph break!

        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        # Authentic archival paper texture + slight scanner softness + ribbon color
        noise = nrng.normal(0.0, rng.uniform(2.5, 6.0), bgr.shape).astype(np.float32)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if rng.random() < 0.75:
            bgr = cv2.GaussianBlur(bgr, (3, 3), rng.uniform(0.5, 1.05))
        if ribbon != "black_worn":
            bgr, _ = apply_aniline_ink_and_pencil_style(bgr, mode=ribbon, strength=rng.uniform(0.75, 0.92), seed=61000 + pid)

        hand_id = f"v5b_tw_{'caps' if all_caps else 'mix'}_{pid:02d}"
        recs = _page_img_to_strip_records(
            bgr,
            "modern_typewriter_print",
            hand_id,
            f"Typewriter FullPage {'ALLCAPS' if all_caps else 'Mixed'} {ribbon} #{pid}",
            max_strips=14,
            century=19.3,
            **kw,
        )
        records.extend(recs)
    return records


def _load_arrow_lines(arrow_path: Path, max_n: int = 240, seed: int = 42) -> list[tuple[np.ndarray, str]]:
    if not arrow_path.exists():
        return []
    with pa.memory_map(str(arrow_path), "r") as src:
        tbl = ipc.open_file(src).read_all()
    col = tbl["lines"]
    idxs = list(range(len(tbl)))
    random.Random(seed).shuffle(idxs)
    out = []
    for i in idxs:
        row = col[i].as_py()
        if not isinstance(row, dict) or not row.get("im"):
            continue
        im = cv2.imdecode(np.frombuffer(row["im"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is not None and im.shape[0] >= 16 and im.shape[1] >= 70:
            out.append((im, str(row.get("text") or "line")))
            if len(out) >= max_n:
                break
    return out


def _load_catmus_modern_train(data_root: Path, max_n: int = 320, seed: int = 62001) -> list[tuple[np.ndarray, str]]:
    pqs = sorted((data_root / "corpora_htr/em_catmus_modern_multilang/catmus_modern_19_20c/train").glob("*.parquet"))
    rng = random.Random(seed)
    out: list[tuple[np.ndarray, str]] = []
    for pq_p in pqs:
        is_eng = "L_eng_" in pq_p.name
        cap = 45 if is_eng else 18
        try:
            tb = pq.read_table(pq_p)
            img_col = "im" if "im" in tb.column_names else "image"
            idxs = list(range(tb.num_rows))
            rng.shuffle(idxs)
            for i in idxs[:cap]:
                im_d = tb[img_col][i].as_py()
                b = im_d["bytes"] if isinstance(im_d, dict) else im_d
                bgr = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(b)).convert("RGB")), cv2.COLOR_RGB2BGR)
                if bgr is not None and bgr.shape[0] >= 16 and bgr.shape[1] >= 64:
                    out.append((bgr, "line"))
                    if len(out) >= max_n:
                        return out
        except Exception:
            continue
    return out


def prepare_v5b_dataset(data_root: Path, v3_pkl: Path, out_pkl: Path) -> Path:
    if not v3_pkl.exists():
        raise FileNotFoundError(f"Missing base v3 pickle: {v3_pkl}")
    payload = pickle.loads(v3_pkl.read_bytes())
    old_routes: list[str] = list(payload["routes"])
    old_scripts: list[str] = list(payload["scripts"])
    old_regions: list[str] = list(payload["regions"])

    route_to_idx = {r: i for i, r in enumerate(ROUTE_NAMES)}
    script_to_idx = {s: i for i, s in enumerate(SCRIPT_FAMILIES)}
    region_to_idx = {g: i for i, g in enumerate(REGION_CLASSES)}
    kw = {"route_to_idx": route_to_idx, "script_to_idx": script_to_idx, "region_to_idx": region_to_idx}

    records: list[dict[str, Any]] = []
    for r in payload["records"]:
        rname = old_routes[int(r["route_idx"])]
        sname = old_scripts[int(r["script_idx"])]
        gname = old_regions[int(r["region_idx"])]
        if rname in route_to_idx and sname in script_to_idx and gname in region_to_idx:
            nr = dict(r)
            nr["route_idx"] = route_to_idx[rname]
            nr["script_idx"] = script_to_idx[sname]
            nr["region_idx"] = region_to_idx[gname]
            records.append(nr)
    base_n = len(records)
    added: Counter[str] = Counter()
    rng = random.Random(62002)

    # 1. FULL-PAGE `modern_typewriter_print` (36 pages -> ~460 exact-parity strips!)
    tw_recs = _render_fullpage_typewriter_records(kw, n_pages=36)
    records.extend(tw_recs)
    added["modern_typewriter_print:fullpage"] += len(tw_recs)

    # 2. FULL-PAGE `modern_cursive_19_20c` (12 pages: violet aniline, pencil, blue ballpoint, slight uphill tilt!)
    cm_lines = _load_catmus_modern_train(data_root, max_n=320)
    styles = ["violet_aniline", "soft_graphite_pencil", "blue_ballpoint", "violet_aniline"]
    if len(cm_lines) >= 24:
        for pi in range(12):
            pick = rng.sample(cm_lines, 20)
            pg = synthesize_high_density_page(
                pick,
                verso_lines=None,
                width=1450,
                height=1950,
                columns=1,
                target_line_height=54,
                line_pitch_ratio=1.18,
                bleedthrough_opacity=(0.0, 0.0),
                paper_ruling="plain" if pi % 3 != 0 else "lined_notebook",
                line_alignment="freeform",
                seed=62100 + pi * 17,
            )
            img = pg.image_bgr
            if pi % 4 != 3:
                img, _ = apply_aniline_ink_and_pencil_style(img, mode=styles[pi % len(styles)], strength=0.82, seed=62200 + pi)
            if pi % 3 == 1:
                # Slight full-page uphill writing tilt (+4..7 deg)
                h, w = img.shape[:2]
                bg_c = tuple(int(np.percentile(img[:, :, c], 88)) for c in range(3))
                M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(3.5, 6.8), 1.0)
                img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=bg_c)
            recs = _page_img_to_strip_records(img, "modern_cursive_19_20c", f"v5b_mod_fp_{pi:02d}", f"Modern Cursive FP #{pi}", max_strips=14, century=19.2, **kw)
            records.extend(recs)
            added["modern_cursive_19_20c:fullpage_v2"] += len(recs)

    # 3. FULL-PAGE `coptic_codex` mounted brown papyri -> Stage-0 isolated -> strips! (10 pages)
    copt_lines = _load_arrow_lines(data_root / "ft_coptic_commercial_v1/coptic_comm_train.arrow", max_n=220, seed=62301)
    if len(copt_lines) >= 20:
        for pi in range(10):
            pick = rng.sample(copt_lines, rng.randint(8, 14))
            pg = synthesize_high_density_page(
                pick,
                verso_lines=None,
                width=960,
                height=860,
                columns=1,
                bleedthrough_opacity=(0.0, 0.0),
                paper_ruling="plain",
                line_alignment="freeform",
                seed=62300 + pi * 19,
            )
            comp, _ = compose_mounted_papyrus_with_decoy_tag(pg.image_bgr, canvas_size=(1440, 1080), seed=62400 + pi * 23)
            iso, _ = isolate_mounted_papyrus_and_mask_tags(comp)
            recs = _page_img_to_strip_records(iso, "coptic_codex", f"v5b_copt_pap_{pi:02d}", f"Coptic Mounted Papyrus #{pi}", max_strips=14, century=7.5, **kw)
            records.extend(recs)
            added["coptic_codex:fullpage_stage0_pap"] += len(recs)

    # 4. FULL-PAGE `german_kurrent` (10 pages: cramped Kurrent+Antiqua & postal cancellation postcards!)
    kur_lines = _load_arrow_lines(data_root / "ft_german_kurrent_v2/swiss19c.arrow", max_n=120, seed=62501)
    kur_lines += _load_arrow_lines(data_root / "ft_german_kurrent_v2/dresden.arrow", max_n=120, seed=62502)
    ant_lines = _load_arrow_lines(data_root / "ft_western_em_v3/bullinger_16c_la.arrow", max_n=50, seed=62503)
    if len(kur_lines) >= 40:
        for pi in range(10):
            pick = rng.sample(kur_lines, 24)
            if ant_lines and pi % 2 == 0:
                pick = pick[:19] + rng.sample(ant_lines, 5)
                rng.shuffle(pick)
            pg = synthesize_high_density_page(
                pick,
                verso_lines=None,
                width=1280,
                height=1640,
                columns=1,
                target_line_height=48,
                line_pitch_ratio=0.80 if pi < 5 else 1.12,
                bleedthrough_opacity=(0.10, 0.20),
                paper_ruling="plain",
                line_alignment="freeform",
                seed=62600 + pi * 13,
            )
            img = pg.image_bgr
            if pi >= 5:
                img, _ = apply_postal_cancellation_and_stamp(img, seed=62700 + pi)
            recs = _page_img_to_strip_records(img, "german_kurrent", f"v5b_kur_fp_{pi:02d}", f"Kurrent FullPage #{pi}", max_strips=14, century=18.3, **kw)
            records.extend(recs)
            added["german_kurrent:fullpage_cramped_postal"] += len(recs)

    print(f"[Router v5b Prep] Base v3={base_n} | Added={len(records) - base_n} | Total={len(records)}", flush=True)
    for k, v in sorted(added.items()):
        print(f"    {k:44s}: +{v:4d} strips", flush=True)
    rc = Counter(ROUTE_NAMES[r["route_idx"]] for r in records)
    for rn in ("modern_typewriter_print", "modern_cursive_19_20c", "coptic_codex", "german_kurrent"):
        print(f"    [total] {rn:26s}: {rc.get(rn, 0):4d} strips", flush=True)

    with out_pkl.open("wb") as fh:
        pickle.dump(
            {"routes": list(ROUTE_NAMES), "scripts": list(SCRIPT_FAMILIES), "regions": list(REGION_CLASSES), "records": records},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"[Router v5b Prep] Saved {out_pkl} ({out_pkl.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_pkl


def evaluate_round1_8_stress(cnn: PaleographicCnnRouter, data_root: Path) -> dict[str, Any]:
    """Evaluate Router v5b on the real Round 1-8 ÖNB + WBR gallery WITH Stage-0 papyrus isolation (prod parity!)."""
    cases = [
        ("onb_1321BF2E_allcaps_tw", "1321BF2E", "modern_typewriter_print", "latin"),
        ("onb_131D09F1_muller_tw", "131D09F1", "modern_typewriter_print", "latin"),
        ("wbr_4912421_violet_en", "4912421", "modern_cursive_19_20c", "latin"),
        ("onb_13219A12_pencil_uphill", "13219A12", "modern_cursive_19_20c", "latin"),
        ("onb_13254892_rosenbaum_kur", "13254892", "german_kurrent", "latin"),
        ("onb_131BC783_coptic_pap", "131BC783", "coptic_codex", "coptic"),
        ("onb_1322C052_coptic_pap", "1322C052", "coptic_codex", "coptic"),
        ("onb_131AA948_arabic_pap", "131AA948", "arabic_documentary", "arabic"),
    ]
    rows = []
    ok1 = ok2 = ok_sc = 0
    for cid, stem, exp_r, exp_s in cases:
        hits = [h for h in (data_root / "scans").glob(f"onb_*/**/*{stem}*.jpg") if not h.name.startswith("prep_")]
        if not hits:
            continue
        im = cv2.imread(str(sorted(hits)[0]))
        if im is None:
            continue
        # Match production Stage-0 papyrus isolation before visual routing!
        iso, pmeta = isolate_mounted_papyrus_and_mask_tags(im)
        img_in = iso if pmeta.get("applied") else im
        res = cnn.route_image(img_in, max_strips=12)
        pred_r = res.get("recommended_route") or ""
        top2 = [(x["route"] if isinstance(x, dict) else x[0]) for x in (res.get("top_routes") or [])[:2]]
        pred_s = res.get("primary_script") or ""
        h1 = pred_r == exp_r
        h2 = exp_r in top2
        hs = pred_s == exp_s
        ok1 += int(h1)
        ok2 += int(h2)
        ok_sc += int(hs)
        rows.append({"id": cid, "expected": exp_r, "pred": pred_r, "conf": round(float(res.get("confidence", 0.0)), 3), "top2": top2, "hit1": h1, "hit2": h2, "hit_script": hs})
    n = max(1, len(rows))
    return {"n": len(rows), "ok1": ok1, "ok2": ok2, "ok_script": ok_sc, "top1_acc": round(ok1 / n, 4), "top2_acc": round(ok2 / n, 4), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--wsl-threads", type=int, default=4)
    args = ap.parse_args()
    if args.all:
        args.prep = args.train = args.eval = True

    data_root = ROOT / "data"
    model_dir = default_router_model_dir(data_root)
    v3_pkl = model_dir / "cnn_train_strips_v3.pkl"
    v5b_pkl = model_dir / "cnn_train_strips_v5b.pkl"
    v2_eval_mf = data_root / "eval/router_v2_new_routes_eval.json"

    if args.prep:
        prepare_v5b_dataset(data_root, v3_pkl, v5b_pkl)

    if args.train:
        wsl_script = windows_to_wsl_path(ROOT / "scripts/wsl_train_cnn_router.py")
        wsl_pkl = windows_to_wsl_path(v5b_pkl)
        wsl_out = windows_to_wsl_path(model_dir)
        cmd = (
            f"OMP_NUM_THREADS={args.wsl_threads} ~/kraken-venv/bin/python '{wsl_script}' "
            f"--data-pkl '{wsl_pkl}' --out-dir '{wsl_out}' "
            f"--name script_router_cnn_v5b --epochs {args.epochs} --threads {args.wsl_threads}"
        )
        print(f"[Router v5b Train] Running MobileNetV3-Small on CPU ({args.epochs} epochs, {args.wsl_threads} threads)...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)
        print(f"[Router v5b Train] Finished in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.eval:
        cnn_v5b = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v5b", intra_threads=4)
        cnn_v3 = PaleographicCnnRouter.load(model_dir, "script_router_cnn_v3", intra_threads=4)
        tsorter = TextLanguageSorter.load(model_dir / "text_sorter_v1.json")

        orig_rep = evaluate_heldout(cnn_v5b, tsorter, data_root, enable_tiebreaker=False)
        v2_new_rep = evaluate_new_routes(cnn_v5b, v2_eval_mf)
        fraktur_rep = evaluate_fraktur_heldout(cnn_v5b, data_root)
        wild12_v3 = evaluate_wild_suite(cnn_v3, data_root)
        wild12_v5b = evaluate_wild_suite(cnn_v5b, data_root)
        w3_v3 = evaluate_wave3_suite(cnn_v3, data_root)
        w3_v5b = evaluate_wave3_suite(cnn_v5b, data_root)
        r18_v3 = evaluate_round1_8_stress(cnn_v3, data_root)
        r18_v5b = evaluate_round1_8_stress(cnn_v5b, data_root)

        out_fp = data_root / "eval/script_router_cnn_eval_v5b.json"
        out_fp.write_text(
            json.dumps(
                {
                    "original_18_routes": orig_rep,
                    "v2_6_routes": v2_new_rep,
                    "v3_fraktur_heldout": fraktur_rep,
                    "wild_w1_w2_v3": wild12_v3,
                    "wild_w1_w2_v5b": wild12_v5b,
                    "wild_w3_v3": w3_v3,
                    "wild_w3_v5b": w3_v5b,
                    "round1_8_stress_v3": r18_v3,
                    "round1_8_stress_v5b": r18_v5b,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("\n=== SCRIPT ROUTER CNN V5B (FULL-PAGE PARITY, 26 ROUTES) SCORECARD ===", flush=True)
        print(f"  1. Original 18-route (N={orig_rep['n_eval_folios']}): Top-1={orig_rep['overall_route_top1_acc']*100:.1f}% | Top-2={orig_rep['overall_route_top2_acc']*100:.1f}% | Script={orig_rep['overall_script_acc']*100:.1f}%")
        print(f"  2. v2 6-route (N={v2_new_rep['n_new_eval']}): Top-1={v2_new_rep['new_routes_top1_acc']*100:.1f}% | Top-2={v2_new_rep['new_routes_top2_acc']*100:.1f}%")
        print(f"  3. Fraktur held-out (N={fraktur_rep['n']}): {fraktur_rep['ok1']}/{fraktur_rep['n']} ({fraktur_rep['top1_acc']*100:.1f}%)")
        print(f"  4. Wild W1+W2+AU (N={wild12_v5b['n']}): v3={wild12_v3['ok1']}/{wild12_v3['n']} -> v5b={wild12_v5b['ok1']}/{wild12_v5b['n']} ({wild12_v5b['top1_acc']*100:.1f}%)")
        print(f"  5. Wild W3 (N={w3_v5b['n']}): v3={w3_v3['ok1']}/{w3_v3['n']} -> v5b={w3_v5b['ok1']}/{w3_v5b['n']} ({w3_v5b['top1_acc']*100:.1f}%)")
        print(f"  6. Round 1-8 Real ÖNB/WBR Stress w/ Stage-0 (N={r18_v5b['n']}): v3={r18_v3['ok1']}/{r18_v3['n']} -> v5b={r18_v5b['ok1']}/{r18_v5b['n']} (Top-2={r18_v5b['ok2']}/{r18_v5b['n']}, Script={r18_v5b['ok_script']}/{r18_v5b['n']})")
        print("\n  Round 1-8 Stress Flips (v3 -> v5b):")
        for r3, r5 in zip(r18_v3["rows"], r18_v5b["rows"]):
            m3 = "OK" if r3["hit1"] else "MISS"
            m5 = "OK" if r5["hit1"] else ("TOP2" if r5["hit2"] else "MISS")
            print(f"    {r5['id']:28s} exp={r5['expected']:23s} | v3={r3['pred']:22s} ({m3:4s}) -> v5b={r5['pred']:23s} ({r5['conf']:.2f}, {m5}) top2={r5['top2']}")
        print(f"\n  Saved Router v5b scorecard -> {out_fp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
