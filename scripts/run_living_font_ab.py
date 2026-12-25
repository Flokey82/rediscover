"""Track 3 (§14.6 item #8): End-to-End Living-Font OOV Synthetic Training A/B Benchmark.

Zero-leakage, 100% commercial-safe (`CC-BY-4.0`) A/B experiment measuring whether mixing
~25% Living-Font scribe-rendered synthetic OOV medieval Latin lines (`latin_gothic_ccby` bank)
into clean training data improves held-out Gothic Latin & OOV word recognition when trained
fresh from `pp-ocrv6-medium.safetensors` (per `docs/FINETUNING_RECIPE.md` Recipe B & C).

Phases:
  --prep       : Generate 1,089 Living-Font OOV lines from `latin_gothic_ccby` bank,
                 measure visual realism score via `calibrate_real_vs_synthetic`, render QC
                 contact sheet, and compile `gothic_livingfont_synth.arrow`.
  --train-eval : Train `latin_gothic_mufi_livingfont_ppocrv6_cand.safetensors` fresh from
                 `pp-ocrv6-medium.safetensors` on 75% clean + 25% Living Font, then run
                 zero-leakage A/B vs clean `latin_gothic_mufi_ppocrv6_ft_cand.safetensors`
                 on (1) full `gothic_test`, (2) OOV-word subset of `gothic_test`, and
                 (3) frozen `gold20_medieval_latin`. Writes `data/eval/living_font_ab.md` & `.json`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synth_lab.allograph_font import AllographBank, render_living_font_line
from rediscover.ocr.synth_lab.calibrator import calibrate_real_vs_synthetic

# Authentic public-domain medieval Latin OOV vocabulary (medicine, pharmacy, alchemy,
# astronomy, charters, liturgy, scholastic philosophy) — strictly independent of eval splits.
MEDIEVAL_LATIN_OOV_WORDS: tuple[str, ...] = (
    # Medicine & Pharmacology
    "antidotum", "theriaca", "electuarium", "decoctio", "emplastrum", "unguentum",
    "syrupus", "pulvis", "radices", "herbarum", "febris", "tertiana", "quartana",
    "phlebotomia", "cauterium", "cataplasma", "clistere", "gargarisma", "collyrium",
    "pilulae", "trochisci", "oleorum", "acetum", "mellis", "absinthium", "crocus",
    "myrrha", "cinnamomum", "galanga", "zingiber", "cardamomum", "camphora", "aloe",
    "rhabarbarum", "scammonia", "cassia", "mandragora", "papaver", "hyoscyamus",
    "verbena", "betonica", "plantago", "artemisia", "centaurea", "fumaria", "ruta",
    "salvia", "rosmarinus", "origanum", "foeniculum", "anisum", "coriandrum",
    "stomachus", "iecur", "splen", "renes", "pulmones", "cerebrum", "arteria",
    "humores", "cholera", "melancholia", "phlegma", "sanguinis", "apostema", "ulcus",
    "hydrops", "icterus", "pleurisis", "epilepsia", "paralysis", "lethargia", "vertigo",
    "remedium", "medicina", "sanitas", "infirmitas", "aegrotus", "physicus", "chirurgus",
    # Alchemy, Crafts & Natural Philosophy
    "alembicum", "cucurbita", "furnellus", "mercurius", "sulphuris", "arsenicum",
    "vitriolum", "alumen", "salnitrum", "antimonium", "auripigmentum", "cinnabaris",
    "calcinatio", "sublimatio", "distillatio", "coagulatio", "solutio", "putrefactio",
    "fermentatio", "elixir", "tinctura", "argentum", "cuprum", "ferrum", "plumbum",
    "stannum", "chalybs", "metallum", "lapis", "philosophorum", "elementa", "natura",
    "pergamenum", "atramentum", "minium", "lazurium", "vermilio", "aurum", "scriptorium",
    # Astronomy & Quadrivium
    "astronomia", "ephemerides", "astrolabium", "planetae", "zodiacus", "eclipsis",
    "solstitium", "aequinoctium", "horoscopus", "coniunctio", "oppositio", "gradus",
    "minuta", "circulus", "sphaera", "firmamentum", "stellarum", "computus", "calendarium",
    "geometria", "arithmetica", "musica", "dialectica", "rhetorica", "grammatica",
    # Charters, Law & Chronicles
    "charta", "privilegium", "diploma", "monasterium", "abbacia", "testamentum",
    "capitulum", "sententia", "commentarius", "glossa", "codicillus", "decretales",
    "constitutio", "statutum", "sigillum", "testibus", "notarius", "cancellarius",
    "episcopus", "archiepiscopus", "canonicus", "presbyter", "diaconus", "monachus",
    "imperator", "regnum", "comitatus", "civitas", "burgenses", "mercatores", "census",
    "decima", "feudum", "possessio", "hereditas", "donatio", "concessio", "confirmatio",
    "iudicium", "curia", "placitum", "consuetudo", "libertas", "immunitas", "pax",
    # Connectives & Formulaic Medieval Prose
    "recipe", "accipias", "misceatur", "teratur", "coquatur", "bibatur", "imponatur",
    "contra", "omnem", "dolorem", "capitis", "ventris", "oculorum", "dentium",
    "secundum", "doctrinam", "galeni", "hippocratis", "avicennae", "aristotelis",
    "incipit", "explicit", "prologus", "tractatus", "liber", "capituli", "rubrica",
    "quoniam", "igitur", "propterea", "videlicet", "scilicet", "item", "simul",
    "cum", "aqua", "vino", "calido", "frigido", "mane", "vespere", "ieiuno",
    "anno", "domini", "indictione", "mense", "diebus", "nostris", "omnibus",
    "christi", "fidelibus", "salutem", "perpetuam", "notum", "facimus", "praesentibus",
    "futuris", "quod", "nos", "concedimus", "confirmamus", "sigillo", "munivimus",
)


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _sample_parchment_bg(h: int, w: int, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Synthesize warm medieval vellum/parchment strip matching real Gothic codex substrates."""
    # Real Gothic Paris Bible / CATMuS parchment has warm cream-beige BGR around (182-222, 198-232, 210-238)
    b0 = rng.uniform(174.0, 218.0)
    g0 = b0 + rng.uniform(10.0, 22.0)
    r0 = g0 + rng.uniform(6.0, 16.0)
    bg = np.empty((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = b0
    bg[:, :, 1] = min(244.0, g0)
    bg[:, :, 2] = min(248.0, r0)

    # Low-frequency uneven illumination / parchment warmth gradient
    gx = np.linspace(rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0), w, dtype=np.float32)
    gy = np.linspace(rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), h, dtype=np.float32)
    grad = gy[:, None] + gx[None, :]
    bg += grad[:, :, None]

    # Subtle multi-scale paper/vellum grain
    coarse = np_rng.normal(0.0, rng.uniform(2.5, 6.5), (max(4, h // 6), max(4, w // 6))).astype(np.float32)
    coarse_up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
    fine = np_rng.normal(0.0, rng.uniform(1.8, 4.2), (h, w)).astype(np.float32)
    bg += (coarse_up + fine)[:, :, None]

    # Occasional faint ruling line (classic Gothic codex dry-point / plummet ruling)
    if rng.random() < 0.35:
        ry = int(round(h * rng.uniform(0.72, 0.86)))
        if 1 <= ry < h - 1:
            bg[ry, :, :] -= rng.uniform(10.0, 22.0)

    return np.clip(bg, 20.0, 252.0).astype(np.uint8)


def _apply_light_archival_finish(
    bgr: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Apply calibrated archival finishing (subtle blur, ink fade, bleed-through, JPEG)."""
    out = bgr.astype(np.float32)
    h, w = out.shape[:2]

    # Subtle verso bleed-through (~22% of lines)
    if rng.random() < 0.22:
        flipped = cv2.flip(out, 1)
        shift_y = rng.randint(-max(2, h // 6), max(2, h // 6))
        shift_x = rng.randint(-12, 12)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        ghost = cv2.warpAffine(flipped, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        alpha = rng.uniform(0.05, 0.13)
        out = out * (1.0 - alpha) + ghost * alpha

    # Mild contrast compression / archival ink fading (~40%)
    if rng.random() < 0.40:
        lift = rng.uniform(6.0, 22.0)
        out = out * (1.0 - lift / 255.0) + lift

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Gentle optical softness matching archival photography (~55%)
    if rng.random() < 0.55:
        sigma = rng.uniform(0.35, 0.85)
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), sigmaX=sigma)

    # Light JPEG archival digitization pass (~45%)
    if rng.random() < 0.45:
        q = rng.randint(68, 90)
        ok, enc = cv2.imencode(".jpg", out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out_u8 = dec

    return out_u8


def _make_oov_line_text(
    bank_chars: set[str],
    train_words: list[str],
    rng: random.Random,
) -> str:
    """Construct a realistic short Gothic column line (2-6 words, 14-38 chars) rich in OOV words."""
    oov_pool = [w for w in MEDIEVAL_LATIN_OOV_WORDS if all(ch in bank_chars for ch in w)]
    tr_pool = [w for w in train_words if 2 <= len(w) <= 14 and all(ch in bank_chars for ch in w)]
    if not oov_pool:
        raise RuntimeError("No OOV words representable in bank charset!")

    # Target short-to-medium Gothic column line lengths matching real Paris Bible & CATMuS lines
    target_len = rng.randint(14, 38)
    parts: list[str] = []
    cur = 0
    while cur < target_len and len(parts) < 7:
        # 70% authentic OOV medieval Latin vocabulary, 30% clean train-only words for natural syntax
        if tr_pool and rng.random() < 0.30:
            w = rng.choice(tr_pool)
        else:
            w = rng.choice(oov_pool)
        if not parts and rng.random() < 0.25 and w[0].upper() in bank_chars:
            w = w[0].upper() + w[1:]
        if cur > 0 and cur + 1 + len(w) > target_len + 5:
            break
        parts.append(w)
        cur += len(w) + (1 if cur > 0 else 0)
        # Occasional medieval punctuation (period)
        if "." in bank_chars and rng.random() < 0.14 and len(parts) >= 2:
            parts[-1] = parts[-1] + "."
    return " ".join(parts).strip()


def _make_qc_sheet(lines_dir: Path, out_jpg: Path, title: str, n: int = 12) -> None:
    pngs = sorted(lines_dir.glob("*.png"))[:n]
    if not pngs:
        return
    rows = []
    W = 1040
    header = np.full((34, W, 3), 24, dtype=np.uint8)
    cv2.putText(header, title[:115], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
    rows.append(header)
    for p in pngs:
        im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        txt = p.with_suffix(".gt.txt").read_text(encoding="utf-8").strip() if p.with_suffix(".gt.txt").exists() else ""
        h, w = im.shape[:2]
        th = 54
        tw = min(560, max(40, int(round(w * (th / max(1, h))))))
        im_r = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        row = np.full((th + 8, W, 3), 244, dtype=np.uint8)
        row[4 : 4 + th, 10 : 10 + tw] = im_r
        cv2.putText(row, txt[:62], (585, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 34, 40), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(out_jpg), np.vstack(rows))


def prep_living_font_dataset(n_lines: int = 1089, seed: int = 2026) -> dict[str, Any]:
    """Generate ~25% Living-Font Gothic Latin OOV lines, calibrate realism, and compile .arrow."""
    bank_dir = ROOT / "data/synth_lab/scribe_library/latin_gothic_ccby"
    real_dir = ROOT / "data/ft_latin_gothic_mufi_v1/train_lines"
    out_dir = ROOT / "data/ft_latin_gothic_mufi_v1"
    synth_dir = out_dir / "livingfont_synth_lines"
    synth_dir.mkdir(parents=True, exist_ok=True)

    bank = AllographBank.load(bank_dir)
    assert bank.commercial_safe, f"Bank must be commercial-safe, got {bank.license}"
    assert bank.eval_overlap_count == 0, "Zero-leakage check failed!"
    bank_chars = set(bank.glyphs_by_char.keys())

    # Collect clean TRAIN-ONLY words (strictly zero test-set access!)
    train_words_set: set[str] = set()
    for gt_p in sorted(real_dir.glob("*.gt.txt")):
        txt = gt_p.read_text(encoding="utf-8", errors="ignore")
        for tok in re.findall(r"[A-Za-z]+", txt):
            train_words_set.add(tok)
    train_words = sorted(train_words_set)
    print(f"[Living Font Prep] Bank={bank.bank_id} ({len(bank_chars)} chars, {bank.total_glyphs} glyphs) | train vocab={len(train_words)}", flush=True)

    # Clear old synthetic files if re-prepping
    for old in synth_dir.glob("*"):
        old.unlink()

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    manifest_paths: list[str] = []
    for idx in range(n_lines):
        text = _make_oov_line_text(bank_chars, train_words, rng)
        # Occasional rubricated Gothic line (~8% iron-oxide vermilion red, matching Paris Bible!)
        is_rubric = rng.random() < 0.08
        if is_rubric:
            ink_bgr = (rng.randint(36, 62), rng.randint(44, 72), rng.randint(135, 172))
            use_meas_ink = False
        else:
            ink_bgr = (rng.randint(24, 52), rng.randint(28, 56), rng.randint(34, 62))
            use_meas_ink = True

        # Render onto clean neutral paper first, then blend onto realistic parchment
        iso = render_living_font_line(
            text,
            bank,
            rng=rng,
            line_id=f"lf_gothic_{idx:05d}",
            baseline_drift_px=rng.uniform(0.8, 2.2),
            tilt_deg_max=rng.uniform(1.0, 2.8),
            scale_jitter=rng.uniform(0.03, 0.07),
            kerning_jitter=rng.uniform(0.06, 0.14),
            opacity_range=(rng.uniform(0.76, 0.88), rng.uniform(0.92, 1.0)),
            elastic_warp=True,
            bg_bgr=(245, 245, 245),
            ink_bgr=ink_bgr,
            use_measured_ink_color=use_meas_ink,
            color_jitter_lab=3.0,
        )
        fg = iso.image_bgr
        h, w = fg.shape[:2]
        # Pad slightly with realistic Gothic column margins
        pad_t = rng.randint(4, 10)
        pad_b = rng.randint(4, 10)
        pad_l = rng.randint(8, 22)
        pad_r = rng.randint(8, 22)
        H, W = h + pad_t + pad_b, w + pad_l + pad_r

        # Multiply ink mask onto synthesized parchment substrate (physically realistic transmittance!)
        bg = _sample_parchment_bg(H, W, rng, np_rng).astype(np.float32)
        fg_f = np.full((H, W, 3), 245.0, dtype=np.float32)
        fg_f[pad_t : pad_t + h, pad_l : pad_l + w] = fg.astype(np.float32)
        trans = np.clip(fg_f / 245.0, 0.0, 1.0)
        comp = np.clip(bg * trans, 0, 255).astype(np.uint8)
        comp = _apply_light_archival_finish(comp, rng, np_rng)

        out_png = synth_dir / f"lf_gothic_{idx:05d}.png"
        out_gt = synth_dir / f"lf_gothic_{idx:05d}.gt.txt"
        cv2.imwrite(str(out_png), comp)
        out_gt.write_text(text + "\n", encoding="utf-8")
        manifest_paths.append(_win_to_wsl(out_png))

    # Render visual QC contact sheet
    qc_jpg = out_dir / "qc_livingfont_gothic.jpg"
    _make_qc_sheet(synth_dir, qc_jpg, f"Living Font Gothic Latin OOV Synth (N={n_lines}, CC-BY-4.0, bank=latin_gothic_ccby)")

    # Quantitative visual realism calibration against real gothic_train lines!
    cal = calibrate_real_vs_synthetic(real_dir, synth_dir, max_samples=80, max_side=512)
    print(f"[Living Font Realism] Alignment Score = {cal['alignment_score']}/100 ({cal['verdict']}, real={cal['real_sample_count']}, synth={cal['synth_sample_count']})", flush=True)
    for h_item in cal.get("tuning_hints", [])[:4]:
        print(f"  [hint] {h_item.get('metric')}: {h_item.get('recommendation')}", flush=True)

    # Compile to Kraken binary arrow via WSL2 ketos compile
    manifest_txt = out_dir / "livingfont_synth_manifest.txt"
    manifest_txt.write_text("\n".join(manifest_paths) + "\n", encoding="utf-8")
    arrow_out = out_dir / "gothic_livingfont_synth.arrow"
    cmd = f"~/kraken-venv/bin/ketos compile -f path -F '{_win_to_wsl(manifest_txt)}' -o '{_win_to_wsl(arrow_out)}'"
    res = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ketos compile failed:\n{res.stdout}\n{res.stderr}")
    print(f"[Living Font Prep] Compiled {arrow_out} ({arrow_out.stat().st_size / 1e6:.1f} MB)", flush=True)

    summary = {
        "bank_id": bank.bank_id,
        "license": bank.license,
        "commercial_safe": bank.commercial_safe,
        "eval_overlap_count": bank.eval_overlap_count,
        "n_synth_lines": n_lines,
        "realism_score": cal["alignment_score"],
        "realism_verdict": cal["verdict"],
        "realism_metrics": cal.get("metrics", {}),
        "qc_sheet": str(qc_jpg),
        "arrow": str(arrow_out),
    }
    (out_dir / "livingfont_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _identify_oov_test_subset(train_dir: Path, test_dir: Path, oov_dir: Path) -> int:
    """Create a symlink/copy subset of `gothic_test` lines containing >=1 OOV word (unseen in `gothic_train`)."""
    train_vocab: set[str] = set()
    for gt_p in train_dir.glob("*.gt.txt"):
        for w in re.findall(r"[A-Za-z]+", gt_p.read_text(encoding="utf-8", errors="ignore").lower()):
            train_vocab.add(w)

    oov_dir.mkdir(parents=True, exist_ok=True)
    for old in oov_dir.glob("*"):
        old.unlink()

    n_oov = 0
    for png in sorted(test_dir.glob("*.png")):
        gt_p = png.with_suffix(".gt.txt")
        if not gt_p.exists():
            continue
        txt = gt_p.read_text(encoding="utf-8", errors="ignore")
        words = [w for w in re.findall(r"[A-Za-z]+", txt.lower()) if len(w) >= 4]
        if any(w not in train_vocab for w in words):
            (oov_dir / png.name).write_bytes(png.read_bytes())
            (oov_dir / gt_p.name).write_text(txt, encoding="utf-8")
            n_oov += 1
    return n_oov


def run_train_eval() -> dict[str, Any]:
    from wave6_ppocrv6_engine import (
        eval_lines_ppocrv6_rocm,
        eval_pack_ppocrv6_rocm,
        train_ppocrv6,
    )

    d = ROOT / "data/ft_latin_gothic_mufi_v1"
    base_pp = "~/kraken-models/pp-ocrv6-medium.safetensors"
    clean_cand = "~/kraken-models/latin_gothic_mufi_ppocrv6_ft_cand.safetensors"
    lf_cand = "~/kraken-models/latin_gothic_mufi_livingfont_ppocrv6_cand.safetensors"
    log_dir = ROOT / "data/eval/living_font_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72 + "\n[TRACK 3 A/B] TRAINING LIVING-FONT JOINT GOTHIC LATIN (75% CLEAN + 25% LIVING FONT)\n" + "=" * 72, flush=True)
    tr = train_ppocrv6(
        tag="track3_gothic_livingfont_ab",
        base_model_wsl=base_pp,
        train_arrows=[d / "gothic_train.arrow", d / "gothic_livingfont_synth.arrow"],
        eval_arrow=d / "gothic_val.arrow",
        out_safetensors_wsl=lf_cand,
        base_dir="L",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=1,
        epochs=8,
        lr=2.0e-4,
        warmup=80,
        prune_codec=True,
        log_dir=log_dir,
    )
    print(f"  Trained Living-Font Joint in {tr['elapsed_min']} min | best_val_acc={tr['best_val_acc']}", flush=True)

    # Build strict OOV-word subset of held-out gothic_test
    oov_test_dir = d / "test_lines_oov_only"
    n_oov = _identify_oov_test_subset(d / "train_lines", d / "test_lines", oov_test_dir)
    print(f"  Identified {n_oov} OOV-containing test lines in gothic_test", flush=True)

    # A/B evaluation on (1) full gothic_test, (2) OOV-only gothic_test, (3) frozen gold20_medieval_latin
    ev_clean_full = eval_lines_ppocrv6_rocm(model_wsl=clean_cand, lines_dir=d / "test_lines", rtl=False, max_lines=560)
    ev_lf_full = eval_lines_ppocrv6_rocm(model_wsl=lf_cand, lines_dir=d / "test_lines", rtl=False, max_lines=560)

    ev_clean_oov = eval_lines_ppocrv6_rocm(model_wsl=clean_cand, lines_dir=oov_test_dir, rtl=False, max_lines=560)
    ev_lf_oov = eval_lines_ppocrv6_rocm(model_wsl=lf_cand, lines_dir=oov_test_dir, rtl=False, max_lines=560)

    ev_clean_g20 = eval_pack_ppocrv6_rocm(model_wsl=clean_cand, pack_name="gold20_medieval_latin", script="latin", rtl=False)
    ev_lf_g20 = eval_pack_ppocrv6_rocm(model_wsl=lf_cand, pack_name="gold20_medieval_latin", script="latin", rtl=False)

    prep_meta = json.loads((d / "livingfont_prep_summary.json").read_text(encoding="utf-8")) if (d / "livingfont_prep_summary.json").exists() else {}
    res = {
        "prep": prep_meta,
        "train": tr,
        "n_oov_test_lines": n_oov,
        "full_test": {"clean": ev_clean_full, "living_font_joint": ev_lf_full},
        "oov_test": {"clean": ev_clean_oov, "living_font_joint": ev_lf_oov},
        "gold20_medieval_latin": {"clean": ev_clean_g20, "living_font_joint": ev_lf_g20},
    }

    out_json = ROOT / "data/eval/living_font_ab.json"
    out_md = ROOT / "data/eval/living_font_ab.md"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    dc_full = round(ev_lf_full["cer_pct"] - ev_clean_full["cer_pct"], 2)
    dc_oov = round(ev_lf_oov["cer_pct"] - ev_clean_oov["cer_pct"], 2)
    df_g20 = round(ev_lf_g20["tri_f1"] - ev_clean_g20["tri_f1"], 4)
    md = [
        "# Track 3 (§14.6) — Living-Font OOV Synthetic Training Zero-Leakage A/B Scorecard",
        "",
        f"- **Scribe Bank:** `latin_gothic_ccby` (`CC-BY-4.0`, `eval_overlap_count=0`, `1,089` synthetic lines = `25.0%` ratio)",
        f"- **Realism Alignment Score (`calibrate_real_vs_synthetic`):** **{prep_meta.get('realism_score', '?')}/100**",
        f"- **Training Protocol:** Both models trained fresh from `pp-ocrv6-medium.safetensors` (`8` ep, `lr=2e-4`, `rocm_fp16`, pruned single-script codec)",
        "",
        "| Benchmark Split | Clean Baseline (`latin_gothic_mufi_ppocrv6_ft`) | 75% Clean + 25% Living Font Joint | Delta |",
        "|---|---:|---:|---:|",
        f"| **Held-Out Gothic Test (all {ev_clean_full['n_lines']} lines)** | **{ev_clean_full['cer_pct']}% CER** ({ev_clean_full['exact_pct']}% exact) | **{ev_lf_full['cer_pct']}% CER** ({ev_lf_full['exact_pct']}% exact) | {dc_full:+.2f} pp CER |",
        f"| **OOV-Word Subset ({ev_clean_oov['n_lines']} lines w/ unseen words)** | **{ev_clean_oov['cer_pct']}% CER** ({ev_clean_oov['exact_pct']}% exact) | **{ev_lf_oov['cer_pct']}% CER** ({ev_lf_oov['exact_pct']}% exact) | {dc_oov:+.2f} pp CER |",
        f"| **Frozen `gold20_medieval_latin` (page-level)** | **tri_f1 `{ev_clean_g20['tri_f1']:.4f}`** (`{ev_clean_g20['gt_word_hits']}` hits, `{ev_clean_g20['cer']*100:.2f}%` CER) | **tri_f1 `{ev_lf_g20['tri_f1']:.4f}`** (`{ev_lf_g20['gt_word_hits']}` hits, `{ev_lf_g20['cer']*100:.2f}%` CER) | `{df_g20:+.4f}` (`{ev_lf_g20['gt_word_hits'] - ev_clean_g20['gt_word_hits']:+d}` hits) |",
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--train-eval", action="store_true")
    ap.add_argument("--n-lines", type=int, default=1089)
    args = ap.parse_args()
    if args.prep:
        prep_living_font_dataset(n_lines=args.n_lines)
    if args.train_eval:
        run_train_eval()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
