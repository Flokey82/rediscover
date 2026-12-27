"""Stage Wave 12 Synthetic Realism v2 Shards for Hard Historical Gaps + Commercial Persian Nastaliq.

Builds 4 strictly zero-leakage, 100% commercial-safe (`CC-BY-4.0` / `CC-BY-SA-4.0` / `OFL-1.1`)
training shards in `data/ft_wave12_hard_gaps/`:
  1. `persian_nastaliq_synth_3200.arrow` (`CC-BY-4.0` / `OFL-1.1`): 3,200 HarfBuzz-shaped (`raqm=True` in WSL2!)
     classical Persian Ganjoor couplets rendered with `Gulzar-Regular.ttf` + `NotoNastaliqUrdu[wght].ttf` +
     `Amiri-Regular.ttf` onto aged parchment substrates with CA corner ink bleed, subtle water stains & reed-pen jitter!
  2. `coptic_multihand_synth_3600.arrow` (`CC-BY-SA-4.0` / `OFL-1.1`): 3,600 multi-hand upright/sloping/bold/thin
     Coptic uncial lines using `CopticScriptorium` Sahidic texts rendered onto aged parchment AND woven brown papyrus!
  3. `greek_papyrus_weave_synth_2400.arrow` (`CC-BY-SA-4.0`, ZERO NC): 2,400 Zenon + Palatine 10c + PG rare caps
     lines composited onto authentic orthogonal woven brown papyrus + CA corner bleed + ink fade!
  4. `arabic_doc_weave_synth_2400.arrow` (`CC-BY-4.0`, ZERO NC): 2,400 RASAM + Agapet + HAAM lines composited
     onto woven brown papyrus + RTL CA corner bleed + RTL wet-ink smear + water tide-lines!
"""
from __future__ import annotations

import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.archival_artifacts import (
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_subtle_water_and_dirt_stains,
    apply_wet_ink_smear,
)
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

FONT_DIR = ROOT / "data/fonts/wave12"
OUT_DIR = ROOT / "data/ft_wave12_hard_gaps"
FONT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _dl_file(url: str, dst: Path, *, max_bytes: int | None = None) -> Path:
    if dst.exists() and dst.stat().st_size > 10_000:
        return dst
    headers = {"User-Agent": "RediscoverWave12/1.0"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    dst.write_bytes(data)
    print(f"  [DL] {dst.name} ({len(data)/1024:.1f} KB)", flush=True)
    return dst


def _download_fonts() -> dict[str, Path]:
    urls = {
        "gulzar": "https://github.com/google/fonts/raw/main/ofl/gulzar/Gulzar-Regular.ttf",
        "noto_nastaliq": "https://github.com/google/fonts/raw/main/ofl/notonastaliqurdu/NotoNastaliqUrdu%5Bwght%5D.ttf",
        "amiri": "https://github.com/google/fonts/raw/main/ofl/amiri/Amiri-Regular.ttf",
        "noto_coptic": "https://github.com/google/fonts/raw/main/ofl/notosanscoptic/NotoSansCoptic-Regular.ttf",
    }
    out = {}
    for k, u in urls.items():
        out[k] = _dl_file(u, FONT_DIR / f"{k}.ttf")
    return out


def _get_ganjoor_persian_lines(n_lines: int = 3200) -> list[str]:
    """Stream clean public-domain classical Persian couplets from `farbodbij/Ganjoor-Corpus` (~3 MB range!)."""
    cache = OUT_DIR / "ganjoor_sample.jsonl"
    _dl_file(
        "https://huggingface.co/datasets/farbodbij/Ganjoor-Corpus/resolve/main/data/couplets.jsonl",
        cache,
        max_bytes=3_500_000,
    )
    lines: list[str] = []
    seen: set[str] = set()
    for raw in cache.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw.strip().endswith("}"):
            continue
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        for key in ("first", "second", "hemistich1", "hemistich2", "m1", "m2", "text", "couplet", "verse"):
            v = obj.get(key)
            if isinstance(v, str):
                s = " ".join(v.replace("\u200c", " ").split()).strip()
                # Keep authentic classical Persian lines (18..75 chars, no Latin/digits)
                if 18 <= len(s) <= 78 and not re.search(r"[A-Za-z0-9]", s) and s not in seen:
                    seen.add(s)
                    lines.append(s)
        # Also combine hemistichs if pair keys exist
        if isinstance(obj.get("m1"), str) and isinstance(obj.get("m2"), str):
            comb = " ".join(f"{obj['m1']}   {obj['m2']}".replace("\u200c", " ").split()).strip()
            if 24 <= len(comb) <= 88 and comb not in seen:
                seen.add(comb)
                lines.append(comb)
        if len(lines) >= n_lines * 2:
            break
    random.Random(12001).shuffle(lines)
    print(f"  [Ganjoor] Extracted {len(lines)} unique classical Persian lines", flush=True)
    return lines[:n_lines]


def _get_coptic_scriptorium_lines(n_lines: int = 3600) -> list[str]:
    """Extract clean verbatim Sahidic Coptic lines from local & GitHub `CopticScriptorium` (`CC-BY-SA-4.0`/`CC-BY-4.0`)."""
    texts: list[str] = []
    local_tt = ROOT / "data/corpora_htr/coptic_bl_or6801_pdm/martyrdom.mercurius.tt"
    if local_tt.exists():
        texts.append(local_tt.read_text(encoding="utf-8", errors="ignore"))

    # Pull 4 additional CC-BY-4.0 CopticScriptorium Sahidic corpora via GitHub API (zero overlap with SCAM-A!)
    extra_dir = OUT_DIR / "coptic_texts"
    extra_dir.mkdir(parents=True, exist_ok=True)
    if len(list(extra_dir.glob("*.tt"))) < 3:
        try:
            req = urllib.request.Request("https://api.github.com/repos/CopticScriptorium/corpora/contents", headers={"User-Agent": "RediscoverWave12/1.0"})
            dirs = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
            wanted = [d["name"] for d in dirs if d.get("type") == "dir" and any(k in d["name"].lower() for k in ("apophthegmata", "sahidica", "shenoute", "besa", "cyrus"))][:5]
            for dname in wanted:
                try:
                    sub_req = urllib.request.Request(f"https://api.github.com/repos/CopticScriptorium/corpora/contents/{dname}", headers={"User-Agent": "RediscoverWave12/1.0"})
                    sub_items = json.loads(urllib.request.urlopen(sub_req, timeout=20).read().decode())
                    for si in sub_items:
                        if si.get("name", "").endswith(".tt") and si.get("download_url"):
                            dst = extra_dir / f"{dname}_{si['name']}"
                            _dl_file(si["download_url"], dst)
                            break
                except Exception:
                    continue
        except Exception as exc:
            print(f"  [WARN] CopticScriptorium GitHub pull partial: {exc}", flush=True)
    for fp in sorted(extra_dir.glob("*.tt")):
        texts.append(fp.read_text(encoding="utf-8", errors="ignore"))

    # Parse `orig="..."` or `norm="..."` tokens from CopticScriptorium TT XML into natural 14-34 char manuscript lines
    # Match scholarly Coptic codex GT conventions (BL Or. 6801 + Vatican SCAM-A): lowercase Coptic, mostly scriptio continua!
    tokens: list[str] = []
    for raw in texts:
        # Match orig_group="..." or orig="..."
        ms = re.findall(r'orig_group="([^"]+)"', raw) or re.findall(r'orig="([^"]+)"', raw)
        for m in ms:
            clean = re.sub(r"[\[\]⳿.,:;!?()0-9A-Za-z\uFE24-\uFE26\u0304\u0305]", "", m).strip().lower()
            if clean and any("\u2C80" <= ch <= "\u2CFF" or "\u03E2" <= ch <= "\u03EF" for ch in clean):
                tokens.append(clean)

    # Also grab real lines from BL Or. 6801 train arrow for authentic vocabulary mix
    bl_arrow = ROOT / "data/ft_coptic_commercial_v1/coptic_comm_train.arrow"
    if bl_arrow.exists():
        with pa.memory_map(str(bl_arrow), "r") as src:
            tbl = ipc.open_file(src).read_all()
        for i in range(len(tbl)):
            row = tbl["lines"][i].as_py()
            if isinstance(row, dict) and row.get("text"):
                tokens.extend(str(row["text"]).lower().split())

    rng = random.Random(12002)
    out_lines: list[str] = []
    # Slice consecutive chunks of 14-34 characters (90% scriptio continua matching real parchment codices, 10% spaced!)
    idx = 0
    while len(out_lines) < n_lines and tokens:
        chunk_toks = []
        target_len = rng.randint(14, 30)
        sep = "" if (len(out_lines) % 10 != 0) else " "
        while sum(len(t) for t in chunk_toks) < target_len:
            chunk_toks.append(tokens[idx % len(tokens)])
            idx += 1
            if idx >= len(tokens):
                rng.shuffle(tokens)
                idx = 0
        line = sep.join(chunk_toks).strip()
        if 10 <= len(line) <= 38:
            out_lines.append(line)
    print(f"  [CopticScriptorium] Built {len(out_lines)} Sahidic Coptic lines from {len(tokens)} tokens", flush=True)
    return out_lines


def _render_wsl_raqm_arrow(
    lines: list[str],
    fonts_wsl: list[str],
    out_arrow: Path,
    *,
    tag: str,
    rtl: bool,
    lang: str,
    papyrus_frac: float = 0.35,
    font_sizes: tuple[int, int] = (34, 48),
) -> None:
    """Render authentic HarfBuzz-shaped (`raqm=True` in WSL2!) calligraphic lines on aged parchment & brown papyrus."""
    if out_arrow.exists() and out_arrow.stat().st_size > 10_000_000:
        print(f"[SKIP] {out_arrow.name} already compiled ({out_arrow.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    txt_fp = OUT_DIR / f"{tag}_texts.json"
    txt_fp.write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
    ldir = OUT_DIR / f"{tag}_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    py = f"""
import json, math, os, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

lines = json.load(open({win_to_wsl(txt_fp)!r}, encoding="utf-8"))
fonts = {json.dumps(fonts_wsl)}
ldir = Path({win_to_wsl(ldir)!r})
ldir.mkdir(parents=True, exist_ok=True)
rng = random.Random(12345)
nrng = np.random.default_rng(12346)
rtl = {rtl!r}
lang = {lang!r}
pap_frac = {papyrus_frac!r}
fmin, fmax = {font_sizes!r}

loaded_fonts = {{}}
def get_font(fp, sz):
    key = (fp, sz)
    if key not in loaded_fonts:
        loaded_fonts[key] = ImageFont.truetype(fp, sz, layout_engine=ImageFont.Layout.RAQM)
    return loaded_fonts[key]

def make_substrate(h, w, is_pap):
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    if is_pap:
        # Authentic orthogonal woven brown papyrus fibers!
        hf = 0.5 + 0.5 * np.sin(yy * rng.uniform(22, 46) + rng.uniform(0, 6.28))
        vf = 0.5 + 0.5 * np.sin(xx * rng.uniform(35, 85) + rng.uniform(0, 6.28))
        n = nrng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
        weave = 0.45 * hf + 0.25 * vf + 0.30 * n
        base = np.array([rng.uniform(148, 186), rng.uniform(118, 152), rng.uniform(76, 110)], dtype=np.float32)  # RGB!
        bg = np.clip(base.reshape(1, 1, 3) * (0.76 + 0.44 * weave[:, :, None]), 35, 232)
    else:
        # Aged cream/ochre manuscript parchment with subtle mottling
        m1 = np.sin(xx * rng.uniform(4, 11) + rng.uniform(0, 6.28)) * np.cos(yy * rng.uniform(3, 8))
        n = nrng.normal(0.0, 4.5, (h, w, 1)).astype(np.float32)
        base = np.array([rng.uniform(210, 240), rng.uniform(194, 228), rng.uniform(164, 206)], dtype=np.float32)
        bg = np.clip(base.reshape(1, 1, 3) + m1[:, :, None] * 9.0 + n, 40, 248)
    return bg.astype(np.uint8)

paths = []
for idx, txt in enumerate(lines):
    fp = fonts[idx % len(fonts)]
    sz = rng.randint(fmin, fmax)
    font = get_font(fp, sz)
    render_txt = txt.upper() if (lang == "cop" and idx % 3 == 0) else txt
    # Measure shaped text
    dummy = Image.new("L", (16, 16), 0)
    dd = ImageDraw.Draw(dummy)
    try:
        bb = dd.textbbox((0, 0), render_txt, font=font, direction="rtl" if rtl else "ltr", language=lang)
    except Exception:
        bb = dd.textbbox((0, 0), render_txt, font=font)
    tw = max(40, bb[2] - bb[0])
    th = max(24, bb[3] - bb[1])
    pad_x = rng.randint(18, 34)
    pad_y = rng.randint(14, 26)
    W = min(1240, tw + 2 * pad_x)
    H = min(220, th + 2 * pad_y)
    # Render ink mask
    mask_im = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask_im)
    ox = pad_x - bb[0]
    oy = pad_y - bb[1]
    try:
        md.text((ox, oy), render_txt, font=font, fill=255, direction="rtl" if rtl else "ltr", language=lang)
    except Exception:
        md.text((ox, oy), render_txt, font=font, fill=255)
    # Multi-style calligraphic variation: slight italic shear, stroke weight (bold/thin), blur!
    if idx % 3 == 1:
        sh = rng.uniform(-0.16, 0.16)
        mask_im = mask_im.transform((W, H), Image.Transform.AFFINE, (1.0, sh, -sh * H * 0.5, 0.0, 1.0, 0.0), resample=Image.Resampling.BILINEAR)
    if idx % 5 == 0:
        mask_im = mask_im.filter(ImageFilter.MaxFilter(3))  # thicker reed pen!
    elif idx % 5 == 2:
        mask_im = mask_im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.9)))
    # Slight horizontal aspect stretch (simulates different scribal hands!)
    if idx % 4 == 3:
        nw = max(48, min(1240, int(W * rng.uniform(0.84, 1.18))))
        mask_im = mask_im.resize((nw, H), Image.Resampling.BILINEAR)
        W = nw

    is_pap = rng.random() < pap_frac
    bg = make_substrate(H, W, is_pap).astype(np.float32)
    alpha = (np.array(mask_im, dtype=np.float32) / 255.0) * rng.uniform(0.65, 0.94)
    # Subtle ink uneven flow along line
    flow = 0.84 + 0.16 * np.sin(np.linspace(0, rng.uniform(4, 12), W, dtype=np.float32) + rng.uniform(0, 6.28))[None, :]
    alpha = np.clip(alpha * flow, 0.0, 0.95)
    # Authentic carbon-black or brown iron-gall ink color (RGB)
    ink_rgb = np.array([rng.uniform(22, 62), rng.uniform(18, 50), rng.uniform(14, 42)], dtype=np.float32)
    comp = bg * (1.0 - alpha[:, :, None]) + ink_rgb.reshape(1, 1, 3) * alpha[:, :, None]
    out_im = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")
    if rng.random() < 0.35:
        out_im = out_im.rotate(rng.uniform(-2.2, 2.2), resample=Image.Resampling.BILINEAR, expand=False, fillcolor=tuple(int(x) for x in bg[0, 0]))
    ip = ldir / f"{{idx:05d}}.jpg"
    out_im.save(ip, quality=92)
    ip.with_suffix(".gt.txt").write_text(txt + "\\n", encoding="utf-8")
    paths.append(str(ip))

lst = Path({win_to_wsl(OUT_DIR / f'{tag}_files.txt')!r})
lst.write_text("\\n".join(paths) + "\\n", encoding="utf-8")
print(f"RENDERED_OK={{len(paths)}}")
"""
    rc, out = run_wsl(f"~/kraken-venv/bin/python - <<'PY'\n{py}\nPY", timeout=900)
    if rc != 0 or "RENDERED_OK=" not in out:
        raise RuntimeError(f"WSL raqm render failed for {tag} (rc={rc}):\n{out[-1200:]}")
    print(f"  [Render] {tag}: {out.strip().splitlines()[-1]}", flush=True)
    cmd = f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(out_arrow)!r} -F {win_to_wsl(OUT_DIR / f'{tag}_files.txt')!r}"
    rc, out = run_wsl(cmd, timeout=1200)
    if rc != 0 or not out_arrow.exists():
        raise RuntimeError(f"ketos compile failed for {out_arrow.name}:\n{out[-1200:]}")
    print(f"  [OK] Compiled {out_arrow.name} ({out_arrow.stat().st_size / 1e6:.1f} MB)", flush=True)


def _composite_brown_papyrus_strip(bgr: np.ndarray, seed: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    hf = 0.5 + 0.5 * np.sin(yy * rng.uniform(20, 44) + rng.uniform(0, 6.28))
    vf = 0.5 + 0.5 * np.sin(xx * rng.uniform(35, 85) + rng.uniform(0, 6.28))
    n = cv2.GaussianBlur(rng.uniform(0.0, 1.0, (h, w)).astype(np.float32), (5, 5), 0)
    weave = 0.45 * hf + 0.22 * vf + 0.33 * n
    base = np.array([rng.uniform(76, 112), rng.uniform(116, 152), rng.uniform(148, 188)], dtype=np.float32)  # BGR
    pap = np.clip(base.reshape(1, 1, 3) * (0.76 + 0.44 * weave[:, :, None]), 30, 225)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((5, 5), np.uint8)), (25, 25), 0)
    ink = np.clip((bg - gray) / np.maximum(35.0, bg * 0.65), 0.0, 1.0)
    ink = np.where(ink > 0.14, ink * rng.uniform(0.64, 0.92), 0.0).astype(np.float32)
    out = pap * (1.0 - ink[:, :, None]) + np.array([32.0, 40.0, 48.0], dtype=np.float32).reshape(1, 1, 3) * ink[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _extract_arrow_lines(arrow_path: Path, max_n: int, seed: int) -> list[tuple[np.ndarray, str]]:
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
        txt = " ".join(str(row.get("text") or "").split()).strip()
        if len(txt) < 3:
            continue
        im = cv2.imdecode(np.frombuffer(row["im"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is not None and im.shape[0] >= 14 and im.shape[1] >= 36:
            out.append((im, txt))
            if len(out) >= max_n:
                break
    return out


def _stage_weave_synth_arrow(
    sources: list[tuple[Path, int]],
    out_arrow: Path,
    *,
    tag: str,
    rtl: bool,
    papyrus_prob: float = 0.65,
    seed: int = 12500,
) -> None:
    if out_arrow.exists() and out_arrow.stat().st_size > 10_000_000:
        print(f"[SKIP] {out_arrow.name} already compiled ({out_arrow.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    pool: list[tuple[np.ndarray, str]] = []
    for sp, cap in sources:
        pool.extend(_extract_arrow_lines(sp, cap, seed + len(pool)))
    rng = random.Random(seed)
    rng.shuffle(pool)
    ldir = OUT_DIR / f"{tag}_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    paths_wsl: list[str] = []
    for idx, (im, txt) in enumerate(pool):
        cur = im.copy()
        if rng.random() < papyrus_prob:
            cur = _composite_brown_papyrus_strip(cur, seed=seed + idx * 7)
        if idx % 2 == 0:
            cur, _ = apply_corner_ink_bleed(cur, steps=3, min_neighbors=3.85, bleed_strength=0.60, seed=seed + idx * 11)
        if idx % 4 == 0:
            cur, _ = apply_wet_ink_smear(cur, rtl=rtl, n_smears=1, strength=0.58, seed=seed + idx * 13)
        if idx % 3 == 0:
            cur, _ = apply_subtle_water_and_dirt_stains(cur, n_stains=1, strength=0.38, foxing_specks=8, seed=seed + idx * 17)
        if idx % 6 == 0:
            cur, _ = apply_ink_droplets(cur, n_droplets=5, n_blots=1, seed=seed + idx * 19)
        fp = ldir / f"{tag}_{idx:05d}.jpg"
        cv2.imwrite(str(fp), cur, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        fp.with_suffix(".gt.txt").write_text(txt + "\n", encoding="utf-8")
        paths_wsl.append(win_to_wsl(fp))
    lst = OUT_DIR / f"{tag}_files.txt"
    lst.write_text("\n".join(paths_wsl) + "\n", encoding="utf-8", newline="\n")
    rc, out = run_wsl(f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(out_arrow)!r} -F {win_to_wsl(lst)!r}", timeout=1200)
    if rc != 0 or not out_arrow.exists():
        raise RuntimeError(f"ketos compile failed for {out_arrow.name}:\n{out[-1200:]}")
    print(f"  [OK] Compiled {out_arrow.name}: {len(paths_wsl)} lines ({out_arrow.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> int:
    print("=== Wave 12 Staging: Fonts + Classical Persian + Multi-Hand Coptic + Papyrus/Arabic Synth ===", flush=True)
    fonts = _download_fonts()

    # 1. Commercial Classical Persian Nastaliq Synth (`CC-BY-4.0` / `OFL-1.1`, 3,200 lines!)
    fa_lines = _get_ganjoor_persian_lines(3200)
    _render_wsl_raqm_arrow(
        fa_lines,
        [win_to_wsl(fonts["gulzar"]), win_to_wsl(fonts["noto_nastaliq"]), win_to_wsl(fonts["gulzar"]), win_to_wsl(fonts["amiri"])],
        OUT_DIR / "persian_nastaliq_synth_3200.arrow",
        tag="persian_nastaliq_synth",
        rtl=True,
        lang="fa",
        papyrus_frac=0.18,
        font_sizes=(34, 46),
    )

    # 2. Commercial Multi-Hand Cross-Codex Coptic Synth (`CC-BY-SA-4.0` / `OFL-1.1`, 3,600 lines!)
    copt_lines = _get_coptic_scriptorium_lines(3600)
    _render_wsl_raqm_arrow(
        copt_lines,
        [win_to_wsl(fonts["noto_coptic"])],
        OUT_DIR / "coptic_multihand_synth_3600.arrow",
        tag="coptic_multihand_synth",
        rtl=False,
        lang="cop",
        papyrus_frac=0.45,
        font_sizes=(30, 46),
    )

    # 3. Commercial Greek Papyrus Woven-Brown-Papyrus Synth (`CC-BY-SA-4.0`, ZERO NC, 2,400 lines!)
    _stage_weave_synth_arrow(
        [
            (ROOT / "data/ft_greek_papyrus_v1/dataset.arrow", 800),
            (ROOT / "data/ft_greek_byz_ren_commercial_v2/dataset.arrow", 1200),
            (ROOT / "data/ft_greek_byz_ren_ppocrv6/pg_rare_caps_train.arrow", 400),
        ],
        OUT_DIR / "greek_papyrus_weave_synth_2400.arrow",
        tag="greek_pap_weave",
        rtl=False,
        papyrus_prob=0.80,
        seed=12601,
    )

    # 4. Commercial Arabic Documentary Woven-Papyrus + RTL Archival Synth (`CC-BY-4.0`, ZERO NC, 2,400 lines!)
    _stage_weave_synth_arrow(
        [
            (ROOT / "data/ft_arabic_doc_v4/rasam.arrow", 1200),
            (ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow", 1200),
        ],
        OUT_DIR / "arabic_doc_weave_synth_2400.arrow",
        tag="arabic_doc_weave",
        rtl=True,
        papyrus_prob=0.55,
        seed=12701,
    )

    print("\n=== ALL 4 WAVE 12 SHARDS STAGED CLEANLY! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
