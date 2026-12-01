"""Universal Bootstrapped Kraken HTR Fine-Tuning Pipeline (Phase 3 of OCR_ROADMAP.md).

Supports ANY script/corpus (Hebrew/Judaeo-Arabic, Documentary Arabic, Greek Papyri, Latin, Early Modern):
  Mode A (`--source pgp-arabic` | `pgp-hebrew`):
    1. Samples balanced CUDL + Bodleian + Figgy IIIF scans paired with PGP human transcriptions,
       strictly excluding EVERY item present in `data/eval/packs/*/manifest.json` + the 9 gauntlet scans.
    2. Runs parallel WSL2 Kraken draft segmentation + OCR using `--draft-model` (or `--base-model`).
    3. Script-aware 1-to-1 line alignment (`Levenshtein.normalized_similarity` + length-ratio guard),
       rewriting matched lines with cleaned human GT and dropping unmatched lines (automatically rejects
       wrong-side recto/verso or mismatched Bodleian bound folios!).
  Mode B (`--source xml-dir` with `--xml-dir <path>`):
    - Directly compiles pre-annotated ALTO-XML or PAGE-XML pairs (e.g. Zenodo / HTR-United / RASAM / Zenon
      Papyri) without needing bootstrapped draft alignment, strictly excluding any eval pack stems.

  Final Stage (both modes):
    4. Compiles binary Arrow dataset (`ketos compile`), fine-tunes from `--base-model` (`ketos train`
       with `--resize union` & proper `--base-dir R|L`), converts best checkpoint via `ketos convert`,
       and installs cleanly into `~/kraken-models/<install-name>.mlmodel`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

from rapidfuzz.distance import Levenshtein

from rediscover.domains.arabic_premodern.judeo_arabic import is_likely_translation_text
from rediscover.ocr.adapters.kraken_wsl import (
    KRAKEN_MODELS,
    default_kraken_preset_for_script,
    windows_to_wsl_path,
)
from rediscover.ocr.iiif import fetch_iiif_folios

DEFAULT_GAUNTLET_PIDS = {"9121", "576", "3044", "6502", "577", "6938", "601", "9994", "6360"}
HDR_RE = re.compile(
    r"(?i)^\s*(recto|verso|margin|right|left|address|column|first|second|third|top|bottom|fol\.|\|p\d|\(|page|t-s\s)"
)


def collect_eval_exclusions(data_root: Path) -> tuple[set[str], set[str]]:
    """Return `(excluded_pgpids, excluded_stems)` across ALL eval packs to guarantee zero train/eval leakage."""
    pids = set(DEFAULT_GAUNTLET_PIDS)
    stems: set[str] = set()
    pdir = data_root / "eval" / "packs"
    if pdir.exists():
        for mp in pdir.glob("*/manifest.json"):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                for it in m.get("items") or []:
                    if it.get("pgpid"):
                        pids.add(str(it["pgpid"]).strip())
                    iid = str(it.get("item_id") or "")
                    if iid.startswith("pgp_"):
                        pids.add(iid.replace("pgp_", ""))
                    if it.get("image_path"):
                        stems.add(Path(it["image_path"]).stem)
            except Exception:
                continue
    return pids, stems


def _clean_line_for_script(s: str, script: str) -> str:
    sc = script.lower()
    s = re.sub(r"[\[\]\(\)\{\}<>⟦⟧/\\|*_=+~]", "", s or "")
    if sc == "hebrew":
        s = re.sub(r"[\u0591-\u05C7]", "", s)
        s = re.sub(r"[^\u05D0-\u05EA'\s]", "", s)
    elif sc in {"arabic", "persian", "ottoman"}:
        s = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", s)
        s = re.sub(r"[^\u0621-\u064A\u0671-\u06D3\s]", "", s)
    elif sc == "greek":
        s = re.sub(r"[^\u0370-\u03FF\u1F00-\u1FFF\s]", "", s)
    else:
        s = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ0-9.,;:'\"\-&\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _align_key(s: str, script: str) -> str:
    sc = script.lower()
    if sc == "hebrew":
        return re.sub(r"[^\u05D0-\u05EA]", "", s).translate(str.maketrans("ךםןףץ", "כמנפצ"))
    if sc in {"arabic", "persian", "ottoman"}:
        # Use rasm skeleton for robust alignment even when dots are misread by draft OCR!
        try:
            from rediscover.domains.arabic_premodern.rasm import to_rasm

            return re.sub(r"\s+", "", to_rasm(s))
        except Exception:
            return re.sub(r"[^\u0621-\u064A]", "", s)
    if sc == "greek":
        nfd = unicodedata.normalize("NFD", s)
        stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower().replace("ς", "σ")
        return re.sub(r"[^\u0370-\u03FF]", "", stripped)
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    return re.sub(r"[^a-z]", "", stripped)


def align_alto_to_gt_universal(
    alto_path: Path,
    gt_text: str,
    out_path: Path,
    *,
    script: str,
    min_sim: float = 0.45,
    min_matched_lines: int = 2,
) -> int:
    """Align Kraken ALTO baselines 1-to-1 against cleaned human GT using script-aware skeleton similarity."""
    try:
        root = ET.fromstring(alto_path.read_text(encoding="utf-8", errors="replace"))
    except ET.ParseError:
        return 0
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    ET.register_namespace("", ns.strip("{}"))

    gt_lines = [_clean_line_for_script(l, script) for l in gt_text.splitlines() if l.strip() and not HDR_RE.match(l)]
    gt_lines = [g for g in gt_lines if len(_align_key(g, script)) >= 5]
    tl_nodes = list(root.iter(f"{ns}TextLine"))
    kr_lines = [" ".join(st.attrib.get("CONTENT", "") for st in tl.iter(f"{ns}String")) for tl in tl_nodes]

    cands: list[tuple[float, int, int]] = []
    for i, kt in enumerate(kr_lines):
        kk = _align_key(kt, script)
        if len(kk) < 5:
            continue
        for j, g in enumerate(gt_lines):
            gk = _align_key(g, script)
            ratio = len(kk) / max(1, len(gk))
            if ratio < 0.55 or ratio > 1.70:
                continue
            sim = Levenshtein.normalized_similarity(kk, gk)
            if sim >= min_sim:
                cands.append((sim, i, j))
    cands.sort(reverse=True)

    used_i: set[int] = set()
    used_j: set[int] = set()
    match: dict[int, int] = {}
    for _, i, j in cands:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        match[i] = j

    # Hygiene Guard 1: Within-page px/char outlier filter (rejects clipped/merged or wrong-length GT matches!)
    ppcs: dict[int, float] = {}
    for i, j in list(match.items()):
        w = float(tl_nodes[i].attrib.get("WIDTH", 0) or 0)
        nch = max(1, len(gt_lines[j]))
        if w > 0:
            ppc = w / float(nch)
            if ppc < 5.5 or ppc > 75.0:
                match.pop(i, None)
                continue
            ppcs[i] = ppc
    if len(ppcs) >= 4:
        med_ppc = sorted(ppcs.values())[len(ppcs) // 2]
        for i, ppc in ppcs.items():
            ratio = ppc / max(1.0, med_ppc)
            if ratio < 0.55 or ratio > 1.85:
                match.pop(i, None)

    # Hygiene Guard 2: Vertical-order monotonicity filter (LIS over top-to-bottom VPOS -> gt_idx)
    # Purges rare coincidental out-of-order matches (e.g. a verso/footnote line accidentally matching a mid-page line).
    if len(match) >= 5:
        ordered = sorted(
            ((float(tl_nodes[i].attrib.get("VPOS", 0) or 0), i, j) for i, j in match.items()),
            key=lambda t: t[0],
        )
        n_ord = len(ordered)
        dp = [1] * n_ord
        prev = [-1] * n_ord
        for a in range(n_ord):
            for b in range(a):
                if ordered[b][2] < ordered[a][2] and dp[b] + 1 > dp[a]:
                    dp[a] = dp[b] + 1
                    prev[a] = b
        best_end = max(range(n_ord), key=lambda k: dp[k])
        lis_indices: set[int] = set()
        cur = best_end
        while cur != -1:
            lis_indices.add(ordered[cur][1])
            cur = prev[cur]
        # Only apply LIS pruning when a clear monotonic core (>= 3 lines) exists
        if len(lis_indices) >= max(3, min_matched_lines):
            match = {i: j for i, j in match.items() if i in lis_indices}

    if len(match) < min_matched_lines:
        return 0

    parents = {c: p for p in root.iter() for c in p}
    for i, tl in enumerate(tl_nodes):
        if i not in match:
            parents[tl].remove(tl)
            continue
        for ch in list(tl):
            if ch.tag in (f"{ns}String", f"{ns}SP"):
                tl.remove(ch)
        st = ET.SubElement(tl, f"{ns}String", {"CONTENT": gt_lines[match[i]]})
        for attr in ("HPOS", "VPOS", "WIDTH", "HEIGHT"):
            if attr in tl.attrib:
                st.set(attr, tl.attrib[attr])

    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    return len(match)


def _load_pgp_gt(zip_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            low = n.lower()
            if not low.endswith(".txt") or "transcription" not in low or "translation" in low:
                continue
            m = re.search(r"PGPID(\d+)_", n)
            if not m:
                continue
            pid = m.group(1)
            txt = re.sub(r"<[^>]+>", " ", zf.read(n).decode("utf-8", errors="replace")).strip()
            if not txt or is_likely_translation_text(txt):
                continue
            if len(txt) > len(out.get(pid, "")):
                out[pid] = txt
    return out


def _sample_pgp_candidates(
    csv_path: Path,
    gts: dict[str, str],
    exclude_pids: set[str],
    *,
    script: str,
    count: int,
) -> list[dict[str, str]]:
    """Sample single-folio PGP fragments for either `arabic` or `hebrew` balanced across open IIIF hosts."""
    buckets: dict[str, list[dict[str, str]]] = {
        "cudl.lib.cam.ac.uk": [],
        "princetongenizalab.github.io": [],
        "figgy.princeton.edu": [],
        "other": [],
    }
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = (r.get("pgpid") or "").strip()
            if not pid or pid in exclude_pids or pid not in gts:
                continue
            txt = gts[pid]
            shelf = (r.get("shelfmark") or f"PGPID_{pid}").strip()
            # Dataset hygiene guard: skip multi-fragment joins (+) and check Recto-only script purity!
            if " + " in shelf or re.match(r"(?is)^\s*verso\b", txt.strip()):
                continue
            vm = re.search(r"(?im)^\s*(?:\(?\s*verso\b|t-s[^\n]*verso\b)", txt)
            recto_txt = txt[: vm.start()] if (vm and vm.start() > 40) else txt
            heb = len(re.findall(r"[\u05D0-\u05EA]", recto_txt))
            ar = len(re.findall(r"[\u0621-\u064A]", recto_txt))
            tot_r = max(1, heb + ar)
            if script == "arabic":
                if ar < 160 or ar > 2400 or (ar / tot_r) < 0.85:
                    continue
                target_len = ar
            else:
                if heb < 260 or heb > 1800 or (heb / tot_r) < 0.85:
                    continue
                target_len = heb

            iiif_raw = (r.get("iiif_urls") or "").strip()
            url = next((u.strip() for u in re.split(r"\s*[;,]\s*|\s+", iiif_raw) if u.startswith("http")), "")
            if not url:
                continue
            # Prefer single-fragment CUDL/Figgy manifests (avoids multi-folio Bodleian bound volume folio-1 traps)
            host = urlparse(url).netloc
            key = host if host in buckets else "other"
            buckets[key].append({"pgpid": pid, "iiif_url": url, "shelfmark": shelf, "char_len": str(target_len)})

    for rows in buckets.values():
        rows.sort(key=lambda x: (abs(int(x["char_len"]) - 700), x["pgpid"]))

    chosen: list[dict[str, str]] = []
    used: set[str] = set()
    for host, frac in (("cudl.lib.cam.ac.uk", 0.50), ("figgy.princeton.edu", 0.25), ("princetongenizalab.github.io", 0.25)):
        for it in buckets[host][: int(count * frac) + 2]:
            if len(chosen) >= count:
                break
            if it["pgpid"] not in used:
                chosen.append(it)
                used.add(it["pgpid"])
    if len(chosen) < count:
        for host in ("cudl.lib.cam.ac.uk", "figgy.princeton.edu", "princetongenizalab.github.io", "other"):
            for it in buckets[host]:
                if len(chosen) >= count:
                    break
                if it["pgpid"] not in used:
                    chosen.append(it)
                    used.add(it["pgpid"])
    return chosen[:count]


def run_ketos_train_and_install(
    *,
    out_dir: Path,
    xml_dir: Path,
    xml_format: str,
    base_model: str,
    install_path: str,
    rtl: bool,
    train_threads: int,
    batch_size: int,
    epochs: int,
    lr: float,
    tag: str,
) -> None:
    """Compile Arrow dataset, fine-tune Kraken via `ketos train`, convert to CoreML `.mlmodel`, and install."""
    wsl_out = windows_to_wsl_path(out_dir)
    wsl_xml = windows_to_wsl_path(xml_dir)
    base_dir_flag = "R" if rtl else "L"
    train_cmd = (
        f"set -e; cd {wsl_out} && "
        f"rm -f dataset.arrow && "
        f"~/kraken-venv/bin/ketos -v compile -f {xml_format} -o dataset.arrow {wsl_xml}/*.xml && "
        f"~/kraken-venv/bin/ketos -d cpu --threads {train_threads} --workers 4 -s 42 "
        f"train -f binary -i {base_model} --resize union --base-dir {base_dir_flag} "
        f"-B {batch_size} -r {lr} --schedule cosine --cos-max {epochs} "
        f"-q fixed -N {epochs} -o {tag} dataset.arrow"
    )
    subprocess.run(["wsl.exe", "--", "bash", "-lc", train_cmd], check=True)
    # Resolve best checkpoint cleanly in Python (avoids WSL bash variable/glob quirks)
    tag_dir = out_dir / tag
    cands = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
    if not cands:
        cands = sorted(tag_dir.glob("checkpoint_*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No trained checkpoint found under {tag_dir}")
    best_wsl = windows_to_wsl_path(cands[-1])
    conv_cmd = (
        f"set -e; if [ -f {install_path} ]; then cp -n {install_path} {install_path}.bak; fi; "
        f"rm -f {install_path} && "
        f"~/kraken-venv/bin/ketos convert -o {install_path} --weights-format coreml '{best_wsl}' && "
        f"ls -lh {install_path}"
    )
    subprocess.run(["wsl.exe", "--", "bash", "-lc", conv_cmd], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Bootstrapped Kraken HTR Fine-Tuning Pipeline")
    ap.add_argument("--source", choices=["pgp-arabic", "pgp-hebrew", "xml-dir"], required=True)
    ap.add_argument("--script", default="", help="Override script (arabic|hebrew|greek|latin|european)")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--xml-dir", type=Path, default=None, help="Pre-annotated ALTO/PAGE XML directory for `--source xml-dir`")
    ap.add_argument("--xml-format", choices=["alto", "page"], default="alto")
    ap.add_argument("--fetch-count", type=int, default=180)
    ap.add_argument("--iiif-width", type=int, default=1600)
    ap.add_argument("--fetch-workers", type=int, default=10)
    ap.add_argument("--base-preset", default="", help="Preset key from KRAKEN_MODELS (e.g. arabic_muharaf, hebrew_biblia)")
    ap.add_argument("--draft-preset", default="", help="Optional draft OCR preset (defaults to base-preset)")
    ap.add_argument("--install-name", required=True, help="Installed .mlmodel filename under ~/kraken-models/ (e.g. arabic_documentary_ft.mlmodel)")
    ap.add_argument("--min-sim", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--kraken-threads", type=int, default=2)
    ap.add_argument("--train-threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    script = args.script.strip().lower() or ("arabic" if args.source == "pgp-arabic" else ("hebrew" if args.source == "pgp-hebrew" else "latin"))
    rtl = script in {"hebrew", "arabic", "persian", "ottoman", "syriac"}
    base_preset = args.base_preset.strip() or default_kraken_preset_for_script(script)
    base_model = (KRAKEN_MODELS.get(base_preset) or KRAKEN_MODELS["hebrew_biblia"])["path"].replace("~/", "$HOME/")
    draft_preset = args.draft_preset.strip() or base_preset
    draft_model = (KRAKEN_MODELS.get(draft_preset) or KRAKEN_MODELS[base_preset])["path"].replace("~/", "$HOME/")
    install_name = args.install_name if args.install_name.endswith(".mlmodel") else f"{args.install_name}.mlmodel"
    install_path = f"$HOME/kraken-models/{install_name}"

    exclude_pids, exclude_stems = collect_eval_exclusions(args.data_root)
    print(f"[universal-ft] script={script} rtl={rtl} base={base_preset} excluded_pids={len(exclude_pids)} excluded_stems={len(exclude_stems)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "xml-dir":
        if not args.xml_dir or not args.xml_dir.exists():
            raise FileNotFoundError(f"--xml-dir not found: {args.xml_dir}")
        train_dir = args.out_dir / "train_xml"
        train_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for xp in sorted(args.xml_dir.glob("*.xml")):
            if xp.stem in exclude_stems:
                continue
            shutil.copy(xp, train_dir / xp.name)
            for ext in (".jpg", ".jpeg", ".png", ".tif"):
                ip = xp.with_suffix(ext)
                if ip.exists():
                    shutil.copy(ip, train_dir / ip.name)
                    break
            copied += 1
        print(f"[universal-ft] Staged {copied} leak-free {args.xml_format.upper()} XML folios in {train_dir}", flush=True)
        if not args.skip_train and copied >= 5:
            run_ketos_train_and_install(
                out_dir=args.out_dir, xml_dir=train_dir, xml_format=args.xml_format,
                base_model=base_model, install_path=install_path, rtl=rtl,
                train_threads=args.train_threads, batch_size=args.batch_size,
                epochs=args.epochs, lr=args.lr, tag=f"ft_{script}",
            )
        return

    # Mode A: PGP Bootstrapped Fetch -> Draft OCR -> Skeleton Alignment -> ketos train
    pgp_dir = args.data_root / "corpora" / "pgp"
    gts = _load_pgp_gt(pgp_dir / "pgp-text-main.zip")
    img_dir = args.out_dir / "imgs"
    alto_dir = args.out_dir / "alto"
    train_dir = args.out_dir / "train_alto"
    for d in (img_dir, alto_dir, train_dir):
        d.mkdir(parents=True, exist_ok=True)

    items_by_pid: dict[str, tuple[str, str, Path]] = {}
    for jp in sorted(img_dir.glob("pgp_*.jpg")):
        pid = jp.stem.replace("pgp_", "")
        if pid in gts and pid not in exclude_pids and jp.stat().st_size > 5000:
            items_by_pid[pid] = (jp.stem, pid, jp)

    if not args.skip_fetch and args.fetch_count > len(items_by_pid):
        need = args.fetch_count - len(items_by_pid)
        cands = _sample_pgp_candidates(
            pgp_dir / "documents.csv", gts, exclude_pids | set(items_by_pid.keys()),
            script=script, count=int(need * 1.5),
        )
        print(f"[universal-ft] Fetching up to {need} fresh {script} PGP IIIF scans (from {len(cands)} candidates)...", flush=True)

        def _parchment_ink_density(img_p: Path) -> float:
            """Estimate dark-ink density inside the parchment mask to catch blank canvas-1 versos."""
            try:
                import cv2
                import numpy as np
                from rediscover.ocr.layout import _load_bgr, isolate_parchment_clean

                bgr = _load_bgr(img_p)
                p0, m0, _ = isolate_parchment_clean(bgr)
                gray = cv2.cvtColor(p0, cv2.COLOR_BGR2GRAY)
                fg = gray[m0 > 0]
                if fg.size < 2000:
                    return 0.0
                med = float(np.median(fg))
                return float((fg < (med - 28.0)).mean())
            except Exception:
                return 0.05

        def _dl(cand: dict[str, str]) -> tuple[str, Path | None]:
            pid = cand["pgpid"]
            dst = img_dir / f"pgp_{pid}.jpg"
            if dst.exists() and dst.stat().st_size > 5000:
                return pid, dst
            with tempfile.TemporaryDirectory() as td:
                try:
                    td_p = Path(td)
                    info = fetch_iiif_folios(cand["iiif_url"], out_dir=td_p / "p1", start_page=1, max_pages=1, width=args.iiif_width)
                    files = [Path(p) for p in (info.get("downloaded_files") or []) if Path(p).exists()]
                    if files and files[0].stat().st_size > 5000:
                        best_f = files[0]
                        # Blank canvas-1 guard (e.g. JTS/FGP blank verso on canvas 1): check canvas 2!
                        d1 = _parchment_ink_density(best_f)
                        if d1 < 0.008:
                            try:
                                info2 = fetch_iiif_folios(cand["iiif_url"], out_dir=td_p / "p2", start_page=2, max_pages=1, width=args.iiif_width)
                                files2 = [Path(p) for p in (info2.get("downloaded_files") or []) if Path(p).exists()]
                                if files2 and files2[0].stat().st_size > 5000:
                                    d2 = _parchment_ink_density(files2[0])
                                    if d2 > d1 * 1.5 and d2 >= 0.008:
                                        best_f = files2[0]
                            except Exception:
                                pass
                        shutil.copy(best_f, dst)
                        return pid, dst
                except Exception:
                    return pid, None
            return pid, None

        got = 0
        with ThreadPoolExecutor(max_workers=args.fetch_workers) as ex:
            futs = [ex.submit(_dl, c) for c in cands]
            for fut in as_completed(futs):
                pid, path = fut.result()
                if path is not None:
                    items_by_pid[pid] = (f"pgp_{pid}", pid, path)
                    got += 1
                    if got % 20 == 0:
                        print(f"  fetched {got}/{need}", flush=True)
                    if got >= need:
                        for f in futs:
                            f.cancel()
                        break
        print(f"[universal-ft] Total {script} scans ready: {len(items_by_pid)}", flush=True)

    raw_todo = sorted(items_by_pid.values(), key=lambda x: x[0])

    # Stage 0 Training Hygiene Prep: ALWAYS strip CUDL blue mats / JTS graph-paper bars (>=6% non-parchment),
    # auto-level tilted scraps (>=10°), AND split 2-page bifolia cleanly BEFORE draft ALTO segmentation!
    prep_dir = args.out_dir / "prep_imgs"
    prep_dir.mkdir(parents=True, exist_ok=True)
    todo: list[tuple[str, str, Path]] = []
    leveled_n = 0
    bifolium_n = 0
    mat_cleaned_n = 0
    try:
        import cv2
        import numpy as np
        from rediscover.ocr.layout import (
            _load_bgr,
            detect_and_level_tilted_scrap,
            detect_bifolium_gutter,
            erase_non_parchment_mat,
            isolate_parchment_clean,
            split_bifolium_leaves,
        )

        for name, pid, img in raw_todo:
            try:
                bgr = _load_bgr(img)
                p0, m0, _ = isolate_parchment_clean(bgr)
                mat_frac = float((m0 == 0).mean()) if m0.size else 0.0
                p1 = erase_non_parchment_mat(p0, m0)
                p2, m2, deg = detect_and_level_tilted_scrap(p1, m0)
                bif = detect_bifolium_gutter(p2, m2)
                if bif["is_bifolium"]:
                    bifolium_n += 1
                    for lf in split_bifolium_leaves(p2, m2, bif["split_x"], rtl=rtl):
                        out_p = prep_dir / f"{name}_{lf['leaf_id']}.jpg"
                        if not out_p.exists():
                            cv2.imwrite(str(out_p), lf["image_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                        todo.append((f"{name}_{lf['leaf_id']}", pid, out_p))
                elif abs(deg) >= 10.0:
                    leveled_n += 1
                    out_p = prep_dir / f"{name}_leveled.jpg"
                    if not out_p.exists():
                        cv2.imwrite(str(out_p), p2, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                    todo.append((f"{name}_leveled", pid, out_p))
                elif mat_frac >= 0.06:
                    mat_cleaned_n += 1
                    out_p = prep_dir / f"{name}_clean.jpg"
                    if not out_p.exists():
                        cv2.imwrite(str(out_p), p1, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
                    todo.append((f"{name}_clean", pid, out_p))
                else:
                    todo.append((name, pid, img))
            except Exception:
                todo.append((name, pid, img))
        print(
            f"[universal-ft] Stage 0 prep: {len(raw_todo)} raw -> {len(todo)} clean pages "
            f"(mat_cleaned={mat_cleaned_n}, leveled_tilted={leveled_n}, split_bifolia={bifolium_n})",
            flush=True,
        )
    except Exception:
        todo = raw_todo

    print(f"[universal-ft] Running Kraken draft OCR ({draft_preset}) on {len(todo)} scans...", flush=True)

    seg_dir = "horizontal-rl" if rtl else "horizontal-lr"
    bdir = "R" if rtl else "L"

    def _run_draft(item: tuple[str, str, Path]) -> tuple[str, bool]:
        name, _, img = item
        out_xml = alto_dir / f"{name}.xml"
        if out_xml.exists() and out_xml.stat().st_size > 500:
            return name, True
        cmd = [
            "wsl.exe", "--", "bash", "-lc", 'exec ~/kraken-venv/bin/kraken "$@"', "_",
            "--threads", str(args.kraken_threads), "-a", "-d", "cpu",
            "-i", windows_to_wsl_path(img), windows_to_wsl_path(out_xml),
            "segment", "-bl", "-d", seg_dir,
            "ocr", "-m", draft_model, "--base-dir", bdir,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return name, False
        return name, out_xml.exists() and out_xml.stat().st_size > 500

    done = 0
    ok_n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for _, ok in ex.map(_run_draft, todo):
            done += 1
            if ok:
                ok_n += 1
            if done % 20 == 0 or done == len(todo):
                print(f"  drafted {done}/{len(todo)} (ok={ok_n})", flush=True)

    for old in train_dir.glob("*.xml"):
        old.unlink(missing_ok=True)
    matched_lines = 0
    matched_pages = 0
    for name, pid, _ in todo:
        ap_xml = alto_dir / f"{name}.xml"
        if ap_xml.exists():
            m = align_alto_to_gt_universal(
                ap_xml, gts[pid], train_dir / f"{name}.xml",
                script=script, min_sim=args.min_sim,
            )
            if m > 0:
                matched_lines += m
                matched_pages += 1
    print(
        f"[universal-ft] Aligned {matched_lines} lines across {matched_pages}/{len(todo)} pages "
        f"({matched_lines / max(1, matched_pages):.1f} lines/page).",
        flush=True,
    )

    if args.skip_train or matched_lines < 80:
        print(f"[universal-ft] Stopping before train (skip_train={args.skip_train}, matched_lines={matched_lines}).", flush=True)
        return

    run_ketos_train_and_install(
        out_dir=args.out_dir, xml_dir=train_dir, xml_format="alto",
        base_model=base_model, install_path=install_path, rtl=rtl,
        train_threads=args.train_threads, batch_size=args.batch_size,
        epochs=args.epochs, lr=args.lr, tag=f"ft_{script}",
    )


if __name__ == "__main__":
    main()
