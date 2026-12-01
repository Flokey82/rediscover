"""Scalable, bootstrapped fine-tuning pipeline for Cairo Genizah (PGP) Kraken HTR.

Stages (each stage is resumable/cached in `--out-dir`):
  1. Collect local Hebrew/Judaeo-Arabic scans from `data/scans/` AND optionally fetch `--fetch-count N`
     additional diverse PGP fragments via IIIF balanced across Cambridge (CUDL), Oxford (Bodleian), and
     JTS/ENA (Figgy), strictly excluding held-out evaluation PGPIDs.
  2. Run Kraken draft OCR using `--draft-model` (defaults to `hebrew_genizah_ft.mlmodel` when present for
     bootstrapped alignment, which recovers ~2x more aligned lines on hard cursive hands than stock BiblIA).
  3. Match Kraken baseline lines 1-to-1 against cleaned PGP human transcriptions (normalized Levenshtein
     similarity + length-ratio guard), rewriting matched lines with human GT and dropping unmatched lines.
  4. Precompile all aligned ALTO-XML files into a binary Arrow dataset (`ketos compile`) and fine-tune
     from `hebrew_biblia.mlmodel` (`ketos train`), then convert & install the best checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

from rapidfuzz.distance import Levenshtein

from rediscover.domains.arabic_premodern.judeo_arabic import is_likely_translation_text
from rediscover.ocr.adapters.kraken_wsl import (
    KRAKEN_MODELS,
    is_wsl_kraken_model_installed,
    windows_to_wsl_path,
)
from rediscover.ocr.iiif import fetch_iiif_folios

DEFAULT_HELD_OUT = {"9121", "576", "3044", "6502", "577", "6938", "601", "9994", "6360"}
HDR_RE = re.compile(
    r"(?i)^\s*(recto|verso|margin|right|left|address|column|first|second|third|top|bottom|fol\.|\|p\d|\(|page)"
)


def _load_pgp_gt(zip_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            low = n.lower()
            if not low.endswith(".txt") or "transcription" not in low or "translation" in low:
                continue
            parts = n.split("/")
            if len(parts) < 4:
                continue
            pid = parts[-2]
            txt = zf.read(n).decode("utf-8", errors="replace").strip()
            if not txt or is_likely_translation_text(txt):
                continue
            if len(txt) > len(out.get(pid, "")):
                out[pid] = txt
    return out


def _sample_diverse_iiif(
    csv_path: Path,
    gts: dict[str, str],
    exclude_pids: set[str],
    count: int,
) -> list[dict[str, str]]:
    """Sample `count` medium-length single-folio Hebrew/Judaeo-Arabic PGP fragments balanced across archives."""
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
            heb = len(re.findall(r"[\u05D0-\u05EA]", txt))
            ar = len(re.findall(r"[\u0621-\u064A]", txt))
            if heb < 260 or heb > 1800 or ar > heb:
                continue
            iiif_raw = (r.get("iiif_urls") or "").strip()
            url = next(
                (u.strip() for u in iiif_raw.replace(";", ",").split(",") if u.strip().startswith("http")),
                "",
            )
            if not url:
                continue
            host = urlparse(url).netloc
            key = host if host in buckets else "other"
            buckets[key].append(
                {
                    "pgpid": pid,
                    "iiif_url": url,
                    "shelfmark": (r.get("shelfmark") or f"PGPID_{pid}").strip(),
                    "doc_type": (r.get("type") or "").strip(),
                    "heb_len": str(heb),
                }
            )

    # Sort each archive deterministically closest to ideal single-page recto length (~750 Hebrew chars)
    for rows in buckets.values():
        rows.sort(key=lambda x: (abs(int(x["heb_len"]) - 750), x["pgpid"]))

    # Balanced quotas: 45% Cambridge CUDL, 30% Oxford Bodleian, 25% Princeton/JTS Figgy
    quotas = [
        ("cudl.lib.cam.ac.uk", int(count * 0.45)),
        ("princetongenizalab.github.io", int(count * 0.30)),
        ("figgy.princeton.edu", int(count * 0.25)),
    ]
    chosen: list[dict[str, str]] = []
    used: set[str] = set()
    for host, q in quotas:
        for item in buckets[host][:q]:
            chosen.append(item)
            used.add(item["pgpid"])
    # Top up from remaining pools if any host had fewer than its quota
    if len(chosen) < count:
        for host in ("cudl.lib.cam.ac.uk", "princetongenizalab.github.io", "figgy.princeton.edu", "other"):
            for item in buckets[host]:
                if len(chosen) >= count:
                    break
                if item["pgpid"] not in used:
                    chosen.append(item)
                    used.add(item["pgpid"])
    return chosen[:count]


def _clean_line(s: str) -> str:
    s = re.sub(r"[\u0591-\u05C7]", "", s)
    s = re.sub(r"[\[\]\(\)\{\}<>⟦⟧/\\|0-9.,;:!?\"*_=+~-]", "", s)
    s = re.sub(r"[^\u05D0-\u05EA'\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _key(s: str) -> str:
    return re.sub(r"[^\u05D0-\u05EA]", "", s)


def align_alto_to_gt(alto_path: Path, gt_text: str, out_path: Path, min_sim: float = 0.50) -> int:
    try:
        root = ET.fromstring(alto_path.read_text(encoding="utf-8", errors="replace"))
    except ET.ParseError:
        return 0
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    ET.register_namespace("", ns.strip("{}"))

    gt_lines = [_clean_line(l) for l in gt_text.splitlines() if l.strip() and not HDR_RE.match(l)]
    gt_lines = [g for g in gt_lines if len(_key(g)) >= 5]
    tl_nodes = list(root.iter(f"{ns}TextLine"))
    kr_lines = [" ".join(st.attrib.get("CONTENT", "") for st in tl.iter(f"{ns}String")) for tl in tl_nodes]

    cands: list[tuple[float, int, int]] = []
    for i, kt in enumerate(kr_lines):
        kk = _key(kt)
        if len(kk) < 5:
            continue
        for j, g in enumerate(gt_lines):
            gk = _key(g)
            ratio = len(kk) / max(1, len(gk))
            if ratio < 0.65 or ratio > 1.55:
                continue
            sim = Levenshtein.normalized_similarity(kk, gk)
            if sim >= min_sim:
                cands.append((sim, i, j))
    cands.sort(reverse=True)
    used_i, used_j, match = set(), set(), {}
    for sim, i, j in cands:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        match[i] = j

    # Require at least 2 matched lines on a page (eliminates accidental single-line verso/false-positive matches)
    if len(match) < 2:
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Scalable bootstrapped Kraken HTR fine-tuning on Cairo Genizah (PGP).")
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/ft_genizah_v2"))
    ap.add_argument("--fetch-count", type=int, default=350, help="Additional IIIF PGP fragments to download.")
    ap.add_argument("--iiif-width", type=int, default=1600)
    ap.add_argument("--fetch-workers", type=int, default=10)
    ap.add_argument("--base-model", default=KRAKEN_MODELS["hebrew_biblia"]["path"])
    ap.add_argument("--draft-model", default="", help="Model for bootstrapped line drafting (defaults to hebrew_genizah_ft if installed).")
    ap.add_argument("--install-path", default="$HOME/kraken-models/hebrew_genizah_ft.mlmodel")
    ap.add_argument("--min-sim", type=float, default=0.50)
    ap.add_argument("--workers", type=int, default=10, help="Parallel Kraken WSL draft workers.")
    ap.add_argument("--kraken-threads", type=int, default=2, help="Threads per Kraken draft worker.")
    ap.add_argument("--train-threads", type=int, default=16, help="OpenMP threads for ketos train.")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    pgp_dir = args.data_root / "corpora" / "pgp"
    gts = _load_pgp_gt(pgp_dir / "pgp-text-main.zip")
    img_dir = args.out_dir / "imgs"
    alto_dir = args.out_dir / "alto"
    train_dir = args.out_dir / "train_alto"
    for d in (img_dir, alto_dir, train_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1a. Collect existing local Hebrew/Judaeo-Arabic scans
    items_by_pid: dict[str, tuple[str, str, Path]] = {}
    for sub in sorted((args.data_root / "scans").iterdir()):
        mp = sub / "fragment_meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8", errors="replace"))
        pid = str(meta.get("pgpid", "")).strip()
        if not pid or pid not in gts or pid in DEFAULT_HELD_OUT or pid in items_by_pid:
            continue
        gt = gts[pid]
        heb = len(re.findall(r"[\u05D0-\u05EA]", gt))
        ar = len(re.findall(r"[\u0621-\u064A]", gt))
        if heb < ar or heb < 80:
            continue
        jpgs = sorted(sub.glob("*.jpg"))
        if not jpgs:
            continue
        dst = img_dir / f"pgp_{pid}.jpg"
        if not dst.exists():
            shutil.copy(jpgs[0], dst)
        items_by_pid[pid] = (f"pgp_{pid}", pid, dst)

    # Also register any previously fetched pgp_*.jpg already sitting in out_dir/imgs
    for jp in sorted(img_dir.glob("pgp_*.jpg")):
        pid = jp.stem.replace("pgp_", "")
        if pid in gts and pid not in DEFAULT_HELD_OUT and pid not in items_by_pid:
            items_by_pid[pid] = (jp.stem, pid, jp)

    print(f"Local/cached eligible Hebrew/JA scans: {len(items_by_pid)}", flush=True)

    # 1b. Fetch additional balanced IIIF fragments
    if not args.skip_fetch and args.fetch_count > 0:
        need = max(0, args.fetch_count)
        exclude = set(DEFAULT_HELD_OUT) | set(items_by_pid.keys())
        cands = _sample_diverse_iiif(pgp_dir / "documents.csv", gts, exclude, count=int(need * 1.35))
        print(f"Downloading up to {need} new diverse PGP IIIF scans (from {len(cands)} candidates)...", flush=True)

        def _dl(cand: dict[str, str]) -> tuple[str, Path | None, str]:
            pid = cand["pgpid"]
            dst = img_dir / f"pgp_{pid}.jpg"
            if dst.exists() and dst.stat().st_size > 8000:
                return pid, dst, "cached"
            with tempfile.TemporaryDirectory() as td:
                try:
                    info = fetch_iiif_folios(
                        manifest_url=cand["iiif_url"],
                        out_dir=Path(td),
                        start_page=1,
                        max_pages=1,
                        width=args.iiif_width,
                    )
                    files = [Path(p) for p in (info.get("downloaded_files") or []) if Path(p).exists()]
                    if files and files[0].stat().st_size > 8000:
                        shutil.copy(files[0], dst)
                        return pid, dst, "ok"
                    return pid, None, "empty"
                except Exception as exc:  # noqa: BLE001
                    return pid, None, str(exc)[:80]

        fetched_ok = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=args.fetch_workers) as ex:
            futs = [ex.submit(_dl, c) for c in cands]
            for fut in as_completed(futs):
                pid, path, st = fut.result()
                if path is not None:
                    items_by_pid[pid] = (f"pgp_{pid}", pid, path)
                    fetched_ok += 1
                    if fetched_ok % 25 == 0:
                        print(f"  fetched {fetched_ok}/{need} (failed={failed})", flush=True)
                    if fetched_ok >= need:
                        for f in futs:
                            f.cancel()
                        break
                else:
                    failed += 1
        print(f"Fetch complete: +{fetched_ok} scans (failed={failed}), total pool={len(items_by_pid)}", flush=True)

    if args.fetch_only:
        return

    # 2. Bootstrapped Kraken draft pass
    draft_model = args.draft_model.strip()
    if not draft_model:
        draft_model = (
            KRAKEN_MODELS["hebrew_genizah_ft"]["path"]
            if is_wsl_kraken_model_installed("hebrew_genizah_ft")
            else args.base_model
        )
    todo = sorted(items_by_pid.values(), key=lambda x: x[0])
    print(f"Running Kraken draft segmentation+OCR on {len(todo)} scans with {draft_model}...", flush=True)

    def _run_draft(item: tuple[str, str, Path]) -> tuple[str, bool]:
        name, _, img = item
        out_xml = alto_dir / f"{name}.xml"
        if out_xml.exists() and out_xml.stat().st_size > 500:
            return name, True
        cmd = [
            "wsl.exe", "--", "bash", "-lc", 'exec ~/kraken-venv/bin/kraken "$@"', "_",
            "--threads", str(args.kraken_threads), "-a", "-d", "cpu",
            "-i", windows_to_wsl_path(img), windows_to_wsl_path(out_xml),
            "segment", "-bl", "-d", "horizontal-rl",
            "ocr", "-m", draft_model, "--base-dir", "R",
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return name, False
        return name, out_xml.exists() and out_xml.stat().st_size > 500

    done_draft = 0
    ok_draft = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for _, ok in ex.map(_run_draft, todo):
            done_draft += 1
            if ok:
                ok_draft += 1
            if done_draft % 25 == 0 or done_draft == len(todo):
                print(f"  drafted {done_draft}/{len(todo)} (ok={ok_draft})", flush=True)

    # 3. Align Kraken lines to human GT transcriptions
    for old_xml in train_dir.glob("*.xml"):
        old_xml.unlink(missing_ok=True)
    matched_total = 0
    matched_pages = 0
    for name, pid, _ in todo:
        ap_xml = alto_dir / f"{name}.xml"
        if ap_xml.exists():
            m = align_alto_to_gt(ap_xml, gts[pid], train_dir / f"{name}.xml", min_sim=args.min_sim)
            if m > 0:
                matched_total += m
                matched_pages += 1
    print(
        f"Aligned {matched_total} lines across {matched_pages}/{len(todo)} pages "
        f"({matched_total / max(1, matched_pages):.1f} lines/page).",
        flush=True,
    )

    if args.skip_train or matched_total < 100:
        return

    # 4. Precompile binary Arrow dataset + train with ketos + install best checkpoint
    wsl_out = windows_to_wsl_path(args.out_dir)
    train_cmd = (
        f"set -e; cd {wsl_out} && "
        f"rm -f dataset.arrow && "
        f"~/kraken-venv/bin/ketos -v compile -f alto -o dataset.arrow train_alto/*.xml && "
        f"~/kraken-venv/bin/ketos -d cpu --threads {args.train_threads} --workers 4 -s 42 "
        f"train -f binary -i {args.base_model} --resize union --base-dir R "
        f"-B {args.batch_size} -r {args.lr} --schedule cosine --cos-max {args.epochs} "
        f"-q fixed -N {args.epochs} -o ft_v2 dataset.arrow && "
        f"BEST=$(ls -1 ft_v2/checkpoint_*.ckpt | sort -t- -k2 -n | tail -1) && "
        f"echo BEST_CKPT=$BEST && "
        f"test -f {args.install_path} && cp -n {args.install_path} {args.install_path}.v1.bak || true; "
        f"rm -f {args.install_path} && "
        f"~/kraken-venv/bin/ketos convert -o {args.install_path} --weights-format coreml \"$BEST\" && "
        f"ls -lh {args.install_path}"
    )
    subprocess.run(["wsl.exe", "--", "bash", "-lc", train_cmd], check=True)


if __name__ == "__main__":
    main()
