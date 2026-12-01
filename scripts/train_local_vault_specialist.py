"""Zero-leakage local-vault Kraken specialist builder & BF16 trainer.

Builds a strictly disjoint Gold Eval Pack (`data/eval/packs/<eval_pack_id>/`) AND
trains a specialized Kraken `.mlmodel` in WSL2 directly from local PAGE-XML corpora
staged in `data/corpora_htr/`.

Features:
  - Automatic PAGE-XML <-> image pairing (prefers `page/` over `alto/` if both exist)
  - Sanitizes non-ASCII / whitespace paths (`ΧΦ53`, `6791 (1).png`) into clean ASCII
    staged files with corrected `imageFilename`, `imageWidth`, and `imageHeight`
  - Strict zero-leakage holdout:
      * `tail`: reserves the last `eval_count` sorted pages (matches router Syriac holdout!)
      * `stratified`: reserves disjoint pages evenly across multiple corpora (seed-deterministic)
  - Zen 5 AVX-512 BF16 (`--precision bf16-mixed`) + zero-padding `-B 1 --accumulate-grad-batches 8`
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, windows_to_wsl_path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def _collect_corpus_pairs(corpus_dir: Path, corpus_label: str) -> list[dict[str, Any]]:
    """Pair PAGE-XML files with their matching images inside `corpus_dir`, preferring `page/` over `alto/`."""
    all_xmls = sorted(corpus_dir.rglob("*.xml"))
    # Prefer PAGE-XML (`PcGts`); skip `alto` dir if `page` dir exists
    page_xmls: list[Path] = []
    for xp in all_xmls:
        parts_low = {p.lower() for p in xp.parts}
        if "alto" in parts_low and any("page" in {q.lower() for q in other.parts} for other in all_xmls[:20]):
            continue
        try:
            head = xp.read_bytes()[:400].decode("utf-8", "ignore")
            if "PcGts" not in head:
                continue
        except OSError:
            continue
        page_xmls.append(xp)

    img_by_stem: dict[str, Path] = {}
    img_by_name: dict[str, Path] = {}
    for ip in sorted(corpus_dir.rglob("*")):
        if ip.is_file() and ip.suffix.lower() in IMG_EXTS:
            img_by_name[ip.name] = ip
            img_by_name[ip.name.lower()] = ip
            img_by_stem[ip.stem] = ip
            img_by_stem[ip.stem.lower()] = ip

    pairs: list[dict[str, Any]] = []
    for xp in page_xmls:
        img_p: Path | None = None
        # 1. Try Page/@imageFilename inside XML
        try:
            root = ET.parse(xp).getroot()
            pg = root.find(".//{*}Page")
            if pg is not None:
                fn = Path(str(pg.attrib.get("imageFilename") or "")).name
                if fn:
                    img_p = img_by_name.get(fn) or img_by_name.get(fn.lower()) or img_by_stem.get(Path(fn).stem)
        except Exception:
            continue
        # 2. Fallback to exact XML stem
        if img_p is None:
            img_p = img_by_stem.get(xp.stem) or img_by_stem.get(xp.stem.lower())
        if img_p is None or not img_p.exists():
            continue
        pairs.append({"corpus": corpus_label, "xml": xp, "img": img_p, "stem": xp.stem})
    return pairs


def _rewrite_pagexml_and_extract(xml_path: Path, img_name: str, w: int, h: int) -> tuple[str, int, str]:
    """Update PAGE-XML `imageFilename`/`imageWidth`/`imageHeight`, synthesize missing `<Baseline>` from `<Coords>`, and return `(xml_str, n_lines, gt_text)`."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    # Extract XML namespace so synthesized <Baseline> inherits the exact PAGE-XML namespace!
    ns = ""
    if root.tag.startswith("{") and "}" in root.tag:
        ns = root.tag[: root.tag.index("}") + 1]
    pg = root.find(".//{*}Page")
    if pg is not None:
        pg.set("imageFilename", img_name)
        pg.set("imageWidth", str(int(w)))
        pg.set("imageHeight", str(int(h)))
    lines: list[str] = []
    for tl in root.findall(".//{*}TextLine"):
        te = tl.find("{*}TextEquiv/{*}Unicode")
        if te is None:
            te = tl.find(".//{*}Unicode")
        txt = (te.text or "").strip() if te is not None else ""
        if txt:
            lines.append(txt)
        # Synthesize <Baseline> from <Coords> bounding polygon if missing (e.g. EPARCHOS / Stavronikita!)
        if tl.find("{*}Baseline") is None:
            coords = tl.find("{*}Coords")
            pts_str = (coords.attrib.get("points") or "").strip() if coords is not None else ""
            if pts_str:
                xs: list[int] = []
                ys: list[int] = []
                for pair in pts_str.split():
                    if "," in pair:
                        px, py = pair.split(",", 1)
                        try:
                            xs.append(int(float(px)))
                            ys.append(int(float(py)))
                        except ValueError:
                            pass
                if xs and ys:
                    x0, x1 = max(0, min(xs)), min(int(w) - 1, max(xs))
                    y0, y1 = max(0, min(ys)), min(int(h) - 1, max(ys))
                    y_base = int(y0 + 0.78 * max(1, y1 - y0))
                    if x1 > x0 + 4:
                        bl_el = ET.Element(f"{ns}Baseline", {"points": f"{x0},{y_base} {x1},{y_base}"})
                        tl.insert(1, bl_el)
    xml_out = ET.tostring(root, encoding="unicode")
    return xml_out, len(lines), "\n".join(lines)


def run_wsl(cmd: str) -> None:
    print(f"[WSL] {cmd[:240]}{'...' if len(cmd) > 240 else ''}", flush=True)
    subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a zero-leakage Kraken specialist from local data/corpora_htr PAGE-XML vaults")
    ap.add_argument("--corpus", action="append", required=True, help="Local corpus dir (optionally path:max_lines, repeatable)")
    ap.add_argument("--eval-pack-id", required=True)
    ap.add_argument("--eval-count", type=int, default=12)
    ap.add_argument("--holdout-mode", choices=["tail", "stratified"], default="tail")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--install-name", required=True)
    ap.add_argument("--base-preset", required=True, help="Key in KRAKEN_MODELS to warm-start from")
    ap.add_argument("--resize", choices=["union", "new"], default="union")
    ap.add_argument("--base-dir", choices=["L", "R"], default="L")
    ap.add_argument("--script-label", required=True)
    ap.add_argument("--language-label", required=True)
    ap.add_argument("--region-label", default="Unknown")
    ap.add_argument("--century-label", default="15th-16th c.")
    ap.add_argument("--target-lines", type=int, default=0, help="Optional global cap on total staged train lines (0=all)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accumulate-grad-batches", type=int, default=8)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--freq", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recompile", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    data_root = Path("data")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_page_dir = args.out_dir / "train_page"
    train_page_dir.mkdir(parents=True, exist_ok=True)

    eval_pack_dir = data_root / "eval" / "packs" / args.eval_pack_id
    eval_imgs_dir = eval_pack_dir / "imgs"
    eval_imgs_dir.mkdir(parents=True, exist_ok=True)
    eval_manifest_fp = eval_pack_dir / "manifest.json"

    # Parse corpus specs: "<path>" or "<path>:<max_train_lines>"
    corpus_groups: list[tuple[str, list[dict[str, Any]], int]] = []
    for raw_spec in args.corpus:
        if ":" in raw_spec and not Path(raw_spec).exists():
            cpath_s, lim_s = raw_spec.rsplit(":", 1)
            max_l = int(lim_s)
        else:
            cpath_s, max_l = raw_spec, 0
        cdir = Path(cpath_s)
        if not cdir.exists():
            raise FileNotFoundError(f"Corpus directory not found: {cdir}")
        clabel = cdir.name
        pairs = _collect_corpus_pairs(cdir, clabel)
        print(f"[Vault] {clabel}: found {len(pairs)} paired PAGE-XML pages (train_line_cap={max_l or 'all'})", flush=True)
        corpus_groups.append((clabel, pairs, max_l))

    # 1. Partition strictly disjoint Eval vs Train pages BEFORE staging!
    rng = random.Random(args.seed)
    eval_pairs: list[dict[str, Any]] = []
    train_groups: list[tuple[str, list[dict[str, Any]], int]] = []

    if args.holdout_mode == "tail":
        per_c = max(1, args.eval_count // max(1, len(corpus_groups)))
        rem = args.eval_count
        for clabel, pairs, max_l in corpus_groups:
            take = min(rem, per_c if len(corpus_groups) > 1 else args.eval_count, max(1, len(pairs) // 5))
            if take > 0:
                eval_pairs.extend(pairs[-take:])
                train_groups.append((clabel, pairs[:-take], max_l))
                rem -= take
            else:
                train_groups.append((clabel, pairs, max_l))
    else:
        # Stratified across all provided corpora (deterministic shuffle per corpus)
        n_corp = len(corpus_groups)
        base_take = args.eval_count // n_corp
        extra = args.eval_count % n_corp
        for idx, (clabel, pairs, max_l) in enumerate(corpus_groups):
            shuffled = list(pairs)
            rng.shuffle(shuffled)
            take = min(base_take + (1 if idx < extra else 0), max(1, len(shuffled) // 5))
            eval_pairs.extend(shuffled[:take])
            train_groups.append((clabel, shuffled[take:], max_l))

    eval_xml_set = {p["xml"].resolve() for p in eval_pairs}

    # 2. Build strictly disjoint Gold Eval Pack
    if not eval_manifest_fp.exists():
        eval_items: list[dict[str, Any]] = []
        for idx, p in enumerate(eval_pairs):
            pil_im = Image.open(p["img"]).convert("RGB")
            safe_stem = re.sub(r"[^A-Za-z0-9_]+", "_", f"{p['corpus']}_{p['stem']}")[:80]
            item_id = f"{args.eval_pack_id}_{idx:02d}_{safe_stem}"
            img_name = f"{item_id}.jpg"
            _xml_s, n_lines, gt_text = _rewrite_pagexml_and_extract(p["xml"], img_name, pil_im.width, pil_im.height)
            if n_lines < 2 or not gt_text.strip():
                continue
            img_fp = eval_imgs_dir / img_name
            pil_im.save(img_fp, format="JPEG", quality=93)
            eval_items.append(
                {
                    "item_id": item_id,
                    "source_corpus": p["corpus"],
                    "shelfmark": f"{p['corpus']} / {p['stem']}",
                    "image_path": str(img_fp).replace("\\", "/"),
                    "gt_text": gt_text,
                    "line_count": n_lines,
                    "language": args.language_label,
                    "script": args.script_label,
                    "region": args.region_label,
                    "century": args.century_label,
                    "genre": "Archival Codex / Manuscript",
                    "condition": "standard",
                }
            )
            print(f"  [Eval {len(eval_items):02d}/{len(eval_pairs)}] {p['corpus']}/{p['stem']}: {n_lines} lines, {len(gt_text.split())} words", flush=True)

        eval_manifest_fp.write_text(
            json.dumps(
                {
                    "pack_id": args.eval_pack_id,
                    "description": f"Strictly held-out {args.language_label} ({args.century_label}) pack from local HTR vault",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "script": args.script_label,
                    "item_count": len(eval_items),
                    "items": eval_items,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[Eval] Saved {args.eval_pack_id} ({len(eval_items)} folios) -> {eval_manifest_fp}", flush=True)
    else:
        existing_ev = json.loads(eval_manifest_fp.read_text(encoding="utf-8"))
        print(f"[Eval] Reusing existing {args.eval_pack_id} ({existing_ev.get('item_count', 0)} folios)", flush=True)

    # 3. Stage clean ASCII PAGE-XMLs + JPEGs for training (ironclad zero-leakage check!)
    existing_xmls = sorted(train_page_dir.glob("*.xml"))
    if existing_xmls and not args.recompile:
        total_lines = sum(len(ET.parse(xp).getroot().findall(".//{*}TextLine")) for xp in existing_xmls)
        print(f"[Train] Reusing {len(existing_xmls)} staged pages (~{total_lines} lines)", flush=True)
    else:
        for old in train_page_dir.glob("*"):
            old.unlink(missing_ok=True)
        total_lines = 0
        staged_pages = 0
        for clabel, tpairs, max_l in train_groups:
            c_lines = 0
            c_pages = 0
            for idx, p in enumerate(tpairs):
                if p["xml"].resolve() in eval_xml_set:
                    continue  # Ironclad zero-leakage guard!
                if max_l > 0 and c_lines >= max_l:
                    break
                if args.target_lines > 0 and total_lines >= args.target_lines:
                    break
                try:
                    pil_im = Image.open(p["img"]).convert("RGB")
                    safe_stem = f"{re.sub(r'[^A-Za-z0-9]+', '_', clabel)[:24]}_{idx:04d}"
                    img_name = f"{safe_stem}.jpg"
                    fixed_xml, n_lines, _gt = _rewrite_pagexml_and_extract(p["xml"], img_name, pil_im.width, pil_im.height)
                    if n_lines < 2:
                        continue
                    pil_im.save(train_page_dir / img_name, format="JPEG", quality=92)
                    (train_page_dir / f"{safe_stem}.xml").write_text(fixed_xml, encoding="utf-8")
                    c_lines += n_lines
                    c_pages += 1
                    total_lines += n_lines
                    staged_pages += 1
                except Exception as exc:
                    print(f"  [Train] skip {clabel}/{p['stem']}: {exc}", flush=True)
            print(f"  [Train] Staged {clabel}: {c_pages} pages / {c_lines} lines", flush=True)
        print(f"[Train] Total staged: {staged_pages} gold PAGE-XML pages (~{total_lines} lines)", flush=True)

    all_xmls = sorted(train_page_dir.glob("*.xml"))
    if args.skip_train or len(all_xmls) < 5:
        return

    # 4. Compile dataset.arrow & Train in WSL2 with Zen 5 BF16 + zero-padding batching
    list_fp = args.out_dir / "train_xmls.txt"
    list_fp.write_text("\n".join(windows_to_wsl_path(p.resolve()) for p in all_xmls) + "\n", encoding="utf-8")
    wsl_out = windows_to_wsl_path(args.out_dir.resolve())
    wsl_list = windows_to_wsl_path(list_fp.resolve())
    base_model = KRAKEN_MODELS[args.base_preset]["path"].replace("~/", "$HOME/")
    install_name = args.install_name if args.install_name.endswith(".mlmodel") else f"{args.install_name}.mlmodel"
    install_path = f"$HOME/kraken-models/{install_name}"
    tag = f"ft_{Path(install_name).stem}"

    arrow_fp = args.out_dir / "dataset.arrow"
    if args.recompile or not arrow_fp.exists() or arrow_fp.stat().st_size < 100_000:
        t0 = time.perf_counter()
        run_wsl(
            f"set -e; cd '{wsl_out}' && rm -f dataset.arrow && "
            f"~/kraken-venv/bin/ketos -v --workers 4 compile -f page -o dataset.arrow -F '{wsl_list}'"
        )
        print(f"[Train] Compiled dataset.arrow in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        print(f"[Train] Reusing existing {arrow_fp} ({arrow_fp.stat().st_size/1e6:.1f} MB)", flush=True)

    t1 = time.perf_counter()
    run_wsl(
        f"set -e; cd '{wsl_out}' && rm -rf '{tag}' && "
        f"~/kraken-venv/bin/ketos -d cpu --precision {args.precision} --threads {args.threads} --workers 4 -s {args.seed} "
        f'train -f binary -i "{base_model}" --resize {args.resize} --base-dir {args.base_dir} '
        f"-B {args.batch_size} --accumulate-grad-batches {args.accumulate_grad_batches} "
        f"-r {args.lr} --schedule cosine --cos-max {args.epochs} "
        f"-F {args.freq} -q fixed -N {args.epochs} -o '{tag}' dataset.arrow"
    )
    print(f"[Train] Training complete in {(time.perf_counter()-t1)/60:.1f} min", flush=True)

    tag_dir = args.out_dir / tag
    cands = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
    if not cands:
        cands = sorted(tag_dir.glob("checkpoint_*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No trained checkpoint found in {tag_dir}")
    best_wsl = windows_to_wsl_path(cands[-1].resolve())
    run_wsl(
        f'set -e; if [ -f "{install_path}" ]; then cp -n "{install_path}" "{install_path}.bak"; fi; '
        f'rm -f "{install_path}" && '
        f'~/kraken-venv/bin/ketos convert -o "{install_path}" --weights-format coreml \'{best_wsl}\' && '
        f'ls -lh "{install_path}"'
    )
    print(f"[OK] Installed specialist model {install_path} from {cands[-1].name}!", flush=True)


if __name__ == "__main__":
    main()
