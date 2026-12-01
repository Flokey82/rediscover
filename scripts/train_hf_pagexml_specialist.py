"""Zero-leakage Hugging Face PAGE-XML Specialist Trainer + Held-Out Gold Eval Pack Builder.

Downloads strictly disjoint archival folders from `dh-unibe/*` PAGE-XML parquet datasets:
  1. Reserves disjoint held-out folders FIRST to build `data/eval/packs/<eval_pack>/manifest.json` (`Gold-12`).
  2. Extracts gold JPEG + normalized PAGE-XML pages from strictly separate training folders up to `--target-lines`.
  3. Compiles `dataset.arrow`, fine-tunes Kraken via WSL2 `ketos train`, converts to CoreML `.mlmodel`, and installs.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
from PIL import Image

from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, windows_to_wsl_path


def _extract_pagexml_text_and_fix_filename(xml_str: str, img_filename: str, img_w: int, img_h: int) -> tuple[str, int, str]:
    """Return `(fixed_xml_str, nonempty_line_count, full_gt_text)` or `('', 0, '')` if invalid/blank."""
    if not xml_str or not xml_str.strip():
        return "", 0, ""
    try:
        root = ET.fromstring(xml_str)
    except Exception:
        return "", 0, ""
    ns_uri = ""
    if root.tag.startswith("{"):
        ns_uri = root.tag[1:].split("}")[0]
        ET.register_namespace("", ns_uri)
    ns = f"{{{ns_uri}}}" if ns_uri else ""

    page_el = root.find(f".//{ns}Page")
    if page_el is None:
        return "", 0, ""
    page_el.attrib["imageFilename"] = img_filename
    page_el.attrib["imageWidth"] = str(img_w)
    page_el.attrib["imageHeight"] = str(img_h)

    gt_lines: list[str] = []
    for tl in root.findall(f".//{ns}TextLine"):
        bl = tl.find(f"{ns}Baseline")
        u = tl.find(f".//{ns}TextEquiv/{ns}Unicode")
        txt = (u.text or "").strip() if u is not None else ""
        if txt and bl is not None and (bl.attrib.get("points") or "").strip():
            gt_lines.append(txt)
    if not gt_lines:
        return "", 0, ""
    fixed_xml = ET.tostring(root, encoding="unicode", xml_declaration=True)
    return fixed_xml, len(gt_lines), "\n".join(gt_lines)


def _list_hf_folders(repo: str) -> list[str]:
    r = httpx.get(f"https://huggingface.co/api/datasets/{repo}/tree/main/data/train", timeout=25.0)
    r.raise_for_status()
    return [f["path"] for f in r.json() if f.get("type") == "directory"]


def _get_folder_parquets(repo: str, folder_path: str, max_mb: float = 28.0) -> list[tuple[str, float]]:
    enc = "/".join(urllib.parse.quote(s) for s in folder_path.split("/"))
    r = httpx.get(f"https://huggingface.co/api/datasets/{repo}/tree/main/{enc}", timeout=20.0)
    if r.status_code != 200:
        return []
    out = []
    for f in r.json():
        p = str(f.get("path") or "")
        sz_mb = float(f.get("size") or 0) / 1e6
        if p.endswith(".parquet") and 0.1 < sz_mb <= max_mb:
            out.append((p, sz_mb))
    return out


def _download_parquet(repo: str, rel_path: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    enc = "/".join(urllib.parse.quote(s) for s in rel_path.split("/"))
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{enc}"
    tmp = dest.with_suffix(".parquet.tmp")
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=20.0)) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
    tmp.replace(dest)
    return dest


def _extract_pil(val: Any) -> Image.Image | None:
    if isinstance(val, dict) and val.get("bytes"):
        return Image.open(io.BytesIO(val["bytes"])).convert("RGB")
    if isinstance(val, (bytes, bytearray)):
        return Image.open(io.BytesIO(val)).convert("RGB")
    return None


def run_wsl(cmd: str) -> None:
    print(f"[WSL] {cmd[:240]}{'...' if len(cmd) > 240 else ''}", flush=True)
    subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--eval-pack-id", required=True)
    ap.add_argument("--eval-count", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--install-name", required=True)
    ap.add_argument("--base-preset", default="latin_catmus")
    ap.add_argument("--script-label", default="european")
    ap.add_argument("--language-label", default="Early New High German")
    ap.add_argument("--region-label", default="Switzerland / Germany")
    ap.add_argument("--century-label", default="16th-17th c.")
    ap.add_argument("--target-lines", type=int, default=4500)
    ap.add_argument("--max-shard-mb", type=float, default=26.0)
    ap.add_argument("--epochs", type=int, default=5)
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
    pq_cache = args.out_dir / "parquet_cache"
    train_page_dir = args.out_dir / "train_page"
    train_page_dir.mkdir(parents=True, exist_ok=True)

    eval_pack_dir = data_root / "eval" / "packs" / args.eval_pack_id
    eval_imgs_dir = eval_pack_dir / "imgs"
    eval_imgs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Check existing staged eval & train data before calling HF API
    eval_manifest_fp = eval_pack_dir / "manifest.json"
    eval_items: list[dict[str, Any]] = []
    if eval_manifest_fp.exists():
        eval_items = json.loads(eval_manifest_fp.read_text(encoding="utf-8")).get("items") or []
        print(f"[Eval] Existing {args.eval_pack_id} has {len(eval_items)} items.", flush=True)

    existing_xmls = sorted(train_page_dir.glob("*.xml"))
    total_lines = 0
    for xp in existing_xmls:
        try:
            root = ET.parse(xp).getroot()
            total_lines += len(root.findall(".//{*}TextLine"))
        except Exception:
            pass
    print(f"[Train] Existing staged pages={len(existing_xmls)} (~{total_lines} lines), target={args.target_lines}", flush=True)

    eval_pool: list[str] = []
    train_pool: list[str] = []
    if len(eval_items) < args.eval_count or total_lines < args.target_lines:
        print(f"=== Fetching folder index from {args.repo} ===", flush=True)
        folders = _list_hf_folders(args.repo)
        rng = random.Random(args.seed)
        rng.shuffle(folders)
        print(f"Found {len(folders)} archival folders (shuffled with seed={args.seed})", flush=True)
        # Strictly partition archival folders: first 60 candidate folders reserved EXCLUSIVELY for eval!
        eval_pool = folders[:60]
        train_pool = folders[60:]

    # Build strictly disjoint Gold Eval Pack (1 page per unseen archival folder!)

    eval_used_folders: set[str] = {str(it.get("folder") or "") for it in eval_items}
    if len(eval_items) < args.eval_count:
        print(f"[Eval] Building {args.eval_pack_id} (target {args.eval_count} pages from disjoint folders)...", flush=True)
        for fld in eval_pool:
            if len(eval_items) >= args.eval_count:
                break
            fname = fld.split("/")[-1]
            if fname in eval_used_folders:
                continue
            pqs = _get_folder_parquets(args.repo, fld, max_mb=args.max_shard_mb)
            if not pqs:
                continue
            pq_rel, _sz = pqs[0]
            local_pq = pq_cache / f"eval_{re.sub(r'[^A-Za-z0-9_.-]+', '_', fname)}.parquet"
            try:
                _download_parquet(args.repo, pq_rel, local_pq)
                tbl = pq.read_table(local_pq, columns=["image", "xml_content"])
            except Exception as exc:
                print(f"  [Eval] skip {fname}: {exc}", flush=True)
                continue
            for r_i in range(tbl.num_rows):
                pil_im = _extract_pil(tbl["image"][r_i].as_py())
                xml_s = str(tbl["xml_content"][r_i].as_py() or "")
                if pil_im is None or not xml_s:
                    continue
                item_id = f"{args.eval_pack_id}_{re.sub(r'[^A-Za-z0-9_]+', '_', fname)}_{r_i}"
                img_name = f"{item_id}.jpg"
                fixed_xml, n_lines, gt_text = _extract_pagexml_text_and_fix_filename(xml_s, img_name, pil_im.width, pil_im.height)
                if n_lines < 5 or len(gt_text.split()) < 20:
                    continue
                img_fp = eval_imgs_dir / img_name
                pil_im.save(img_fp, format="JPEG", quality=93)
                eval_items.append(
                    {
                        "item_id": item_id,
                        "folder": fname,
                        "shelfmark": f"{fname} (p.{r_i + 1})",
                        "image_path": str(img_fp).replace("\\", "/"),
                        "gt_text": gt_text,
                        "line_count": n_lines,
                        "language": args.language_label,
                        "script": args.script_label,
                        "region": args.region_label,
                        "century": args.century_label,
                        "genre": "Archival Charter / Register",
                        "condition": "standard",
                    }
                )
                eval_used_folders.add(fname)
                print(f"  [Eval {len(eval_items):02d}/{args.eval_count}] {fname} (p.{r_i+1}): {n_lines} lines, {len(gt_text.split())} words", flush=True)
                break

        eval_manifest_fp.write_text(
            json.dumps(
                {
                    "pack_id": args.eval_pack_id,
                    "description": f"Held-out zero-leakage {args.language_label} ({args.century_label}) pack from {args.repo}",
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

    # 2. Extract training gold PAGE-XMLs from strictly disjoint train_pool until target_lines reached
    staged_pages = len(existing_xmls)
    for fld in train_pool:
        if total_lines >= args.target_lines:
            break
        fname = fld.split("/")[-1]
        if fname in eval_used_folders:
            continue  # Ironclad zero-leakage guard!
        safe_f = re.sub(r"[^A-Za-z0-9_]+", "_", fname)
        if list(train_page_dir.glob(f"{safe_f}_*.xml")):
            continue
        pqs = _get_folder_parquets(args.repo, fld, max_mb=args.max_shard_mb)
        if not pqs:
            continue
        pq_rel, _sz = pqs[0]
        local_pq = pq_cache / f"tr_{safe_f}.parquet"
        try:
            _download_parquet(args.repo, pq_rel, local_pq)
            tbl = pq.read_table(local_pq, columns=["image", "xml_content"])
        except Exception as exc:
            print(f"  [Train] skip {fname}: {exc}", flush=True)
            continue
        added_here = 0
        for r_i in range(tbl.num_rows):
            if total_lines >= args.target_lines:
                break
            pil_im = _extract_pil(tbl["image"][r_i].as_py())
            xml_s = str(tbl["xml_content"][r_i].as_py() or "")
            if pil_im is None or not xml_s:
                continue
            stem = f"{safe_f}_p{r_i:02d}"
            img_name = f"{stem}.jpg"
            fixed_xml, n_lines, _gt = _extract_pagexml_text_and_fix_filename(xml_s, img_name, pil_im.width, pil_im.height)
            if n_lines < 2:
                continue
            pil_im.save(train_page_dir / img_name, format="JPEG", quality=92)
            (train_page_dir / f"{stem}.xml").write_text(fixed_xml, encoding="utf-8")
            total_lines += n_lines
            staged_pages += 1
            added_here += n_lines
        if added_here > 0:
            print(f"  [Train] +{added_here:3d} lines from {fname} -> total {staged_pages} pages / {total_lines} lines", flush=True)
        # Clean up cached parquet immediately to keep disk footprint lean
        local_pq.unlink(missing_ok=True)

    all_xmls = sorted(train_page_dir.glob("*.xml"))
    print(f"[Train] Ready to compile {len(all_xmls)} gold PAGE-XML pages (~{total_lines} lines)", flush=True)
    if args.skip_train or len(all_xmls) < 10:
        return

    # 3. Compile Arrow & Train in WSL2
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
        f'train -f binary -i "{base_model}" --resize union --base-dir L '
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
        raise FileNotFoundError(f"No checkpoint found in {tag_dir}")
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
