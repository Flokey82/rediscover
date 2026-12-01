"""Compile Muharaf PAGE-XMLs, train balanced `arabic_documentary_ft v5`, and train gold-only `blla_archival_ft`."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path


def run_wsl(cmd: str) -> None:
    print(f"[WSL] {cmd[:240]}{'...' if len(cmd) > 240 else ''}", flush=True)
    subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--muharaf-manifest", type=Path, default=Path("data/ft_arabic_muharaf/muharaf_manifest.json"))
    ap.add_argument("--v4-dir", type=Path, default=Path("data/ft_arabic_doc_v4"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/ft_arabic_doc_v5"))
    ap.add_argument("--max-muharaf-pages", type=int, default=420, help="Stratified cap on Muharaf pages so Genizah+RASAM stay balanced")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--train-blla", action="store_true", help="Also train clean gold-only blla_archival_ft baseline segmenter")
    ap.add_argument("--blla-epochs", type=int, default=8)
    args = ap.parse_args()

    if not args.muharaf_manifest.exists():
        raise FileNotFoundError(f"Muharaf manifest not found: {args.muharaf_manifest}")

    mf = json.loads(args.muharaf_manifest.read_text(encoding="utf-8"))
    pages = mf.get("pages") or []
    print(f"[v5] Muharaf manifest loaded: {len(pages)} paired gold PAGE-XML pages", flush=True)
    if len(pages) < 20:
        raise RuntimeError(f"Too few Muharaf paired pages: {len(pages)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    shuffled = list(pages)
    rng.shuffle(shuffled)
    chosen = shuffled[: args.max_muharaf_pages]
    print(
        f"[v5] Selected {len(chosen)}/{len(pages)} Muharaf pages "
        f"(~{sum(p.get('nonempty', 0) for p in chosen)} gold lines) for balanced Arabic v5 HTR",
        flush=True,
    )

    # Write WSL paths list for ketos compile -t <list>
    muh_list_fp = args.out_dir / "muharaf_htr_xmls.txt"
    muh_wsl_lines = [windows_to_wsl_path(Path(p["xml"]).resolve()) for p in chosen]
    muh_list_fp.write_text("\n".join(muh_wsl_lines) + "\n", encoding="utf-8")

    # 1. Compile muharaf.arrow in WSL2
    muh_arrow = args.out_dir / "muharaf.arrow"
    if not muh_arrow.exists():
        wsl_out = windows_to_wsl_path(args.out_dir.resolve())
        wsl_list = windows_to_wsl_path(muh_list_fp.resolve())
        t0 = time.perf_counter()
        run_wsl(
            f"set -e; cd '{wsl_out}' && "
            f"~/kraken-venv/bin/ketos -v --workers 4 compile -f page -o muharaf.arrow "
            f"-F '{wsl_list}'"
        )
        print(f"[v5] Compiled muharaf.arrow in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Train arabic_documentary_ft v5 warm-started from v4 on balanced (pgp x2 + rasam + muharaf)
    pgp_arrow = (args.v4_dir / "pgp.arrow").resolve()
    rasam_arrow = (args.v4_dir / "rasam.arrow").resolve()
    assert pgp_arrow.exists() and rasam_arrow.exists(), "Missing v4 pgp.arrow or rasam.arrow"

    wsl_out = windows_to_wsl_path(args.out_dir.resolve())
    wsl_pgp = windows_to_wsl_path(pgp_arrow)
    wsl_rasam = windows_to_wsl_path(rasam_arrow)
    wsl_muh = windows_to_wsl_path(muh_arrow.resolve())
    install_path = "$HOME/kraken-models/arabic_documentary_ft.mlmodel"

    # Backup v4 cleanly before overwriting!
    run_wsl(f"if [ -f {install_path} ] && [ ! -f {install_path}.v4.bak ]; then cp {install_path} {install_path}.v4.bak; fi")

    tag = "ft_arabic_v5"
    t_tr = time.perf_counter()
    run_wsl(
        f"set -e; cd '{wsl_out}' && "
        f"~/kraken-venv/bin/ketos -d cpu --threads {args.threads} --workers 4 -s 42 "
        f"train -f binary -i {install_path} --resize union --base-dir R "
        f"-B {args.batch_size} -r {args.lr} --schedule cosine --cos-max {args.epochs} "
        f"-q fixed -N {args.epochs} -o {tag} "
        f"'{wsl_pgp}' '{wsl_pgp}' '{wsl_rasam}' '{wsl_muh}'"
    )
    print(f"[v5] Training finished in {(time.perf_counter()-t_tr)/60:.1f} min", flush=True)

    tag_dir = args.out_dir / tag
    cands = sorted(tag_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
    if not cands:
        cands = sorted(tag_dir.glob("checkpoint_*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No trained v5 checkpoint found in {tag_dir}")
    best_wsl = windows_to_wsl_path(cands[-1].resolve())
    run_wsl(
        f"set -e; rm -f {install_path} && "
        f"~/kraken-venv/bin/ketos convert -o {install_path} --weights-format coreml '{best_wsl}' && "
        f"ls -lh {install_path}"
    )
    print(f"[v5] Installed new arabic_documentary_ft.mlmodel (v5) from {cands[-1].name}!", flush=True)

    # 3. Optional clean 100%-gold-only blla_archival_ft baseline segmenter (RASAM + Muharaf complete PAGE-XMLs)
    if args.train_blla:
        blla_dir = args.out_dir / "blla_archival_ft"
        blla_dir.mkdir(parents=True, exist_ok=True)
        rasam_xmls = sorted((args.v4_dir / "rasam_page").glob("*.xml"))
        # Strictly 100%-complete gold-segmented pages only (RASAM unseen + 220 Muharaf pages)
        gold_seg_xmls = [windows_to_wsl_path(p.resolve()) for p in rasam_xmls] + [
            windows_to_wsl_path(Path(p["xml"]).resolve()) for p in chosen[:220]
        ]
        seg_list_fp = blla_dir / "gold_seg_xmls.txt"
        seg_list_fp.write_text("\n".join(gold_seg_xmls) + "\n", encoding="utf-8")
        wsl_blla = windows_to_wsl_path(blla_dir.resolve())
        wsl_seg_list = windows_to_wsl_path(seg_list_fp.resolve())
        blla_out = "$HOME/kraken-models/blla_archival_ft.mlmodel"
        print(f"\n[blla] Training gold-only blla_archival_ft on {len(gold_seg_xmls)} complete PAGE-XML pages...", flush=True)
        run_wsl(
            f'set -e; cd \'{wsl_blla}\' && '
            f'BLLA_BASE="$(~/kraken-venv/bin/python -c \'import kraken, pathlib; print(pathlib.Path(kraken.__file__).parent / "blla.mlmodel")\')" && '
            f'~/kraken-venv/bin/ketos -d cpu --threads {args.threads} --workers 4 -s 42 '
            f'segtrain -f page -i "$BLLA_BASE" --resize union '
            f"-r 2e-4 --schedule cosine --cos-max {args.blla_epochs} "
            f"-q fixed -N {args.blla_epochs} -o seg_v1 -t '{wsl_seg_list}'"
        )
        seg_dir = blla_dir / "seg_v1"
        scands = sorted(seg_dir.glob("best_*.safetensors"), key=lambda p: p.stat().st_mtime)
        if not scands:
            scands = sorted(seg_dir.glob("checkpoint_*.ckpt"), key=lambda p: p.stat().st_mtime)
        if scands:
            sb_wsl = windows_to_wsl_path(scands[-1].resolve())
            run_wsl(
                f"set -e; rm -f {blla_out} && "
                f"~/kraken-venv/bin/ketos convert -o {blla_out} --weights-format coreml '{sb_wsl}' && "
                f"ls -lh {blla_out}"
            )
            print(f"[blla] Installed clean gold-only {blla_out}!", flush=True)


if __name__ == "__main__":
    main()
