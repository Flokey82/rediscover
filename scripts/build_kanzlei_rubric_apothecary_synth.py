import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.rubric_apothecary import build_kanzlei_rubric_apothecary_dataset
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_kanzlei_rubric_apothecary_2600"
ARROW_PATH = OUT_DIR / "kanzlei_rubric_apothecary_synth.arrow"
SHOWCASE_PATH = ROOT / "src/rediscover/ocr/synthetic/showcase/qc_rubric_apothecary_gallery.jpg"


def main() -> int:
    t0 = time.time()
    print(f"[1/3] Generating 2,600 commercial-safe rubric + apothecary synthetic lines -> {OUT_DIR}", flush=True)
    summary = build_kanzlei_rubric_apothecary_dataset(OUT_DIR, n_lines=2600, seed=1526, use_real_swatches=True)
    print(f"  Generated in {time.time() - t0:.1f}s: {json.dumps(summary['template_counts'])}", flush=True)
    print(f"  Gap char counts: {json.dumps(summary['gap_char_counts'], ensure_ascii=False)}", flush=True)

    # Copy QC sheet into Synth Lab showcase
    qc_src = Path(summary["qc_sheet"])
    if qc_src.exists():
        SHOWCASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(qc_src, SHOWCASE_PATH)
        print(f"  Copied showcase QC sheet -> {SHOWCASE_PATH}", flush=True)

    # Clean up preview dir
    prev = ROOT / "data/ft_kanzlei_rubric_apothecary_preview"
    if prev.exists():
        shutil.rmtree(prev, ignore_errors=True)

    # Write WSL file list & compile Kraken 7 binary .arrow on CPU (4 workers, zero GPU contention)
    print(f"[2/3] Compiling Kraken 7 binary Arrow -> {ARROW_PATH.name}", flush=True)
    imgs = sorted((OUT_DIR / "lines").glob("*.jpg"))
    lst = OUT_DIR / "files_wsl.txt"
    lst.write_text("\n".join(win_to_wsl(p) for p in imgs) + "\n", encoding="utf-8", newline="\n")
    t1 = time.time()
    rc, out = run_wsl(
        f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(ARROW_PATH)!r} -F {win_to_wsl(lst)!r}",
        timeout=900,
    )
    if rc != 0 or not ARROW_PATH.exists():
        print(f"[ERROR] ketos compile failed (rc={rc}):\n{out[-1500:]}", flush=True)
        return 1
    print(f"[3/3] DONE! {ARROW_PATH.name} ({ARROW_PATH.stat().st_size / 1e6:.1f} MB, {len(imgs)} lines) compiled in {time.time() - t1:.1f}s (total {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
