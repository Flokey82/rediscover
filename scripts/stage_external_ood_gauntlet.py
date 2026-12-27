"""Stage 9 Completely Unseen External Ground-Truth Benchmarks (Zero-Shot Reality-Check Gauntlet).

Downloads strictly compact, bounded evaluation splits (~650 MB total) into
`data/eval/external_ood_gauntlet_20261227/` with explicit license metadata (`eval_only` vs
`commercial_safe_train_candidate`):
  1. `bentham_en_19c`          — `dronefreak/Bentham-HTR` (`CC-BY-4.0`, 18c-19c English HW)
  2. `iam_en_20c`              — `Teklia/IAM-line` (`eval_only` academic NC, 20c English HW)
  3. `rimes_fr_20c`            — `Teklia/RIMES-2011-line` (`eval_only`, 20c French letters)
  4. `khatt_ar_hw`             — `Teklia/KHATT_v1.0` (`eval_only`, modern Arabic HW)
  5. `typewriter_ussr_20c`     — `technocreep/ussr_typewriter_ocr_bench` (`eval_only`, 20c Cyrillic typewriter)
  6. `fraktur_impresso_eu`     — `impresso-project/frakturline-testset` (`CC-BY-NC-4.0` eval-only, 300 EU Fraktur lines)
  7. `rasm2019_bl_arabic_sci`  — Zenodo `19354570` `RASM2019.tar.gz` (`CC-BY-SA-4.0`, BL Medieval Arabic Science PAGE-XML)
  8. `paderov_czech_15c`       — Zenodo `7467034` (`CC-BY-4.0`, 1432-1435 Bohemian Czech Gothic Bible PAGE-XML)
  9. `read2016_bozen_habsburg` — Zenodo `218236` `PublicData.tgz` (`CC-BY-4.0`, 15c-19c Habsburg Tyrol Bozen PAGE-XML)
"""
from __future__ import annotations

import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/eval/external_ood_gauntlet_20261227"
OUT.mkdir(parents=True, exist_ok=True)


def _dl_url(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"  [CACHED] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"  [DL] {url} -> {dst.name}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "RediscoverOODGauntlet/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dst)
    print(f"  [OK] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dst


def _dl_hf(repo: str, filename: str, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    local = Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_dir=str(dst_dir)))
    print(f"  [HF OK] {repo}/{filename} -> {local.name} ({local.stat().st_size / 1e6:.2f} MB)", flush=True)
    return local


def main() -> int:
    manifest: dict[str, dict] = {}

    # 1-5. Compact HF Hub Parquet Test Splits
    hf_specs = [
        ("bentham_en_19c", "dronefreak/Bentham-HTR", "default/test-00000.parquet", "CC-BY-4.0", True, "18c-19c English handwritten manuscripts (Jeremy Bentham)"),
        ("iam_en_20c", "Teklia/IAM-line", "data/test.parquet", "Academic-NC (eval-only)", False, "20c modern English unconstrained handwriting"),
        ("rimes_fr_20c", "Teklia/RIMES-2011-line", "data/test.parquet", "Academic-Eval (eval-only)", False, "20c modern French handwritten correspondence"),
        ("khatt_ar_hw", "Teklia/KHATT_v1.0", "data/test-00000-of-00001.parquet", "Academic-Eval (eval-only)", False, "Modern unconstrained Arabic handwriting"),
        ("typewriter_ussr_20c", "technocreep/ussr_typewriter_ocr_bench", "data/train-00000-of-00001.parquet", "Unstated (eval-only)", False, "20c archival Cyrillic typewriter lines"),
    ]
    for key, repo, fn, lic, comm, desc in hf_specs:
        print(f"\n=== Staging {key} ({repo}) ===", flush=True)
        try:
            p = _dl_hf(repo, fn, OUT / key)
            manifest[key] = {"type": "hf_parquet", "repo": repo, "path": str(p.relative_to(ROOT)), "license": lic, "commercial_safe": comm, "desc": desc}
        except Exception as e:
            print(f"  [WARN] {key} failed: {e}", flush=True)

    # 6. European German/French/Lux Historical Fraktur (`impresso-project/frakturline-testset`, 250 lines!)
    print("\n=== Staging fraktur_impresso_eu ===", flush=True)
    try:
        fdir = OUT / "fraktur_impresso_eu"
        meta_p = _dl_hf("impresso-project/frakturline-testset", "metadata.jsonl", fdir)
        rows = [json.loads(ln) for ln in meta_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Pick 250 diverse fraktur lines (filter fraktur subset first!)
        frak = [r for r in rows if "fraktur" in str(r.get("file_name", "")).lower()] or rows
        step = max(1, len(frak) // 250)
        picked = frak[::step][:250]
        downloaded = []
        for r in picked:
            rel = r.get("file_name")
            if not rel:
                continue
            try:
                lp = Path(hf_hub_download(repo_id="impresso-project/frakturline-testset", filename=rel, repo_type="dataset", local_dir=str(fdir)))
                downloaded.append({"file": str(lp.relative_to(ROOT)), "text": r.get("text") or r.get("transcription") or r.get("gt") or "", "meta": {k: v for k, v in r.items() if k != "file_name"}})
            except Exception:
                continue
        (fdir / "eval_subset_250.json").write_text(json.dumps(downloaded, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [OK] fraktur_impresso_eu: {len(downloaded)} Fraktur lines staged", flush=True)
        manifest["fraktur_impresso_eu"] = {"type": "line_json", "repo": "impresso-project/frakturline-testset", "path": str((fdir / "eval_subset_250.json").relative_to(ROOT)), "license": "CC-BY-NC-4.0", "commercial_safe": False, "desc": "Historical European German/French/Luxembourgish Fraktur newspapers"}
    except Exception as e:
        print(f"  [WARN] fraktur_impresso_eu failed: {e}", flush=True)

    # 7. Zenodo 19354570 — RASM 2019 British Library Medieval Arabic Scientific & Medical MSS (`CC-BY-SA-4.0`, 39.5 MB!)
    print("\n=== Staging rasm2019_bl_arabic_sci (Zenodo 19354570) ===", flush=True)
    try:
        rdir = OUT / "rasm2019_bl_arabic_sci"
        tgz = _dl_url("https://zenodo.org/api/records/19354570/files/RASM2019.tar.gz/content", rdir / "RASM2019.tar.gz")
        ext = rdir / "extracted"
        if not ext.exists():
            ext.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(ext)
        manifest["rasm2019_bl_arabic_sci"] = {"type": "pagexml_dir", "zenodo_id": 19354570, "path": str(ext.relative_to(ROOT)), "license": "CC-BY-SA-4.0", "commercial_safe": True, "desc": "British Library Medieval Arabic Scientific & Medical Manuscripts (RASM 2019)"}
    except Exception as e:
        print(f"  [WARN] rasm2019 failed: {e}", flush=True)

    # 8. Zenodo 7467034 — Padeřov Bible 1432-1435 Medieval Bohemian Czech Gothic (`CC-BY-4.0`, 76.3 MB!)
    print("\n=== Staging paderov_czech_15c (Zenodo 7467034) ===", flush=True)
    try:
        pdir = OUT / "paderov_czech_15c"
        rec = json.loads(urllib.request.urlopen(urllib.request.Request("https://zenodo.org/api/records/7467034", headers={"User-Agent": "Rediscover/1.0"}), timeout=30).read().decode())
        f0 = rec["files"][0]
        zp = _dl_url(f0["links"]["self"], pdir / "paderov.zip")
        ext = pdir / "extracted"
        if not ext.exists():
            ext.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(ext)
        manifest["paderov_czech_15c"] = {"type": "pagexml_dir", "zenodo_id": 7467034, "path": str(ext.relative_to(ROOT)), "license": "CC-BY-4.0", "commercial_safe": True, "desc": "Medieval Bohemian/Czech Gothic Manuscript (Padeřov Bible, 1432-1435)"}
    except Exception as e:
        print(f"  [WARN] paderov_czech_15c failed: {e}", flush=True)

    # 9. Zenodo 218236 — READ 2016 Bozen Habsburg Tyrol Ratsprotokolle (`CC-BY-4.0`, 493 MB!)
    print("\n=== Staging read2016_bozen_habsburg (Zenodo 218236) ===", flush=True)
    try:
        bdir = OUT / "read2016_bozen_habsburg"
        tgz = _dl_url("https://zenodo.org/api/records/218236/files/PublicData.tgz/content", bdir / "PublicData.tgz")
        ext = bdir / "extracted"
        if not ext.exists():
            ext.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz, "r:gz") as tf:
                # Extract ONLY the held-out Test/Validation subset (plus first 25 pages if no split) to keep disk tidy!
                members = tf.getmembers()
                test_m = [m for m in members if any(k in m.name.lower() for k in ("test", "val", "eval"))]
                pick = test_m if len(test_m) >= 10 else members
                tf.extractall(ext, members=pick)
        manifest["read2016_bozen_habsburg"] = {"type": "pagexml_dir", "zenodo_id": 218236, "path": str(ext.relative_to(ROOT)), "license": "CC-BY-4.0", "commercial_safe": True, "desc": "Habsburg Tyrol / Stadtarchiv Bozen 15c-19c Ratsprotokolle (READ 2016)"}
    except Exception as e:
        print(f"  [WARN] read2016_bozen_habsburg failed: {e}", flush=True)

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Staged {len(manifest)}/9 external unseen benchmarks -> {OUT / 'manifest.json'} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
