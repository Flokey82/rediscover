"""Fetch manuscript-disjoint training & held-out evaluation folios for 7 brand-new exotic & modern scripts.

Covers 7 new routes expanding Rediscover's Universal Script Router from 13 -> 20 routes (5 -> 10 script families):
  1. coptic_codex         (Coptic — DigiVatLib Vat.copt.1/9/57 train | Vat.copt.61 held-out eval)
  2. ethiopic_geez        (Ethiopic/Ge'ez — DigiVatLib Vat.et.1/2/25 train | Vat.et.35 + Wellcome MS Eth.19 eval)
  3. armenian_bolorgir    (Classical Armenian — DigiVatLib Vat.arm.1/2/3 train | Borg.arm.1 eval)
  4. slavonic_cyrillic    (Old Church Slavonic / Cyrillic — DigiVatLib Vat.slav.2/3/4 train | Borg.ill.4 eval)
  5. sanskrit_devanagari  (Sanskrit / Indic — DigiVatLib Vat.ind.1/2/5 + Borg.ind.1 train | Borg.ind.2/12 eval)
  6. persian_nastaliq     (Persian Nasta'liq — DigiVatLib Vat.pers.41 + Barb.or.104 + Wellcome b20296848/b18964618 train | Wellcome b20295339/b20299163 eval)
  7. modern_cursive_19_20c (19c-20c Modern Cursive — Wellcome b19030599/b19891672/b18627511 train | b20225994/b19909238 eval)

Every eval manuscript is 100% physically disjoint from training manuscripts (zero scribe/codex leakage).
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "data" / "corpora_htr" / "exotic_scripts_iiif"
HEADERS = {"User-Agent": "Rediscover-ExoticScripts/1.0"}


def _get_json(url: str, timeout: int = 25) -> dict | None:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:
        print(f"  [warn] manifest failed {url}: {exc}", flush=True)
        return None


def _canvas_image_url(canvas: dict, max_w: int = 1500) -> str:
    # IIIF v2
    imgs = canvas.get("images") or []
    if imgs:
        res = imgs[0].get("resource") or {}
        svc = res.get("service")
        if isinstance(svc, list) and svc:
            svc = svc[0]
        if isinstance(svc, dict):
            sid = svc.get("@id") or svc.get("id")
            if sid:
                return f"{sid.rstrip('/')}/full/{max_w},/0/default.jpg"
        return str(res.get("@id") or res.get("id") or "")
    return ""


def _download_folio(url: str, dest: Path, trim_bottom_frac: float = 0.0) -> bool:
    if dest.exists() and dest.stat().st_size > 25_000:
        return True
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
        if len(raw) < 25_000:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        img = cv2.imread(str(dest))
        if img is None or min(img.shape[:2]) < 400:
            dest.unlink(missing_ok=True)
            return False
        if trim_bottom_frac > 0.0:
            img = img[: int(img.shape[0] * (1.0 - trim_bottom_frac)), :]
            cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return True
    except Exception:
        dest.unlink(missing_ok=True)
        return False


def fetch_source(route: str, split: str, ms_id: str, manifest_url: str, n_pages: int, trim_bottom: float = 0.0) -> list[dict]:
    m = _get_json(manifest_url)
    if not m or not m.get("sequences"):
        return []
    canvases = m["sequences"][0].get("canvases") or []
    total = len(canvases)
    if total < 4:
        return []
    # Skip front/back flyleaves & bindings (sample cleanly from interior 18%..82%)
    lo = max(2, int(total * 0.18))
    hi = max(lo + 1, min(total - 2, int(total * 0.82)))
    span = hi - lo
    if n_pages == 1:
        idxs = [lo + span // 2]
    else:
        idxs = sorted({lo + int(i * span / max(1, n_pages - 1)) for i in range(n_pages)})

    saved: list[dict] = []
    for idx in idxs:
        c = canvases[min(idx, total - 1)]
        img_url = _canvas_image_url(c)
        if not img_url:
            continue
        dest = OUT_ROOT / split / route / f"{ms_id}_c{idx:04d}.jpg"
        ok = _download_folio(img_url, dest, trim_bottom_frac=trim_bottom)
        if ok:
            saved.append(
                {
                    "route": route,
                    "split": split,
                    "ms_id": ms_id,
                    "canvas_idx": idx,
                    "manifest_url": manifest_url,
                    "image_path": dest.relative_to(REPO).as_posix(),
                }
            )
    print(f"  [{split:5s}] {route:22s} | {ms_id:20s} -> {len(saved)}/{len(idxs)} folios", flush=True)
    return saved


# Strictly manuscript-disjoint train vs eval sources!
SPECS: list[tuple[str, str, str, str, int, float]] = [
    # 1. Coptic
    ("coptic_codex", "train", "vat_copt_1", "https://digi.vatlib.it/iiif/MSS_Vat.copt.1/manifest.json", 7, 0.06),
    ("coptic_codex", "train", "vat_copt_9", "https://digi.vatlib.it/iiif/MSS_Vat.copt.9/manifest.json", 7, 0.06),
    ("coptic_codex", "train", "vat_copt_57", "https://digi.vatlib.it/iiif/MSS_Vat.copt.57/manifest.json", 7, 0.06),
    ("coptic_codex", "eval", "vat_copt_61", "https://digi.vatlib.it/iiif/MSS_Vat.copt.61/manifest.json", 6, 0.06),
    # 2. Ethiopic (Ge'ez)
    ("ethiopic_geez", "train", "vat_et_1", "https://digi.vatlib.it/iiif/MSS_Vat.et.1/manifest.json", 8, 0.06),
    ("ethiopic_geez", "train", "vat_et_2", "https://digi.vatlib.it/iiif/MSS_Vat.et.2/manifest.json", 6, 0.06),
    ("ethiopic_geez", "train", "vat_et_25", "https://digi.vatlib.it/iiif/MSS_Vat.et.25/manifest.json", 8, 0.06),
    ("ethiopic_geez", "eval", "vat_et_35", "https://digi.vatlib.it/iiif/MSS_Vat.et.35/manifest.json", 4, 0.06),
    ("ethiopic_geez", "eval", "wellcome_eth19", "https://iiif.wellcomecollection.org/presentation/v2/b24724476", 4, 0.0),
    # 3. Classical Armenian (Bolorgir / Erkatagir)
    ("armenian_bolorgir", "train", "vat_arm_1", "https://digi.vatlib.it/iiif/MSS_Vat.arm.1/manifest.json", 8, 0.06),
    ("armenian_bolorgir", "train", "vat_arm_2", "https://digi.vatlib.it/iiif/MSS_Vat.arm.2/manifest.json", 6, 0.06),
    ("armenian_bolorgir", "train", "vat_arm_3", "https://digi.vatlib.it/iiif/MSS_Vat.arm.3/manifest.json", 8, 0.06),
    ("armenian_bolorgir", "eval", "borg_arm_1", "https://digi.vatlib.it/iiif/MSS_Borg.arm.1/manifest.json", 6, 0.06),
    # 4. Old Church Slavonic / Historic Cyrillic
    ("slavonic_cyrillic", "train", "vat_slav_2", "https://digi.vatlib.it/iiif/MSS_Vat.slav.2/manifest.json", 8, 0.06),
    ("slavonic_cyrillic", "train", "vat_slav_3", "https://digi.vatlib.it/iiif/MSS_Vat.slav.3/manifest.json", 7, 0.06),
    ("slavonic_cyrillic", "train", "vat_slav_4", "https://digi.vatlib.it/iiif/MSS_Vat.slav.4/manifest.json", 8, 0.06),
    ("slavonic_cyrillic", "eval", "borg_ill_4", "https://digi.vatlib.it/iiif/MSS_Borg.ill.4/manifest.json", 6, 0.06),
    # 5. Sanskrit / Indic Devanagari
    ("sanskrit_devanagari", "train", "vat_ind_1", "https://digi.vatlib.it/iiif/MSS_Vat.ind.1/manifest.json", 7, 0.06),
    ("sanskrit_devanagari", "train", "vat_ind_2", "https://digi.vatlib.it/iiif/MSS_Vat.ind.2/manifest.json", 7, 0.06),
    ("sanskrit_devanagari", "train", "vat_ind_5", "https://digi.vatlib.it/iiif/MSS_Vat.ind.5/manifest.json", 6, 0.06),
    ("sanskrit_devanagari", "train", "borg_ind_1", "https://digi.vatlib.it/iiif/MSS_Borg.ind.1/manifest.json", 6, 0.06),
    ("sanskrit_devanagari", "eval", "borg_ind_2", "https://digi.vatlib.it/iiif/MSS_Borg.ind.2/manifest.json", 4, 0.06),
    ("sanskrit_devanagari", "eval", "borg_ind_12", "https://digi.vatlib.it/iiif/MSS_Borg.ind.12/manifest.json", 4, 0.06),
    # 6. Persian Nasta'liq (Vatican + Wellcome Medical)
    ("persian_nastaliq", "train", "vat_pers_41", "https://digi.vatlib.it/iiif/MSS_Vat.pers.41/manifest.json", 8, 0.06),
    ("persian_nastaliq", "train", "barb_or_104", "https://digi.vatlib.it/iiif/MSS_Barb.or.104/manifest.json", 8, 0.06),
    ("persian_nastaliq", "train", "wellcome_per_414", "https://iiif.wellcomecollection.org/presentation/v2/b20296848", 6, 0.0),
    ("persian_nastaliq", "train", "wellcome_per_poems", "https://iiif.wellcomecollection.org/presentation/v2/b18964618", 6, 0.0),
    ("persian_nastaliq", "eval", "wellcome_per_qanuncha", "https://iiif.wellcomecollection.org/presentation/v2/b20295339", 4, 0.0),
    ("persian_nastaliq", "eval", "wellcome_per_almanac", "https://iiif.wellcomecollection.org/presentation/v2/b20299163", 4, 0.0),
    # 7. Modern 19th-20th c. Cursive Notebooks & Correspondence (Wellcome Archive)
    ("modern_cursive_19_20c", "train", "wellcome_salpetriere", "https://iiif.wellcomecollection.org/presentation/v2/b19030599", 8, 0.0),
    ("modern_cursive_19_20c", "train", "wellcome_daily_nb", "https://iiif.wellcomecollection.org/presentation/v2/b19891672", 8, 0.0),
    ("modern_cursive_19_20c", "train", "wellcome_alexander", "https://iiif.wellcomecollection.org/presentation/v2/b18627511", 8, 0.0),
    ("modern_cursive_19_20c", "eval", "wellcome_haldane_nb", "https://iiif.wellcomecollection.org/presentation/v2/b20225994", 4, 0.0),
    ("modern_cursive_19_20c", "eval", "wellcome_haldane_let", "https://iiif.wellcomecollection.org/presentation/v2/b19909238", 4, 0.0),
]


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_items: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_source, *sp) for sp in SPECS]
        for fut in futs:
            all_items.extend(fut.result())

    manifest = {
        "n_total": len(all_items),
        "n_train": sum(1 for x in all_items if x["split"] == "train"),
        "n_eval": sum(1 for x in all_items if x["split"] == "eval"),
        "items": all_items,
    }
    mf_path = OUT_ROOT / "manifest.json"
    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Fetched {manifest['n_total']} folios (train={manifest['n_train']}, eval={manifest['n_eval']}) -> {mf_path}", flush=True)


if __name__ == "__main__":
    main()
