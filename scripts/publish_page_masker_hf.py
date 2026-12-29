"""Package and publish Rediscover's Archival Page-Masking Model (v3) to Hugging Face.

Publishes strictly open-provenance weights (trained 100% on PDM 1.0 + CC-BY-4.0 scans;
ZERO restricted TNA Prize Papers or Cairo Genizah images in training or showcase):
  - Standalone Hub repo: `frohrweck/archival-page-masker`
  - Commercial-safe suite mirror: `frohrweck/rediscover-models` (`preprocessing/archival_page_masker_v3.onnx`)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.page_masker import ArchivalPageMasker

ROOT = Path(__file__).resolve().parents[1]


def build_pdm_showcase(masker: ArchivalPageMasker, dest: Path) -> None:
    """Build a 3-panel 100% open-license showcase (UB Heidelberg PDM 1.0 + Bavarikon PDM 1.0 + Wellcome CC-BY-4.0)."""
    picks = [
        ("UB Heidelberg cpg272 (PDM 1.0)", next((ROOT / "data/corpora_htr/ludwig_v_medizin_cpg261_272/cpg272/images").glob("c005*.jpg"))),
        ("Bavarikon Brandstetten (PDM 1.0)", next((ROOT / "data/scans/bavarikon_rural_courts").rglob("*brandstetten*p0050*.jpg"), next((ROOT / "data/scans/bavarikon_rural_courts").rglob("*.jpg")))),
        ("Wellcome Arabic MS 9 (CC-BY-4.0)", sorted((ROOT / "data/scans/wellcome_ms_arabic_9").glob("*.jpg"))[10]),
    ]
    tiles = []
    for title, p in picks:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        pred = masker.predict(bgr)
        ov = masker.render_overlay(bgr, pred)
        t = cv2.resize(ov, (520, 680), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 646), (520, 680), (18, 18, 18), -1)
        cv2.putText(t, title, (10, 670), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
        tiles.append(t)
    grid = np.hstack(tiles)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


MODEL_CARD = """---
license: cc-by-4.0
library_name: onnxruntime
pipeline_tag: image-segmentation
tags:
  - historical-documents
  - archival-ocr
  - htr
  - document-layout
  - page-segmentation
  - spine-detection
  - onnx
  - mobilenetv3
  - rediscover
---

# Archival Page Masker (`v3`) — Rediscover

A lightweight (`13.66 MB` ONNX, **`~33 ms/page` on pure CPU**, zero PyTorch dependency at inference) 5-class semantic segmentation model for **historical manuscript & archival digitization preprocessing**.

Built as part of the [Rediscover](https://github.com/Flokey82/rediscover) historical HTR/OCR platform to solve the most common digitization hazards **before** line segmentation and HTR recognition:

| Class ID | Label | Description |
|---:|---|---|
| `0` | `background` | Dark studio velvet mat, tabletop, blue conservation felt, white graph mount, outer backdrop |
| `1` | `primary_page` | Intended manuscript page(s) or ragged fragment(s) to transcribe (including interior folds & ruled margins) |
| `2` | `facing_bleed` | Clipped adjacent facing-page sliver or blank guard-book leaf across a binding spine — safe to filter out |
| `3` | `archive_artifact` | Archival cm/inch scale rulers, color-checker bars, institutional footer banners, conservation shelfmark strips |
| `4` | `spine_gutter` | Binding crease ribbon separating `primary_page` from `facing_bleed` (or left/right folios in a `50/50` spread) |

![Open-License PDM 1.0 & CC-BY-4.0 Showcase](showcase_pdm1.jpg)

## Clean Provenance (Commercial-Safe Open Weights)
- **Training & Validation Data:** `2,260` train + `300` disjoint-volume validation pairs (`384×384`), built **100% from open `PDM 1.0` & `CC-BY-4.0` scans**:
  - **UB Heidelberg** (*Kurfürst Ludwig V., Cod. Pal. germ. 261–272*, `PDM 1.0`)
  - **Bavarikon / MDZ** (*Bavarian Rural Court & Council Books*, `PDM 1.0`)
  - **Wellcome Collection** (*Wellcome Arabic Medical Manuscripts*, `CC-BY-4.0`)
- **Zero restricted archives in training:** TNA Prize Papers, Cairo Genizah, UB Graz, St. Gallen, Bodleian, and ÖNB scans were kept **strictly held-out for zero-shot OOD evaluation only**.

## Zero-Shot Out-of-Distribution (OOD) Evaluation
Evaluated with the 4-Gate **"Do No Harm" Policy** (separating `multi_fragment`, `irregular_fragment`, and `double_spread` from `recto_with_bleed` / `verso_with_bleed` + zero-crossing text-line verification):

- **TNA Prize Papers (*De Eendraght*, `HCA 32/108/2`, `252` pp, unseen):** `252 / 252` (`100.0%`) archival scale rulers detected zero-shot in `15.1s` total on CPU (`~33 ms/page`); `0` false-positive bleed strips on single-sheet accounts & cargo ledgers.
- **UB Graz `Ms 1244` (*Breviarium monialium Seccoviensium*, late 12th c., unseen):** Cleanly isolated narrow `4–6%` facing-page bleeds on `1r`, `19r`, and the wooden-cover *Spiegelblatt* pastedown (`VD i`).
- **Cairo Genizah Stress Suite (`CUDL` blue felt + zigzag Mylar grids + `JTS` white `1×1 cm` graph mounts, unseen):** Individually detected `38` ragged fragments on a 36-pocket conservation grid (`multi_fragment`, `safe_to_strip_bleed=False` — zero cropping!), masked black `ENA` shelfmark strips & yellow `T-S` scale tags, and isolated blank guard-book album leaves.
- **Multi-Archive False-Positive Audit (`174` random unseen scans across ÖNB, Mondsee Monastery, Austria, Basel UB, Bavarikon, St. Gallen, Bodleian):** `0 / 174` (`0.0%`) false-positive crops; `bleed=0.00` on 2-column drypoint-ruled medieval parchment folios.

## Quickstart (`onnxruntime`, CPU)

```python
import cv2
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("archival_page_masker_v3.onnx", providers=["CPUExecutionProvider"])
bgr = cv2.imread("manuscript_page.jpg")
rgb = cv2.cvtColor(cv2.resize(bgr, (384, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
x = ((rgb.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None, ...]

logits = sess.run(["logits"], {"image": x})[0][0]  # (5, 384, 384)
class_map = logits.argmax(axis=0).astype(np.uint8) # 0=bg, 1=primary, 2=bleed, 3=artifact, 4=spine
```

For the full **4-Gate "Do No Harm" wrapper** (`ArchivalPageMasker` with `filter_lines()` and `fragment_bboxes`), see [`src/rediscover/ocr/page_masker.py`](https://github.com/Flokey82/rediscover/blob/main/src/rediscover/ocr/page_masker.py).

## Files
- `archival_page_masker_v3.onnx` (`13.66 MB`): Portable opset-17 ONNX model (`MobileNetV3-Large` + `96`-ch FPN-UNet, `3.42M` params).
- `archival_page_masker_v3.pt`: PyTorch checkpoint (`state_dict` + metadata).
- `training_summary.json`: Exact training configuration and held-out validation IoUs.
"""


def main() -> int:
    stage_dir = ROOT / "data/releases/archival_page_masker_v3_hf"
    stage_dir.mkdir(parents=True, exist_ok=True)
    onnx_src = ROOT / "data/models/archival_page_masker_v3.onnx"
    pt_src = ROOT / "data/models/archival_page_masker_v3.pt"
    sum_src = ROOT / "data/models/training_summary.json"

    masker = ArchivalPageMasker(onnx_src)
    showcase_p = stage_dir / "showcase_pdm1.jpg"
    build_pdm_showcase(masker, showcase_p)
    (stage_dir / "README.md").write_text(MODEL_CARD.strip() + "\n", encoding="utf-8")
    print(f"[STAGED] {showcase_p} & README.md ready for upload!")

    # Upload via huggingface_hub (if installed in current python, else caller invokes WSL2 python)
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[INFO] Run upload step with a Python environment that has huggingface_hub.")
        return 0

    tok_path = Path.home() / ".cache/huggingface/token"
    if not tok_path.exists():
        alt = Path("/mnt/c/Users/Flervius/.cache/huggingface/token")
        if alt.exists():
            tok_path = alt
    token = tok_path.read_text(encoding="utf-8").strip() if tok_path.exists() else None
    api = HfApi(token=token)
    who = api.whoami()["name"]
    print(f"[HF] Authenticated as {who}")

    repo_id = "frohrweck/archival-page-masker"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    for src, path_in_repo in (
        (onnx_src, "archival_page_masker_v3.onnx"),
        (pt_src, "archival_page_masker_v3.pt"),
        (sum_src, "training_summary.json"),
        (showcase_p, "showcase_pdm1.jpg"),
        (stage_dir / "README.md", "README.md"),
    ):
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {path_in_repo} (Archival Page Masker v3)",
        )
        print(f"  [UPLOADED] {repo_id}/{path_in_repo}")

    # Also mirror ONNX into frohrweck/rediscover-models commercial-safe suite
    api.upload_file(
        path_or_fileobj=str(onnx_src),
        path_in_repo="preprocessing/archival_page_masker_v3.onnx",
        repo_id="frohrweck/rediscover-models",
        repo_type="model",
        commit_message="Add Archival Page Masker v3 ONNX (PDM 1.0 + CC-BY-4.0)",
    )
    print("  [MIRRORED] frohrweck/rediscover-models/preprocessing/archival_page_masker_v3.onnx")
    print(f"\nDONE -> https://huggingface.co/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
