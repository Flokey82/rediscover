"""Master Overnight Runner for Section 13 Multi-Script Clean Expansion (10 Domains, Fresh from Original Base).

Runs sequentially on dedicated 16-thread CPU (zero contention):
  Part 1 (7 Core Domains via ocr_eval_matrix zero-leakage A/B):
    1. greek_papyrus_v2    (fresh from greek_minuscule_s9-12_NFC: Zenon x2 + Hell-Date 78 papyri)
    2. syriac_v3           (fresh from syriac_sophro_mhiro: Serto + Expanded Estrangelo + East Syriac Alqosh 65 x5)
    3. greek_byz_v2        (fresh from greek_minuscule_s9-12_NFC: Palatine 10c + Full EPARCHOS + Stavronikita + BnF 1360)
    4. german_kurrent_v2   (fresh from McCATMuS V1: Basel Grundbuch + Dresden 1673 x2 + Swiss Federal Council 1848-1903)
    5. western_em_v2       (fresh from McCATMuS V1: Gwalther + Zero-Leakage CREMMA-17/18 + Italian EpiSearch 18c)
    6. german_kanzlei_v2   (fresh from CATMuS 1.6: Königsfelden + BBAW 15c + Water-Damaged ENHG + ICFHR 2016)
    7. arabic_v6           (fresh from Muharaf: PGP x2 + RASAM + Muharaf + Agapet Christian Arabic)
  Part 2 (3 Exotic Specialists via exact Section 12 frozen line-CER A/B):
    8. coptic_base_ab      (fresh from Cyr02full_best Uncial vs greek_minuscule base on SCAM-A)
    9. sanskrit_v2         (fresh from CATMuS 1.6: 7,804 exact-aligned pothi lines across 15 MSS, M00635 held out)
   10. ethiopic_v2         (fresh from CATMuS 1.6: 15,000 zero-leakage HHD Ge'ez lines, test_18th + test_rand held out)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PY = str(Path(".venv/Scripts/python.exe").resolve())


def main() -> None:
    print("=== PART 1: 7 CORE SECTION 13 CLEAN DOMAINS (FRESH FROM ORIGINAL BASE) ===", flush=True)
    subprocess.run(
        [
            PY,
            "scripts/run_section13_overnight_queue.py",
            "--jobs",
            "greek_papyrus_v2",
            "syriac_v3",
            "greek_byz_v2",
            "german_kurrent_v2",
            "western_em_v2",
            "german_kanzlei_v2",
            "arabic_v6",
        ],
        check=False,
    )
    print("\n=== PART 2: 3 EXOTIC SECTION 13 DOMAINS (COPTIC BASE A/B + SANSKRIT 7.8K + ETHIOPIC 15K) ===", flush=True)
    subprocess.run(
        [
            PY,
            "scripts/run_s13_exotic_clean_v2.py",
            "--jobs",
            "coptic_base_ab",
            "sanskrit_v2",
            "ethiopic_v2",
        ],
        check=False,
    )
    print("\n=== ALL 10 SECTION 13 OVERNIGHT JOBS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
