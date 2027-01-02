#!/usr/bin/env python3
"""Compile strictly disjoint, visually verified real-ink UB Kassel symbol lines into Kraken Arrow.

Every single line below was visually read directly from strictly disjoint 16c-17c UB Kassel scans
(ZERO overlap with held-out eval volumes `1377092862760`, `1555405058032`, `1562675476559`,
`1543393818582`, `1383292977476`, `1381745635760`, `1295522935687`, `1538653007088`,
`1549892239526`, or Mollwitz sibling codices) — ZERO proprietary cloud VLM distillation!

Usage:
  .venv\\Scripts\\python.exe scripts/build_kassel_real_gt_disjoint.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.alchemical_symbols import ALL_TARGET_SYMBOLS
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

BASE_DIR = ROOT / "data/ft_kassel_alchemica_real_gt_disjoint"
CROPS_DIR = BASE_DIR / "crops"
LINES_DIR = BASE_DIR / "verified_lines"
ARROW_PATH = BASE_DIR / "kassel_real_gt_disjoint.arrow"

# 100% visually verified real-ink diplomatic transcriptions from strictly disjoint Kassel codices
VERIFIED_REAL_GT: list[tuple[str, str]] = [
    # --- 1543917411279 p045 (Ps.-Paracelsus. chemische Rezepte — crisp German Kurrent + dense symbols!) ---
    ("kur_1543917411279_p045_l000", "So nimb des Kunstreichen ☿ mitt dem vorgemeltten fixen"),
    ("kur_1543917411279_p045_l001", "☉ ♀ gesotten ist 3. H: das ☿ gesotten in ☉ ♀ laß das eine"),
    ("kur_1543917411279_p045_l002", "der ☿ drinnen schwartz. Darnach nimb die Comfacta"),
    ("kur_1543917411279_p045_l003", "☽ vnd laß fließen Im 🜂 vnd wirff Algemagsamb"),
    ("kur_1543917411279_p045_l004", "deines ☿ in die ☽ Im ♀ nimb so viel Alß des And[ern] vndt"),
    ("kur_1543917411279_p045_l005", "laß wohl ♃ 2. H: das treibs ab vnd Exmanir die"),
    ("kur_1543917411279_p045_l006", "☽ vnd scheide sie Im 🜄 vnd frewe dich vnd lobe Gott"),
    ("kur_1543917411279_p045_l007", "Cement vff ☽ mitt ♀ kompt herv. ☉."),
    ("kur_1543917411279_p045_l008", "Paulus Pfar von Nörnbergh."),
    ("kur_1543917411279_p045_l009", "Item Ich habe genommen Cal: ♄ 1 Theill 🜍 3 Theil alles klein"),
    ("kur_1543917411279_p045_l010", "gestoßen v.a. gemischt vnd in ein haffen gethan so außwendig"),
    ("kur_1543917411279_p045_l011", "wohl mitt leimen beschlagen vnd oben wohl Zu lutirt habe in"),
    ("kur_1543917411279_p045_l012", "ein Zirckel 🜂 gesetzt damitt der 🜍 Angefangen Zu Prudeln"),
    ("kur_1543917411279_p045_l014", "das habe ich Im 🜂 Immerdar gestarcktt biß vff 24 ℈"),
    ("kur_1543917411279_p045_l015", "Darnach habe ichs laßen erkaltten d[as] ♄ herauß ge"),
    ("kur_1543917411279_p045_l016", "nommen damitt hatt das 🜍 etliche lott vereiniget"),
    ("kur_1543917411279_p045_l017", "hernach habe ich das ♄ gewogen vnd klein gerieben habe dan"),
    ("kur_1543917411279_p045_l018", "reines 3 mahl so schwer 🜍 darZu gethan vnd damitt pro"),
    ("kur_1543917411279_p045_l019", "cedirt wie vorhin solchs habe ich 3 mahl gethan vnd das"),
    ("kur_1543917411279_p045_l020", "das ♄ Zum Pulver gerieben"),
    ("kur_1543917411279_p045_l021", "Letzlich habe ich genommen ☽ vnd ♀ Jedes Im gleichen gewicht"),
    ("kur_1543917411279_p045_l022", "habes Zu sammen geschmeltzt hernacher dün Zu blech geschlagen"),
    ("kur_1543917411279_p045_l023", "vnd habe mitt obbemeltten Pulver 2 mahl Cementirt"),

    # --- 1542707594836 p110 (Chemisch-alchemisches Handbuch des Johannes Bosius — crisp Kurrent + ℞, ♂, ☿ii!) ---
    ("kur_1542707594836_p110_l000", "ein theil Cinober Vndt mach Ein starck Waßer"),
    ("kur_1542707594836_p110_l001", "darauß Vndt lege die gerieben abfeilung drin so"),
    ("kur_1542707594836_p110_l003", "distilliren so wirdt es guth vndt fein Croci ♂"),
    ("kur_1542707594836_p110_l004", "So nim der 2 theil Croci ♂ vnt 1 theil Kalx"),
    ("kur_1542707594836_p110_l005", "de tiber, mische Vndt lege den ☽ silber in ein"),
    ("kur_1542707594836_p110_l006", "tiegel, Vndt wanß fleußt wie ein waßer, so Rühre"),
    ("kur_1542707594836_p110_l007", "daß Pulver darin gar wohl durch ein ander"),
    ("kur_1542707594836_p110_l008", "drei oder 4 mahl, Vndt alß offt du es Rührst"),
    ("kur_1542707594836_p110_l009", "alß offt soltu den tiegell wiederumb Zudecken"),
    ("kur_1542707594836_p110_l010", "Vndt Darnach geiß in ein inguß, so ists fein"),
    ("kur_1542707594836_p110_l011", "bestendige Ducaten goldt."),
    ("kur_1542707594836_p110_l012", "Monachus quidam dedit studioso."),
    ("kur_1542707594836_p110_l013", "℞ 8 Loth Gemein aqua fort, 4 Loth ☿ii Subli"),
    ("kur_1542707594836_p110_l014", "mati, 3 Loth Salis Armoniaci. Stoß alles Zusamen"),
    ("kur_1542707594836_p110_l015", "oder Reibs Klein Vndt thuß in dz aqua fort."),
    ("kur_1542707594836_p110_l016", "Darnach distilier diese materien mit einander Waß Waßer"),

    # --- 1551105384387 p030 (Paracelsus. Isaac Hollandus — crisp ☉, ℞, ♒!) ---
    ("kur_1551105384387_p030_l008", "tag vnd nacht,"),
    ("kur_1551105384387_p030_l013", "den helm, ist ein heimlikheit"),
    ("kur_1551105384387_p030_l014", "der heimlikheit"),
    ("kur_1551105384387_p030_l017", "geschlagen. ☉."),
    ("kur_1551105384387_p030_l018", "℞ das mit vin. ♒. Zum"),
    ("kur_1551105384387_p030_l021", "reibs wol Zusammen, legs in ein"),
    ("kur_1551105384387_p030_l023", "8 lott brant Wein, vnd ein"),

    # --- 1493107578880 p006 & p007 (16c Kassel explicit scribe-labeled symbol table!) ---
    ("tbl_1493107578880_p006_l001", "☾ luna"),
    ("tbl_1493107578880_p006_l002", "☿ mercurij"),
    ("tbl_1493107578880_p006_l008", "🜖 vitriol"),
    ("tbl_1493107578880_p006_l009", "☉ 🜞 alum"),
    ("tbl_1493107578880_p006_l010", "🜍 🜍 sulper"),
    ("tbl_1493107578880_p006_l017", "✶ Salmiac"),
    ("tbl_1493107578880_p007_l000", "🜿 Tartarum d[as] weinstein"),
    ("tbl_1493107578880_p007_l001", "🜮 tigel da man in schmelzt"),
    ("tbl_1493107578880_p007_l009", "wasser 🜔 Salz gemein"),
    ("tbl_1493107578880_p007_l010", "🜁 lufft 🜸 grünspan"),
    ("tbl_1493107578880_p007_l012", "♎ in sublimiren"),
    ("tbl_1493107578880_p007_l017", "🝤 tag vnd nacht"),
    ("tbl_1493107578880_p007_l025", "☿ mercurius subli:"),

    # --- 1383634063589 p068 (16c Kassel explicit scribe-labeled symbol table!) ---
    ("tbl_1383634063589_p068_l004", "☉ sol ✶"),
    ("tbl_1383634063589_p068_l006", "☿"),
    ("tbl_1383634063589_p068_l013", "♄ saturnus"),
    ("tbl_1383634063589_p068_l022", "♎"),
    ("tbl_1383634063589_p068_l032", "🜊 🜊"),
    ("tbl_1383634063589_p068_l033", "✶"),
    ("tbl_1383634063589_p068_l043", "🜍 rot Berg 🜍 grüet rüsschel"),
    ("tbl_1383634063589_p068_l049", "☿ ☿"),

    # --- 1360324124979 p019 (1559 Collectanea chymica explicit symbol table!) ---
    ("tbl_1360324124979_p019_l001", "♎"),
    ("tbl_1360324124979_p019_l016", "♃"),
    ("tbl_1360324124979_p019_l023", "aqua 🜍"),
    ("tbl_1360324124979_p019_l035", "🝉 Alembicus"),
]


def main() -> int:
    if LINES_DIR.exists():
        shutil.rmtree(LINES_DIR, ignore_errors=True)
    LINES_DIR.mkdir(parents=True, exist_ok=True)

    sym_c: Counter[str] = Counter()
    kept = 0
    for cid, gt in VERIFIED_REAL_GT:
        src = CROPS_DIR / f"{cid}.jpg"
        if not src.exists():
            print(f"  [WARN] Missing crop: {src}")
            continue
        dst = LINES_DIR / f"{cid}.jpg"
        shutil.copy2(src, dst)
        gt_nfc = unicodedata.normalize("NFC", gt).strip()
        (LINES_DIR / f"{cid}.gt.txt").write_text(gt_nfc + "\n", encoding="utf-8", newline="\n")
        for ch in gt_nfc:
            if ch in ALL_TARGET_SYMBOLS:
                sym_c[ch] += 1
        kept += 1

    print(f"[DISJOINT REAL GT] Prepared {kept} verified lines | symbol counts: {dict(sym_c.most_common())}", flush=True)
    imgs = sorted(LINES_DIR.glob("*.jpg"))
    lst = BASE_DIR / "verified_files_wsl.txt"
    lst.write_text("\n".join(win_to_wsl(p) for p in imgs) + "\n", encoding="utf-8", newline="\n")

    t0 = time.time()
    rc, out = run_wsl(
        f"CUDA_VISIBLE_DEVICES='' ~/kraken-venv/bin/ketos -v --workers 2 compile -f path -o {win_to_wsl(ARROW_PATH)!r} -F {win_to_wsl(lst)!r}",
        timeout=300,
    )
    if rc != 0 or not ARROW_PATH.exists():
        print(f"[ERROR] compile failed rc={rc}:\n{out[-1200:]}")
        return 1
    print(f"[DONE] {ARROW_PATH.name} ({ARROW_PATH.stat().st_size / 1e6:.2f} MB, {len(imgs)} lines) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
