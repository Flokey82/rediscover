"""Download curated OpenITI medical/pharmacological/botanical/dietary texts + general background texts."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

import httpx

METADATA_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/OpenITI/kitab-metadata-automation/master/output/OpenITI_Github_clone_metadata_light.csv",
    "https://raw.githubusercontent.com/OpenITI/kitab-metadata-automation/main/output/OpenITI_Github_clone_metadata_light.csv",
)

# Culinary, dietetics, beverages, sweetmeats, and market-inspector (hisba) texts tagged separately
# so users can explore food/cookbooks independently AND inspect Food <-> Medicine <-> Genizah bridges!
COOKBOOK_DIETETIC_URIS: frozenset[str] = frozenset(
    {
        "0200YahyaIbnBitriq.GhidhaLiAbuqrat",
        "0241IbnHanbal.Ashriba",
        "0276IbnQutaybaDinawari.AshribaWaIkhtilafFiha",
        "0320Israili.AghdhiyaWaAdwiya",
        "0550SaqatiMaliqi.AdabHisba",            # Andalusi market-inspector manual (bakers, spices, apothecaries)
        "0578IbnBashkuwal.AtharMarwiyya",        # Andalusi culinary/food traditions
        "0625IbnCufayjaBandaniji.Juz",           # Juz' al-Halwa (sweetmeats)
        "0716NajmDinTufi.Mawaid",                # Mawa'id al-Hays (date-sweetmeat culinary treatise)
        "0974IbnHajarHaytami.Inafa",             # Feasting & hospitality
    }
)

# Priority iconic materia medica, medical, botanical, dietary, zoological, and culinary works across regions
PRIORITY_BOOK_URIS: tuple[str, ...] = (
    "0200YahyaIbnBitriq.GhidhaLiAbuqrat",
    "0238IbnHabibQurtubi.MukhtasarFiTibb",         # Andalus: herbs & foods
    "0241IbnHanbal.Ashriba",                        # Iraq: beverages
    "0243YuhannaIbnMasawayh.NawadirTibbiyya",       # Iraq: early Abbasid medicine
    "0255Jahiz.Hayawan",                            # Iraq: animal materia medica & natural history
    "0256IbnIshaqKindi.QuwaAdwiyaMurakkaba",        # Iraq: compound drugs
    "0260IbnSahlTabari.FirdawsHikmaFiTibb",         # Tabaristan: Greek/Syriac/Indian medicine
    "0275Ustath.TibacHayawanLiAristutalis",         # Iraq: Aristotle zoology in Arabic
    "0276IbnQutaybaDinawari.AshribaWaIkhtilafFiha", # Iraq: beverages & drinks
    "0298IshaqIbnHunayn.TafsirNiqulawusFiNabat",    # Iraq: botany (Nicolaus of Damascus)
    "0300HubayshIbnHasan.JalinusFiAsmaTibbiyya",    # Syria: Galen on medical names
    "0313IbnZakariyyaRazi.HawiFiTibb",              # Rayy/Persia: al-Razi's monumental Hawi (1.1M toks!)
    "0313IbnZakariyyaRazi.MansuriFiTibb",           # Rayy/Persia: al-Razi's Mansuri
    "0320Israili.AghdhiyaWaAdwiya",                 # Kairouan/Maghrib: Foods & Drugs
    "0384IbnJuljul.TabaqatAtibbaWaHukama",          # Andalus: physicians & materia medica lineage
    "0395IbnJazzar.Ictimad",                        # Maghrib: Simple Drugs
    "0395IbnJazzar.TibbFuqara",                     # Maghrib: Medicine for the Poor
    "0401IbnSaburZayyat.TibbAimma",                 # Iraq: Tibb al-A'imma
    "0428IbnSina.QanunFiTibb",                      # Persia/Central Asia: Canon of Medicine
    "0430AbuNucaymIsbahani.TibbNabawi",             # Persia: Prophetic Medicine
    "0440AbuRayhanBiruni.Saydana",                  # Ghazna/Central Asia: Book of Pharmacy
    "0453CaliIbnRidwan.TacaliqLiTafsirJalinus",     # Egypt: Galen commentary
    "0460IbnButlan.DacwatAtibba",                   # Iraq/Syria: Physicians' Banquet
    "0460IbnBakhtishuc.RisalaFiTibb",               # Iraq: Nestorian medical treatise
    "0470AhmadIbnCisaHashimi.MajalisFiTibb",        # Medical sessions
    "0470IbnAbiSadiqNisaburi.SharhFusulAbuqrat",    # Nishapur: Hippocrates commentary
    "0499IbnBassal.Filaha",                         # Andalus: agriculture & plants
    "0550AbuSacidCalai.TaqwimAdwiya",               # Tables of drugs
    "0550SaqatiMaliqi.AdabHisba",                   # Andalus: Hisba market manual (bakers, spices, drugs)
    "0557IbnZuhr.TaysirFiMudawat",                  # Andalus: Avenzoar's Taysir
    "0578IbnBashkuwal.AtharMarwiyya",               # Andalus: culinary/food traditions
    "0580IbnCawwam.Filaha",                         # Andalus: clean Filaha recension (KitabFilaha 1802 bilingual OCR is 100% dirty)
    "0587MuwaffaqDinIbnMutran.BustanAtibba",        # Syria: Garden of Physicians
    "0595IbnRushdHafid.KulliyyatFiTibb",            # Andalus: Averroes' Kulliyyat
    "0601MusaIbnMaymun.KitabSumum",                 # Egypt/Andalus: Poisons & antidotes
    "0601MusaIbnMaymun.SharhFusulAbuqrat",          # Egypt: Maimonides on Hippocrates
    "0610IbnHubal.MukhtaratFiTibb",                 # Mosul/Iraq: Mukhtarat
    "0619NajibDinSamarqandi.UsulTarkibAdwiya",      # Samarkand/Herat: Drug compounding
    "0625IbnCufayjaBandaniji.Juz",                  # Sweetmeats treatise
    "0629CabdLatifBaghdadi.SharhFusulAbuqrat",      # Iraq/Egypt: Abd al-Latif al-Baghdadi
    "0646IbnBaytarAndalusi.JamicLiMufradat",        # Andalus/Egypt/Syria: Simple Drugs & Foods
    "0646IbnBaytarAndalusi.TafsirKitabDisquridus",  # Commentary on Dioscorides
    "0685IbnQuffKaraki.SharhFusulAbuqrat",          # Levant: Ibn al-Quff (291k toks)
    "0687IbnNafis.ShamilFiSinacaTibbiyya",          # Syria/Egypt: Drugs & Foods
    "0687IbnNafis.SharhTashrihQanun",               # Syria/Egypt: Anatomy of the Canon
    "0696AshrafIbnYusufTurkumani.Muctamid",         # Yemen (Rasulid): Simple Drugs
    "0716NajmDinTufi.Mawaid",                       # Culinary/date-sweetmeat treatise
    "0730NajmDinShirazi.HawiFiCilmTadawi",          # Shiraz/Fars: Therapeutics
    "0748Dhahabi.TibbNabawi",                       # Syria: Prophetic Medicine
    "0750IbnQasimKilani.SharhFusulAbuqrat",         # Persia: Hippocrates commentary
    "0751IbnQayyimJawziyya.TibbNabawi",             # Syria: Prophetic Medicine
    "0753CizzDinJaldaki.DurratGhawwas",             # Egypt: Alchemy & properties of substances
    "0808MuhammadDamiri.HayatHayawanKubra",         # Egypt: Great Life of Animals (434k toks!)
    "0852SirajDinIbnWardi.CajaibNabatat",           # Syria: Wonders of plants & fruits
    "0953IbnTulun.TibbNabawi",                      # Syria: Late Mamluk/Ottoman medicine
    "0974IbnHajarHaytami.Inafa",                    # Feasting & hospitality
    "1008DawudAntaki.TadhkiratUliAlbab",            # Syria/Egypt: Antaki's Tadhkira
    # --- Curated Material Culture, Trade, Geography, Crafts & Medical Translation Pack ---
    "0200YahyaIbnBitriq.FusulAbuqrat",              # Early Abbasid translation of Hippocrates' Aphorisms
    "0255Jahiz.TabsiraBiTijara",                    # Trade goods, gems, perfumes, textiles, drugs
    "0259HunaynIbnIshaq.FusulAbuqrat",              # Hunayn's translation of Hippocrates' Aphorisms
    "0259HunaynIbnIshaq.RisalaFiMaTurjima",         # Hunayn's catalog of Greek -> Syriac -> Arabic Galen translations!
    "0259HunaynIbnIshaq.TafsirJalinusLiFusulAbuqrat",  # Galen's Commentary on Hippocrates' Aphorisms (115k tok)
    "0289YahyaBinCumarAndalusi.AhkamSuq",           # 9th c. Andalusi/Maghribi market-inspector (hisba) manual
    "0300IbnKhurdadhbih.MasalikWaMamalik",          # Abbasid trade routes, spices, ports & commodities
    "0338AbuJacfarNahhas.CumdatKuttab",             # Scribal crafts: inks, dyes, pigments & paper (65k tok)
    "0346Istakhri.MasalikWaMamalik",                # Regional commodities, mines, drugs & trade hubs
    "0367IbnHawqal.SuratArd",                       # Mediterranean & Silk Road trade geography (107k tok)
    "0390Muqaddasi.AhsanTaqasim",                   # Detailed regional products, spices, crafts & weights (89k tok)
    "0400AbuQasimZahrawi.Tasrif",                   # Andalus: al-Zahrawi's Kitab al-Tasrif (surgery & compounding!)
    "0400IbnHusaynBazyar.Bayzara",                  # Abbasid/Fatimid falconry medicine & remedies
    "0430IbnHaytham.Manazir",                       # Book of Optics: glass, lenses, color & eye anatomy (136k tok)
    "0487AbuCubaydBakri.MasalikWaMamalik",          # Andalus/North Africa/Sahara trade geography (166k tok)
    "0560SharifIdrisi.NuzhatMushtaq",               # Sicily/Mediterranean world geography & commodities (173k tok)
    "0741AbuBakrBaytar.KamilSinacatayn",            # Mamluk equine veterinary medicine & pharmacology (57k tok)
    "1214IbnCuthmanGarsifi.RisalaFiHisba",          # Market-inspector (hisba) manual
)

# Standalone Material Culture, Trade Routes, Crafts & Translation-Movement OpenITI expansion pack
MATERIAL_CULTURE_BOOK_URIS: tuple[str, ...] = (
    "0200YahyaIbnBitriq.FusulAbuqrat",
    "0255Jahiz.TabsiraBiTijara",
    "0259HunaynIbnIshaq.FusulAbuqrat",
    "0259HunaynIbnIshaq.RisalaFiMaTurjima",
    "0259HunaynIbnIshaq.TafsirJalinusLiFusulAbuqrat",
    "0289YahyaBinCumarAndalusi.AhkamSuq",
    "0300IbnKhurdadhbih.MasalikWaMamalik",
    "0338AbuJacfarNahhas.CumdatKuttab",
    "0346Istakhri.MasalikWaMamalik",
    "0367IbnHawqal.SuratArd",
    "0390Muqaddasi.AhsanTaqasim",
    "0400AbuQasimZahrawi.Tasrif",
    "0400IbnHusaynBazyar.Bayzara",
    "0430IbnHaytham.Manazir",
    "0487AbuCubaydBakri.MasalikWaMamalik",
    "0560SharifIdrisi.NuzhatMushtaq",
    "0741AbuBakrBaytar.KamilSinacatayn",
    "1214IbnCuthmanGarsifi.RisalaFiHisba",
)

MATERIAL_CULTURE_GENRE_HINTS: dict[str, str] = {
    "0255Jahiz.TabsiraBiTijara": "hisba_trade_goods",
    "0289YahyaBinCumarAndalusi.AhkamSuq": "hisba_trade_goods",
    "1214IbnCuthmanGarsifi.RisalaFiHisba": "hisba_trade_goods",
    "0300IbnKhurdadhbih.MasalikWaMamalik": "trade_geography",
    "0346Istakhri.MasalikWaMamalik": "trade_geography",
    "0367IbnHawqal.SuratArd": "trade_geography",
    "0390Muqaddasi.AhsanTaqasim": "trade_geography",
    "0487AbuCubaydBakri.MasalikWaMamalik": "trade_geography",
    "0560SharifIdrisi.NuzhatMushtaq": "trade_geography",
    "0338AbuJacfarNahhas.CumdatKuttab": "crafts_inks_dyes",
    "0430IbnHaytham.Manazir": "optics_natural_science",
    "0400IbnHusaynBazyar.Bayzara": "veterinary_falconry",
    "0741AbuBakrBaytar.KamilSinacatayn": "veterinary_medicine",
    "0400AbuQasimZahrawi.Tasrif": "medicine_surgery",
    "0259HunaynIbnIshaq.RisalaFiMaTurjima": "translation_movement_medicine",
    "0259HunaynIbnIshaq.TafsirJalinusLiFusulAbuqrat": "medicine",
    "0259HunaynIbnIshaq.FusulAbuqrat": "medicine",
    "0200YahyaIbnBitriq.FusulAbuqrat": "medicine",
}

STRICT_MEDICAL_BOOK_RE = re.compile(
    r"(?:FiTibb|TibbNabawi|TibbFuqara|TibbNabi|TibbAimma|TibbNujumi|Tabikh|Aqrabadhin|Adwiya|Aghdhiya|"
    r"Mufradat|Disquridus|Saydana|Filaha|Nabat|Sumum|Taryaq|Jalinus|Abuqrat|Atibba|Hayawan|"
    r"SinacaSaghira|Ustuqussat|Tashrih|Amrad|Nabd|GhidhaLiAbuqrat|NawadirTibbiyya)",
    re.I,
)
STRICT_MEDICAL_AR_RE = re.compile(
    r"(?:في الطب|الطبيخ|الطبخ|الأدوية|الادوية|الأغذية|الاغذية|الأقراباذين|الصيدلة|الأعشاب|الفلاحة|النباتات|السموم|الحيوان)"
)
EXCLUDE_BOOK_RE = re.compile(
    r"(?:KhatibBaghdadi|MufradatQuran|Tarjamat|Sirat|FadailFatima|Diwan|Hadith|Tawhid|Caqida|"
    r"Usul|Fiqh|Tafsir(?!Niqulawus|Jalinus|KitabDisquridus)|DurraYatima|YatimatDahr|SharhTasrif|"
    r"KanzCummal|GhidhaAlbab|GhidhaArwah|TibbQulub|ManzumatMufradat|IbnCawwam\.KitabFilaha)",
    re.I,
)
BACKGROUND_GENRE_RE = re.compile(
    r"(?:Ta['`]?rikh|Chronicle|History|_TARIKH|_ADAB|_FIQH|_TAFSIR|_HADITH|_TARAJIM|التاريخ|الفقه|الأدب)",
    re.I,
)
REGION_TAG_RE = re.compile(r"(?:born|resided|died)@([A-Za-z0-9]+)_RE")


def extract_region(tags: str) -> str:
    matches = REGION_TAG_RE.findall(tags or "")
    return matches[0] if matches else ""


def fetch_openiti_metadata(cache_path: Path, force: bool = False) -> list[dict[str, str]]:
    """Download and parse the OpenITI light metadata table (tab-separated)."""
    if cache_path.exists() and not force:
        raw_text = cache_path.read_text(encoding="utf-8", errors="replace")
    else:
        raw_text = ""
        last_err: Exception | None = None
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            for url in METADATA_URLS:
                try:
                    resp = client.get(url)
                    resp.raise_for_status()
                    raw_text = resp.text
                    break
                except Exception as exc:
                    last_err = exc
        if not raw_text:
            raise RuntimeError(f"Failed to download OpenITI metadata: {last_err}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(raw_text, encoding="utf-8")

    first_line = raw_text.splitlines()[0] if raw_text else ""
    delimiter = "\t" if "\t" in first_line else ","
    reader = csv.DictReader(io.StringIO(raw_text), delimiter=delimiter)
    return list(reader)


def _row_text_url(row: dict[str, str]) -> str | None:
    url = (row.get("url") or "").strip()
    if url:
        if "github.com/" in url and "/blob/" in url:
            return url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
        if url.startswith("http"):
            return url

    local_path = (row.get("local_path") or "").strip().lstrip("./")
    if local_path:
        cleaned = re.sub(r"^\.\./", "", local_path)
        parts = cleaned.split("/", 1)
        if len(parts) == 2 and re.match(r"^\d{4}AH$", parts[0]):
            repo, rel = parts
            return f"https://raw.githubusercontent.com/OpenITI/{repo}/master/{rel}"
    return None


def _row_tok_len(row: dict[str, str]) -> int:
    for key in ("tok_length", "char_length"):
        val = (row.get(key) or "").strip()
        if val.isdigit():
            return int(val)
    return 0


def _row_date_ah(row: dict[str, str]) -> int | None:
    val = (row.get("date") or "").strip()
    if val.isdigit():
        return int(val)
    return None


def select_starter_corpora(
    rows: list[dict[str, str]],
    max_target_docs: int = 120,
    max_background_docs: int = 25,
    max_tokens_per_doc: int = 2_500_000,
    min_tokens_per_doc: int = 1_500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select curated primary Arabic medical/botanical/dietary works + general background works."""
    priority_set = set(PRIORITY_BOOK_URIS)
    priority_targets: list[dict[str, Any]] = []
    other_targets: list[dict[str, Any]] = []
    bg_candidates: list[dict[str, Any]] = []

    seen_books: set[str] = set()

    for row in rows:
        status = (row.get("status") or "").strip().lower()
        if status and status != "pri":
            continue

        version_uri = (row.get("version_uri") or row.get("id") or "").strip()
        book_uri = (row.get("book") or version_uri.rsplit(".", 1)[0]).strip()
        if not version_uri or book_uri in seen_books:
            continue

        if ".Per" in version_uri or ".Urd" in version_uri or version_uri.endswith(("Per1", "Per2", "Urd1")):
            continue

        toks = _row_tok_len(row)
        if toks and (toks < min_tokens_per_doc or toks > max_tokens_per_doc):
            continue

        raw_url = _row_text_url(row)
        if not raw_url:
            continue

        date_ah = _row_date_ah(row)
        if date_ah and date_ah > 1250:
            continue

        tags = (row.get("tags") or "").strip()
        title_lat = (row.get("title_lat") or "").strip()
        title_ar = (row.get("title_ar") or "").strip()
        author_lat = (row.get("author_lat") or "").strip()
        author_ar = (row.get("author_ar") or "").strip()
        region = extract_region(tags)

        record = {
            "doc_id": book_uri,
            "uri": version_uri,
            "book_uri": book_uri,
            "title": title_ar or title_lat or book_uri,
            "title_lat": title_lat,
            "author": author_ar or author_lat,
            "author_lat": author_lat,
            "date_ah": date_ah,
            "genre": tags,
            "region": region,
            "source_type": "cookbook_dietetics" if book_uri in COOKBOOK_DIETETIC_URIS else "openiti",
            "tok_length": toks,
            "url": raw_url,
        }

        if book_uri in priority_set:
            seen_books.add(book_uri)
            priority_targets.append(record)
            continue

        is_target = (
            not EXCLUDE_BOOK_RE.search(book_uri)
            and (
                "_TIBB" in tags
                or "كتب العلوم والطب" in tags
                or bool(STRICT_MEDICAL_BOOK_RE.search(book_uri))
                or bool(STRICT_MEDICAL_AR_RE.search(title_ar))
            )
        )

        if is_target:
            seen_books.add(book_uri)
            other_targets.append(record)
        elif (
            BACKGROUND_GENRE_RE.search(tags)
            and "_TIBB" not in tags
            and not STRICT_MEDICAL_BOOK_RE.search(book_uri)
            and not STRICT_MEDICAL_AR_RE.search(title_ar)
            and 30_000 <= toks <= 250_000
        ):
            seen_books.add(book_uri)
            bg_candidates.append(record)

    priority_targets.sort(key=lambda r: (r["date_ah"] or 9999, r["doc_id"]))
    other_targets.sort(key=lambda r: (r["date_ah"] or 9999, -(r["tok_length"] or 0)))
    combined_targets = priority_targets + other_targets
    target_selected = combined_targets[:max_target_docs]

    bg_candidates.sort(key=lambda r: (r["date_ah"] or 9999, -(r["tok_length"] or 0)))
    if len(bg_candidates) > max_background_docs:
        step = len(bg_candidates) / max_background_docs
        bg_selected = [bg_candidates[int(i * step)] for i in range(max_background_docs)]
    else:
        bg_selected = bg_candidates

    return target_selected, bg_selected


def download_corpus_batch(
    records: list[dict[str, Any]],
    out_dir: Path,
    manifest_path: Path,
) -> list[Path]:
    """Download OpenITI text files into `out_dir` and write a JSON manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    manifest_entries: list[dict[str, Any]] = []

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for rec in records:
            filename = f"{rec['doc_id']}__{rec['uri']}.mARkdown"
            dest = out_dir / filename
            if dest.exists() and dest.stat().st_size > 500:
                downloaded.append(dest)
                manifest_entries.append({**rec, "filename": filename})
                continue
            try:
                resp = client.get(rec["url"])
                resp.raise_for_status()
                dest.write_text(resp.text, encoding="utf-8")
                downloaded.append(dest)
                manifest_entries.append({**rec, "filename": filename})
            except Exception as exc:
                rec["download_error"] = str(exc)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve non-OpenITI manifest entries (e.g. genizah_pgp, ocr) so batch downloads never clobber them
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            seen_fnames = {m.get("filename") for m in manifest_entries}
            for old in existing:
                if old.get("source_type") not in {"openiti", "cookbook_dietetics"} and old.get("filename") not in seen_fnames:
                    manifest_entries.append(old)
                    seen_fnames.add(old.get("filename"))
        except (ValueError, OSError):
            pass
    manifest_path.write_text(
        json.dumps(manifest_entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return downloaded


def fetch_openiti_material_culture_pack(
    meta_cache: Path,
    target_dir: Path,
    force_metadata: bool = False,
) -> dict[str, Any]:
    """Download the curated 18-book Arabic Material Culture, Trade, Crafts & Medical pack.

    Merges cleanly into `target_dir/manifest.json` without touching existing OpenITI,
    Cairo Genizah, or OCR entries.
    """
    rows = fetch_openiti_metadata(meta_cache, force=force_metadata)
    wanted = set(MATERIAL_CULTURE_BOOK_URIS)
    selected: list[dict[str, Any]] = []
    seen_books: set[str] = set()

    for row in rows:
        status = (row.get("status") or "").strip().lower()
        if status and status != "pri":
            continue
        version_uri = (row.get("versionUri") or row.get("version_uri") or row.get("id") or "").strip()
        book_uri = (row.get("book") or version_uri.rsplit(".", 1)[0]).strip()
        if book_uri not in wanted or book_uri in seen_books:
            continue
        if ".Per" in version_uri or ".Urd" in version_uri:
            continue
        raw_url = _row_text_url(row)
        if not raw_url:
            continue
        tags = (row.get("tags") or "").strip()
        hint = MATERIAL_CULTURE_GENRE_HINTS.get(book_uri, "")
        genre_str = f"{hint} :: {tags}".strip(" :") if hint else tags
        selected.append(
            {
                "doc_id": book_uri,
                "uri": version_uri,
                "book_uri": book_uri,
                "title": (row.get("title_ar") or row.get("title_lat") or book_uri).strip(),
                "title_lat": (row.get("title_lat") or "").strip(),
                "author": (row.get("author_ar") or row.get("author_lat") or "").strip(),
                "author_lat": (row.get("author_lat") or "").strip(),
                "date_ah": _row_date_ah(row),
                "genre": genre_str,
                "region": extract_region(tags),
                "source_type": "openiti",
                "tok_length": _row_tok_len(row),
                "url": raw_url,
            }
        )
        seen_books.add(book_uri)

    target_dir.mkdir(parents=True, exist_ok=True)
    mf_path = target_dir / "manifest.json"
    existing: list[dict[str, Any]] = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else []
    by_doc = {m.get("doc_id"): idx for idx, m in enumerate(existing)}

    added: list[str] = []
    skipped: list[str] = []
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for rec in selected:
            fname = f"{rec['doc_id']}__{rec['uri']}.mARkdown"
            dest = target_dir / fname
            if not dest.exists() or dest.stat().st_size < 500:
                try:
                    resp = client.get(rec["url"])
                    resp.raise_for_status()
                    dest.write_text(resp.text, encoding="utf-8")
                except Exception:
                    skipped.append(rec["doc_id"])
                    continue
            entry = {**rec, "filename": fname}
            if rec["doc_id"] in by_doc:
                existing[by_doc[rec["doc_id"]]] = entry
            else:
                by_doc[rec["doc_id"]] = len(existing)
                existing.append(entry)
                added.append(rec["doc_id"])

    mf_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "matched_in_metadata": len(selected),
        "added": len(added),
        "skipped": skipped,
        "manifest_total": len(existing),
        "added_ids": added,
    }
