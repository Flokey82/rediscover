"""Command-line interface for Rediscover."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.table import Table

from rediscover.core.exporter import export_fair_release
from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.core.llm.dossier import analyze_cluster, score_cluster_coherence
from rediscover.core.network import build_networks
from rediscover.core.pipeline import (
    build_reference_vocab_from_corpus,
    load_reference_vocab,
    run_pipeline,
)
from rediscover.core.researcher import execute_research_plan, propose_research_plan
from rediscover.core.static_site import publish_static_showcase
from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.dictionaries import (
    OfficialDictionaryIndex,
    fetch_and_build_official_dictionaries,
)
from rediscover.domains.arabic_premodern.fetcher import (
    download_corpus_batch,
    fetch_openiti_metadata,
    select_starter_corpora,
)
from rediscover.domains.arabic_premodern.judeo_arabic import (
    export_pgp_csv_to_corpus,
    fetch_pgp_genizah_medical,
)
from rediscover.domains.greek_ancient.fetcher import fetch_first1k_greek_corpus
from rediscover.domains.syriac.corpus import (
    SyriacEtymonIndex,
    build_syriac_etymon_index,
    fetch_syriac_corpus_tei,
)
from rediscover.domains.arabic_premodern.pack import ArabicPremodernPack
from rediscover.domains.historical_technical.demo_corpus import write_metallurgy_demo_corpus
from rediscover.domains.registry import get_domain_pack, list_domains
from rediscover.ocr.adapters.kraken_wsl import check_wsl_kraken_status
from rediscover.ocr.iiif import fetch_iiif_folios, search_wellcome_manuscripts
from rediscover.ocr.router import HybridOcrRouter

app = typer.Typer(help="Rediscover: Historical rare-word & transmission network engine.")
console = Console()

DEFAULT_DATA_DIR = Path("data")
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "rediscover.db"
DEFAULT_LEMONADE_URL = "http://192.168.86.208:8000/api/v1"


@app.command("lemonade-status")
def lemonade_status(
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Inspect Lemonade Server health and downloaded models."""
    with httpx.Client(timeout=10.0) as client:
        health = client.get(f"{base_url.rstrip('/')}/health").json()
        models = client.get(f"{base_url.rstrip('/')}/models").json().get("data", [])

    console.print(f"[bold green]Lemonade Server[/bold green] v{health.get('version')} — status: {health.get('status')}")
    console.print(f"Loaded models: {health.get('all_models_loaded') or 'none'}")

    table = Table(title="Downloaded Models")
    table.add_column("ID", style="cyan")
    table.add_column("Recipe")
    table.add_column("Size (GB)", justify="right")
    table.add_column("Labels")
    for m in models:
        if m.get("downloaded"):
            table.add_row(
                str(m.get("id", "")),
                str(m.get("recipe", "")),
                str(m.get("size", "")),
                ", ".join(m.get("labels", [])),
            )
    console.print(table)


@app.command("fetch-openiti")
def fetch_openiti(
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, help="Root data directory"),
    target_docs: int = typer.Option(35, help="Max medical/culinary starter texts to download"),
    background_docs: int = typer.Option(25, help="Max general background texts for Layer-0 vocab"),
    force_metadata: bool = typer.Option(False, help="Re-download OpenITI metadata table"),
) -> None:
    """Download curated OpenITI medical/culinary texts + general background texts."""
    meta_cache = data_dir / "corpora" / "openiti" / "OpenITI_metadata_light.csv"
    console.print("[bold]Fetching OpenITI metadata...[/bold]")
    rows = fetch_openiti_metadata(meta_cache, force=force_metadata)
    console.print(f"Loaded {len(rows):,} OpenITI metadata records.")

    targets, backgrounds = select_starter_corpora(
        rows,
        max_target_docs=target_docs,
        max_background_docs=background_docs,
    )
    console.print(
        f"Selected [green]{len(targets)}[/green] target medical/culinary works and "
        f"[cyan]{len(backgrounds)}[/cyan] general background works."
    )

    target_dir = data_dir / "corpora" / "openiti" / "target"
    bg_dir = data_dir / "corpora" / "openiti" / "background"

    t_paths = download_corpus_batch(targets, target_dir, target_dir / "manifest.json")
    console.print(f"Downloaded/cached [green]{len(t_paths)}[/green] target texts -> {target_dir}")

    b_paths = download_corpus_batch(backgrounds, bg_dir, bg_dir / "manifest.json")
    console.print(f"Downloaded/cached [cyan]{len(b_paths)}[/cyan] background texts -> {bg_dir}")


@app.command("build-vocab")
def build_vocab(
    background_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "openiti" / "background",
        help="Directory of general background texts",
    ),
    output: Path = typer.Option(
        DEFAULT_DATA_DIR / "vocabs" / "arabic_layer0_general.json",
        help="Output JSON reference vocabulary path",
    ),
    min_docs: int = typer.Option(2, help="Minimum background docs required for a word to be 'known'"),
) -> None:
    """Build an empirical Layer-0 Classical Arabic reference vocabulary from background texts."""
    pack = ArabicPremodernPack()
    files = sorted(p for p in background_dir.glob("*") if p.is_file() and p.suffix != ".json")
    if not files:
        console.print(f"[red]No background text files found in {background_dir}[/red]")
        raise typer.Exit(code=1)

    stats = build_reference_vocab_from_corpus(pack, files, output, min_docs=min_docs)
    console.print(
        f"Built Layer-0 vocab: [bold green]{stats['vocab_size']:,}[/bold green] words "
        f"from {stats['source_docs']} docs ({stats['total_tokens_scanned']:,} tokens) -> {output}"
    )


@app.command("run")
def run(
    corpus_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
        help="Directory containing target corpus texts or .ocr.json bundles",
    ),
    domain: str = typer.Option(
        "arabic_premodern",
        help=f"Domain pack ({', '.join(list_domains())})",
    ),
    vocab_path: Optional[Path] = typer.Option(
        DEFAULT_DATA_DIR / "vocabs" / "arabic_layer0_general.json",
        help="Primary reference vocabulary (JSON or plain wordlist; optional for baseline domains)",
    ),
    extra_vocab: Optional[Path] = typer.Option(
        None,
        help="Optional Layer-1 known domain vocabulary to also exclude",
    ),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    min_docs: int = typer.Option(2, help="Minimum independent documents for a cluster"),
    min_key_len: int = typer.Option(4, help="Minimum variant key / rasm length"),
) -> None:
    """Run ingestion, unknown-word detection, variant clustering, and Leiden networks for any domain."""
    files = sorted(
        p
        for p in corpus_dir.glob("*")
        if p.is_file() and (p.name.endswith(".ocr.json") or p.suffix != ".json")
    )
    if not files:
        console.print(f"[red]No corpus files found in {corpus_dir}[/red]")
        raise typer.Exit(code=1)

    manifest_path = corpus_dir / "manifest.json"
    meta_map: dict[str, dict] = {}
    if manifest_path.exists():
        for entry in json.loads(manifest_path.read_text(encoding="utf-8")):
            if "filename" in entry:
                meta_map[entry["filename"]] = entry

    vocab_paths = [p for p in (vocab_path, extra_vocab) if p is not None and p.exists()]
    if domain == "arabic_premodern":
        ref_vocab, hf_vocab = load_reference_vocab(vocab_paths, high_freq_min_docs=4)
        pack = get_domain_pack(domain, min_rasm_len=min_key_len)
    else:
        ref_vocab, hf_vocab = load_reference_vocab(vocab_paths, high_freq_min_docs=2) if vocab_paths else (set(), set())
        pack = get_domain_pack(domain, min_key_len=min_key_len)

    console.print(
        f"Domain: [bold magenta]{domain}[/bold magenta] | Loaded reference vocab: [cyan]{len(ref_vocab):,}[/cyan] terms."
    )

    store = RediscoverStore(db_path)
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=files,
            metadata_by_filename=meta_map,
            reference_vocab=ref_vocab,
            high_freq_vocab=hf_vocab,
            min_docs=min_docs,
        )
        net_stats = build_networks(store=store, domain=pack.name)
        stats = store.summary_stats(domain=pack.name)
    finally:
        store.close()

    console.print("[bold green]Pipeline & network build complete![/bold green]")
    for k, v in stats.items():
        console.print(f"  {k}: [bold]{v:,}[/bold]")
    console.print(
        f"  Network communities: [cyan]{net_stats['doc_communities']}[/cyan] text communities, "
        f"[magenta]{net_stats['guild_communities']}[/magenta] ingredient guilds"
    )


@app.command("ocr-check")
def ocr_check_cmd(
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Check Phase 4 OCR readiness (Lemonade Vision models, Gemini key, and optional WSL2 Kraken)."""
    router = LLMRouter(lemonade_url=base_url)
    try:
        vis = [m["id"] for m in router.list_downloaded_models() if "vision" in (m.get("labels") or [])]
        console.print(f"[green]Lemonade Vision models ready ({len(vis)}):[/green] {', '.join(vis[:6])}")
    except Exception as exc:
        console.print(f"[yellow]Lemonade Server unreachable:[/yellow] {exc}")

    import os

    has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
    console.print(
        f"Gemini Vision escalation (GEMINI_API_KEY): "
        f"{'[green]configured[/green]' if has_gemini else '[yellow]not set (damaged pages will be queued)[/yellow]'}"
    )
    wsl = check_wsl_kraken_status()
    console.print(
        f"WSL2 available: {wsl['wsl_available']} | Kraken HTR in WSL2: "
        f"{'[green]ready[/green] ' + wsl.get('kraken_version', '') if wsl['kraken_available'] else '[yellow]not installed yet[/yellow]'}"
    )
    if not wsl["kraken_available"]:
        console.print(f"  [dim]Setup hint: {wsl['install_hint']}[/dim]")


@app.command("ocr")
def ocr_cmd(
    images_dir: Path = typer.Argument(..., help="Folder of manuscript page scans (.png/.jpg/.tif)"),
    doc_id: str = typer.Option(..., help="Document identifier (e.g. '0550MS_DamascusCookbook')"),
    title: str = typer.Option(..., help="Manuscript title"),
    author: str = typer.Option("", help="Author name"),
    date_ah: Optional[int] = typer.Option(None, help="Hijri date or historical year"),
    region: str = typer.Option("", help="Geographic provenance"),
    domain: str = typer.Option("arabic_premodern", help="Target domain pack"),
    engine: str = typer.Option("lemonade_vlm", help="Local first-pass engine: 'lemonade_vlm', 'kraken_wsl', or 'kraken_vlm_hybrid'"),
    lemonade_model: Optional[str] = typer.Option(None, help="Explicit Lemonade vision model ID"),
    kraken_model: Optional[str] = typer.Option(None, help="Kraken .mlmodel path inside WSL2"),
    confidence_threshold: float = typer.Option(0.72, help="Escalate pages below this confidence to Gemini"),
    no_gemini: bool = typer.Option(False, help="Disable Gemini escalation (queue damaged pages only)"),
    output_json: Optional[Path] = typer.Option(None, help="Output .ocr.json bundle path"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Run Phase 4 Hybrid OCR (local first -> Gemini Vision escalation for damaged pages)."""
    out = output_json or (DEFAULT_DATA_DIR / "ocr" / f"{doc_id}.ocr.json")
    ocr_router = HybridOcrRouter(
        local_engine=engine,
        lemonade_url=base_url,
        lemonade_model=lemonade_model,
        kraken_model=kraken_model,
        confidence_threshold=confidence_threshold,
        allow_gemini_escalation=not no_gemini,
    )
    doc = ocr_router.process_folder(
        images_dir=images_dir,
        doc_id=doc_id,
        title=title,
        author=author,
        date_ah=date_ah,
        region=region,
        domain=domain,
        output_json=out,
    )
    damaged = sum(1 for p in doc.pages if p.damaged_flag)
    escalated = sum(1 for p in doc.pages if p.escalated_to_gemini)
    queued = sum(1 for p in doc.pages if p.needs_gemini_escalation)
    console.print(
        f"[bold green]OCR complete:[/bold green] {len(doc.pages)} pages -> {out} "
        f"(damaged={damaged}, escalated_to_gemini={escalated}, queued_for_gemini={queued})"
    )


@app.command("search-wellcome")
def search_wellcome_cmd(
    query: str = typer.Option("medicine", help="Search query (e.g., medicine, pharmacology, herbs, alchemy)"),
    language: str = typer.Option("ara", help="ISO 639-2 language code (ara, per, eng, lat)"),
    limit: int = typer.Option(10, help="Max results to display"),
) -> None:
    """Search Wellcome Collection's open Catalogue API for digitized IIIF manuscripts."""
    hits = search_wellcome_manuscripts(query=query, language=language, limit=limit)
    table = Table(title=f"Wellcome Collection IIIF Manuscripts ({language} / '{query}')")
    table.add_column("Work ID", style="cyan")
    table.add_column("Title")
    table.add_column("IIIF Manifest URL", style="green")
    for h in hits:
        table.add_row(h["work_id"], h["title"][:60], h["manifest_url"])
    console.print(table)


@app.command("fetch-iiif")
def fetch_iiif_cmd(
    manifest_url: str = typer.Argument(..., help="IIIF v2 or v3 Presentation manifest URL (Wellcome, QDL, CUDL, etc.)"),
    out_dir: Path = typer.Option(DEFAULT_DATA_DIR / "scans" / "iiif_sample", help="Output folder for folio JPEGs"),
    start_page: int = typer.Option(1, help="1-based starting folio index"),
    max_pages: int = typer.Option(5, help="Max folios to download"),
    width: int = typer.Option(1600, help="Target JPEG pixel width via IIIF Image API"),
) -> None:
    """Download folio scans from any open IIIF manifest (Wellcome, QDL, Cambridge CUDL, Gallica)."""
    info = fetch_iiif_folios(
        manifest_url=manifest_url,
        out_dir=out_dir,
        start_page=start_page,
        max_pages=max_pages,
        width=width,
    )
    console.print(
        f"[bold green]Downloaded {len(info['downloaded_files'])} folios[/bold green] "
        f"(of {info['total_folios_in_manifest']}) for [cyan]{info['title']}[/cyan] -> {out_dir}"
    )


@app.command("fetch-pgp")
def fetch_pgp_cmd(
    cache_dir: Path = typer.Option(DEFAULT_DATA_DIR / "corpora" / "pgp", help="Cache folder for PGP GitHub data"),
    out_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
        help="Destination corpus directory (merges directly into Arabic rasm network!)",
    ),
    max_docs: int = typer.Option(250, help="Max medical/prescription/spice-trade Genizah docs to export"),
    force: bool = typer.Option(False, help="Force re-download of PGP CSV and text archive"),
) -> None:
    """Download official Princeton Geniza Project medical/prescription/spice-trade transcriptions."""
    console.print("[bold]Fetching Princeton Geniza Project metadata & transcriptions...[/bold]")
    res = fetch_pgp_genizah_medical(cache_dir=cache_dir, out_dir=out_dir, max_docs=max_docs, force=force)
    console.print(
        f"[bold green]Exported {res['exported_docs']} Cairo Genizah documents[/bold green] "
        f"(matched {res['metadata_matches']} metadata records, {res['transcriptions_found']} transcriptions) -> {out_dir}"
    )


@app.command("fetch-dicts")
def fetch_dicts_cmd(
    cache_dir: Path = typer.Option(DEFAULT_DATA_DIR / "corpora" / "dictionaries", help="Cache folder for raw lexicon downloads"),
    index_path: Path = typer.Option(DEFAULT_DATA_DIR / "vocabs" / "official_dictionaries.json", help="Compiled official dictionary index"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database to sync dict statuses into"),
    domain: str = typer.Option("arabic_premodern", help="Target domain"),
    include_openiti_lexicons: bool = typer.Option(
        True,
        help="Also download & index OpenITI classical lexicons (al-Sihah, al-Mukhassas, Lisan al-Arab, al-Qamus al-Muhit)",
    ),
) -> None:
    """Download official Arabic dictionaries (al-Ayn, Sihah, Mukhassas, Lisan al-Arab, Qamus, Dozy, Wiktionary) and classify clusters."""
    from rediscover.domains.arabic_premodern.dictionaries import fetch_openiti_classical_lexicons

    console.print("[bold]Downloading official Arabic dictionaries & building cross-check index...[/bold]")
    openiti_lexs: list[Path] = []
    if include_openiti_lexicons:
        meta_cache = DEFAULT_DATA_DIR / "corpora" / "openiti" / "OpenITI_metadata_light.csv"
        openiti_lexs = fetch_openiti_classical_lexicons(meta_cache=meta_cache, cache_dir=cache_dir)
        console.print(f"[cyan]OpenITI classical lexicons ready ({len(openiti_lexs)}):[/cyan] {[p.stem for p in openiti_lexs]}")
    res = fetch_and_build_official_dictionaries(
        cache_dir=cache_dir,
        output_path=index_path,
        openiti_lexicon_files=openiti_lexs,
    )
    console.print(f"[green]Dictionary index built:[/green] {res['counts']}")
    if db_path.exists():
        store = RediscoverStore(db_path)
        try:
            didx = OfficialDictionaryIndex(index_path)
            counts = store.sync_dictionary_statuses(didx, domain=domain)
        finally:
            store.close()
        console.print(f"[bold green]Synced cluster dictionary statuses:[/bold green] {counts}")


@app.command("sync-dicts")
def sync_dicts_cmd(
    index_path: Optional[Path] = typer.Option(None, help="Compiled official dictionary index (auto-selected by domain if omitted)"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    domain: str = typer.Option("arabic_premodern", help="Target domain (arabic_premodern | greek_ancient | latin_medieval | sanskrit_ayurveda)"),
) -> None:
    """Cross-check all clusters in SQLite against the compiled official dictionaries index."""
    if domain in {"greek_ancient", "latin_medieval"}:
        from rediscover.domains.classical_dictionaries import ClassicalDictionaryIndex

        default_name = "official_dict_greek.json" if domain == "greek_ancient" else "official_dict_latin.json"
        idx_p = index_path or (DEFAULT_DATA_DIR / "vocabs" / default_name)
        didx: Any = ClassicalDictionaryIndex(idx_p, domain=domain)
    elif domain == "sanskrit_ayurveda":
        from rediscover.domains.sanskrit_ayurveda.dictionaries import SanskritDictionaryIndex

        idx_p = index_path or (DEFAULT_DATA_DIR / "vocabs" / "official_dict_sanskrit.json")
        didx = SanskritDictionaryIndex(idx_p)
    else:
        idx_p = index_path or (DEFAULT_DATA_DIR / "vocabs" / "official_dictionaries.json")
        didx = OfficialDictionaryIndex(idx_p)
    if not didx.stats().get("loaded"):
        console.print(f"[red]Dictionary index not found at {idx_p}. Run 'rediscover fetch-dicts' or 'rediscover fetch-classical-dicts' first.[/red]")
        raise typer.Exit(code=1)
    store = RediscoverStore(db_path)
    try:
        counts = store.sync_dictionary_statuses(didx, domain=domain)
    finally:
        store.close()
    console.print(f"[bold green]Dictionary cross-check complete ({domain}):[/bold green] {counts}")


@app.command("fetch-classical-dicts")
def fetch_classical_dicts_cmd(
    domain: str = typer.Option("all", help="Domain to fetch: greek_ancient | latin_medieval | all"),
    cache_dir: Path = typer.Option(DEFAULT_DATA_DIR / "corpora" / "dictionaries", help="Cache folder for raw downloads"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database to sync dict statuses into"),
) -> None:
    """Download Perseus LSJ / Lewis & Short + Kaikki Wiktionary for Ancient Greek & Latin and sync dict statuses."""
    from rediscover.domains.classical_dictionaries import (
        ClassicalDictionaryIndex,
        fetch_and_build_classical_dictionary,
    )

    targets = ["greek_ancient", "latin_medieval"] if domain == "all" else [domain]
    for dom in targets:
        out_name = "official_dict_greek.json" if dom == "greek_ancient" else "official_dict_latin.json"
        out_path = DEFAULT_DATA_DIR / "vocabs" / out_name
        console.print(f"[bold]Downloading & compiling official dictionaries for {dom}...[/bold]")
        res = fetch_and_build_classical_dictionary(domain=dom, cache_dir=cache_dir, output_path=out_path)
        console.print(f"[green]{dom} dictionary index built:[/green] {res['counts']}")
        if db_path.exists():
            store = RediscoverStore(db_path)
            try:
                didx = ClassicalDictionaryIndex(out_path, domain=dom)
                counts = store.sync_dictionary_statuses(didx, domain=dom)
            finally:
                store.close()
            console.print(f"[bold green]Synced {dom} cluster dictionary statuses:[/bold green] {counts}")


@app.command("research")
def research_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    domain: str = typer.Option("arabic_premodern", help="Target domain"),
    max_targets: int = typer.Option(6, help="Number of high-signal targets to investigate"),
    model: Optional[str] = typer.Option(None, help="Lemonade model override"),
    no_llm: bool = typer.Option(False, help="Deterministic evidence-only report (skip Lemonade calls)"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Run the Autonomous Philological Researcher to propose a plan and write a Markdown Lab Report."""
    store = RediscoverStore(db_path)
    syr = SyriacEtymonIndex(db_path.parent / "vocabs" / "syriac_etymons.json")
    router = LLMRouter(lemonade_url=base_url)
    try:
        plan = propose_research_plan(store, syriac_index=syr, domain=domain, max_targets=max_targets)
        console.print(f"[bold]Proposed plan {plan['plan_id']}:[/bold] {plan['target_count']} targets")
        res = execute_research_plan(
            store=store,
            router=router,
            reports_dir=db_path.parent / "research_reports",
            plan=plan,
            syriac_index=syr,
            model=model,
            run_llm=not no_llm,
        )
    finally:
        store.close()
    console.print(f"[bold green]Research report saved:[/bold green] {res['markdown_path']}")


@app.command("export")
def export_cmd(
    out_dir: Path = typer.Option(DEFAULT_DATA_DIR / "exports" / "arabic_premodern_v0.1.0", help="Output folder for FAIR release bundle"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    domain: str = typer.Option("arabic_premodern", help="Target domain"),
    version: str = typer.Option("0.1.0", help="Release version string"),
    max_tei_entries: int = typer.Option(500, help="Max priority clusters in TEI Lex-0 & OntoLex-Lemon"),
) -> None:
    """Export a FAIR Scientific Release Bundle (CSV, CLDF, TEI Lex-0 XML, OntoLex-Lemon, corpus_lock.json, JOHD Data Card)."""
    store = RediscoverStore(db_path)
    didx = OfficialDictionaryIndex(db_path.parent / "vocabs" / "official_dictionaries.json")
    syr = SyriacEtymonIndex(db_path.parent / "vocabs" / "syriac_etymons.json")
    try:
        res = export_fair_release(
            store=store,
            out_dir=out_dir,
            domain=domain,
            dict_index=didx,
            syriac_index=syr,
            max_tei_entries=max_tei_entries,
            version=version,
        )
    finally:
        store.close()
    console.print(f"[bold green]{res['summary']}[/bold green]")
    console.print("  Files:", ", ".join(res["files"]))


@app.command("publish-site")
def publish_site_cmd(
    out_dir: Path = typer.Option(DEFAULT_DATA_DIR / "site", help="Output folder for standalone GitHub Pages static site"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    domain: str = typer.Option("arabic_premodern", help="Target domain"),
    max_entries: int = typer.Option(250, help="Max featured entries in static showcase"),
) -> None:
    """Generate a zero-backend static HTML/JSON showcase ready to publish on GitHub Pages."""
    store = RediscoverStore(db_path)
    syr = SyriacEtymonIndex(db_path.parent / "vocabs" / "syriac_etymons.json")
    try:
        res = publish_static_showcase(
            store=store, out_dir=out_dir, domain=domain, syriac_index=syr, max_entries=max_entries
        )
    finally:
        store.close()
    console.print(f"[bold green]{res['summary']}[/bold green]")


@app.command("fetch-greek")
def fetch_greek_cmd(
    target_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
        help="Destination folder for Greek medical/botanical/papyrus TEI-XML works",
    ),
    background_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "background",
        help="Destination folder for general Greek prose Layer-0 background works",
    ),
    vocab_path: Path = typer.Option(
        DEFAULT_DATA_DIR / "vocabs" / "greek_layer0_general.json",
        help="Output path for empirical Layer-0 general Greek reference vocabulary",
    ),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Download First1KGreek medical/botanical/papyrus TEI-XML corpus, build Layer-0 Greek vocab, and ingest."""
    console.print("[bold]Fetching OpenGreekAndLatin/First1KGreek medical, botanical & papyrus TEI-XML...[/bold]")
    res = fetch_first1k_greek_corpus(target_dir=target_dir, background_dir=background_dir)
    console.print(
        f"[green]Downloaded {res['target_downloaded']} target works + "
        f"{res['background_downloaded']} background prose works[/green]"
    )
    pack = get_domain_pack("greek_ancient", min_key_len=4)
    bg_files = sorted(background_dir.glob("*.xml"))
    if bg_files:
        vstats = build_reference_vocab_from_corpus(pack=pack, files=bg_files, output_path=vocab_path, min_docs=2)
        console.print(f"[cyan]Built Layer-0 General Greek vocab:[/cyan] {vstats['vocab_size']:,} terms")
    ref_vocab, hf_vocab = load_reference_vocab([vocab_path], high_freq_min_docs=2) if vocab_path.exists() else (set(), set())
    target_files = sorted(target_dir.glob("*.xml"))
    meta_map = {}
    mf = target_dir / "manifest.json"
    if mf.exists():
        for entry in json.loads(mf.read_text(encoding="utf-8")):
            meta_map[entry["filename"]] = entry
    store = RediscoverStore(db_path)
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=target_files,
            metadata_by_filename=meta_map,
            reference_vocab=ref_vocab,
            high_freq_vocab=hf_vocab,
            min_docs=2,
            reset_domain=True,
        )
        net = build_networks(store=store, domain="greek_ancient", min_shared_clusters=2, min_co_docs=2)
        stats = store.summary_stats(domain="greek_ancient")
    finally:
        store.close()
    console.print("[bold green]Greek Ancient medical corpus ingested into Rediscover![/bold green]")
    for k, v in stats.items():
        console.print(f"  {k}: [bold]{v:,}[/bold]")
    console.print(f"  Communities: {net['doc_communities']} text communities, {net['guild_communities']} ingredient guilds")


@app.command("fetch-latin")
def fetch_latin_cmd(
    target_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "target",
        help="Destination folder for Classical, Late Antique & Medieval Latin medical/botanical/culinary texts",
    ),
    background_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "background",
        help="Destination folder for general Classical Latin prose background texts (Layer-0 vocab)",
    ),
    vocab_path: Path = typer.Option(
        DEFAULT_DATA_DIR / "vocabs" / "layer0_latin_general.json",
        help="Output path for empirical Layer-0 general Latin reference vocabulary",
    ),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Download Classical/Late Antique/Medieval Latin medical, herbal & cookbook texts, build Layer-0 vocab, and ingest."""
    from rediscover.domains.latin_medieval.fetcher import fetch_latin_medical_corpus

    console.print("[bold]Fetching Classical, Late Antique & Medieval Latin medical/botanical/culinary corpus...[/bold]")
    res = fetch_latin_medical_corpus(target_dir=target_dir, background_dir=background_dir)
    console.print(
        f"[green]Downloaded {res['target_count']} target works + "
        f"{res['background_count']} background prose works[/green]"
    )
    pack = get_domain_pack("latin_medieval", min_key_len=4)
    bg_files = sorted(background_dir.glob("*.xml"))
    if bg_files:
        vstats = build_reference_vocab_from_corpus(pack=pack, files=bg_files, output_path=vocab_path, min_docs=2)
        console.print(f"[cyan]Built Layer-0 General Latin vocab:[/cyan] {vstats['vocab_size']:,} terms")
    ref_vocab, hf_vocab = (
        load_reference_vocab([vocab_path], high_freq_min_docs=4) if vocab_path.exists() else (set(), set())
    )
    mf = target_dir / "manifest.json"
    meta_map: dict[str, dict] = {}
    target_files: list[Path] = []
    seen_names: set[str] = set()
    if mf.exists():
        for entry in json.loads(mf.read_text(encoding="utf-8")):
            p = target_dir / entry["filename"]
            if p.exists():
                meta_map[entry["filename"]] = entry
                target_files.append(p)
                seen_names.add(p.name)
    for ocr_p in sorted(target_dir.glob("*.ocr.json")):
        if ocr_p.name not in seen_names:
            target_files.append(ocr_p)
            seen_names.add(ocr_p.name)
    store = RediscoverStore(db_path)
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=target_files,
            metadata_by_filename=meta_map,
            reference_vocab=ref_vocab,
            high_freq_vocab=hf_vocab,
            min_docs=2,
            reset_domain=True,
        )
        net = build_networks(store=store, domain="latin_medieval", min_shared_clusters=2, min_co_docs=2)
        stats = store.summary_stats(domain="latin_medieval")
    finally:
        store.close()
    console.print("[bold green]Latin Medieval/Late-Antique medical corpus ingested into Rediscover![/bold green]")
    for k, v in stats.items():
        console.print(f"  {k}: [bold]{v:,}[/bold]")
    console.print(f"  Communities: {net['doc_communities']} text communities, {net['guild_communities']} ingredient guilds")


@app.command("fetch-sanskrit")
def fetch_sanskrit_cmd(
    cache_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "sanskrit_dcs_repo",
        help="Sparse git cache folder for OliverHellwig/sanskrit (DCS)",
    ),
    target_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "sanskrit_ayurveda" / "target",
        help="Destination folder for Ayurveda, Nighantu & Rasasastra CoNLL-U works",
    ),
    background_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "sanskrit_ayurveda" / "background",
        help="Destination folder for general Sanskrit prose background works (Layer-0 vocab)",
    ),
    vocab_path: Path = typer.Option(
        DEFAULT_DATA_DIR / "vocabs" / "layer0_sanskrit_general.json",
        help="Output path for empirical Layer-0 general Sanskrit reference vocabulary",
    ),
    dict_cache: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "dictionaries",
        help="Cache folder for Cologne Digital Sanskrit Dictionaries (MW/Apte/PW)",
    ),
    dict_index_path: Path = typer.Option(
        DEFAULT_DATA_DIR / "vocabs" / "official_dict_sanskrit.json",
        help="Compiled official Sanskrit dictionary index path",
    ),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Download DCS Sanskrit Ayurveda/Nighantu/Rasasastra corpus + Cologne dictionaries, ingest & sync."""
    from rediscover.domains.sanskrit_ayurveda.dictionaries import (
        SanskritDictionaryIndex,
        fetch_and_build_sanskrit_dictionary,
    )
    from rediscover.domains.sanskrit_ayurveda.fetcher import fetch_dcs_sanskrit_corpus

    console.print("[bold]Fetching Digital Corpus of Sanskrit (DCS) Ayurveda, Nighaṇṭu & Rasaśāstra works...[/bold]")
    res = fetch_dcs_sanskrit_corpus(
        cache_dir=cache_dir,
        target_dir=target_dir,
        background_dir=background_dir,
        on_progress=lambda m: console.print(f"[cyan]{m}[/cyan]"),
    )
    console.print(f"[green]Exported {res['target_count']} Sanskrit works + {res['background_count']} background works[/green]")

    console.print("[bold]Fetching Cologne Digital Sanskrit Dictionaries (Monier-Williams, Apte, St. Petersburg PW)...[/bold]")
    dres = fetch_and_build_sanskrit_dictionary(cache_dir=dict_cache, output_path=dict_index_path)
    console.print(f"[green]Sanskrit dictionary index built:[/green] {dres['counts']}")

    pack = get_domain_pack("sanskrit_ayurveda", min_key_len=4)
    bg_files = sorted(background_dir.glob("*.conllu"))
    if bg_files:
        vstats = build_reference_vocab_from_corpus(pack=pack, files=bg_files, output_path=vocab_path, min_docs=2)
        console.print(f"[cyan]Built Layer-0 General Sanskrit vocab:[/cyan] {vstats['vocab_size']:,} terms")
    ref_vocab, hf_vocab = (
        load_reference_vocab([vocab_path], high_freq_min_docs=2) if vocab_path.exists() else (set(), set())
    )
    mf = target_dir / "manifest.json"
    meta_map: dict[str, dict] = {}
    target_files: list[Path] = []
    seen_names: set[str] = set()
    if mf.exists():
        for entry in json.loads(mf.read_text(encoding="utf-8")):
            p = target_dir / entry["filename"]
            if p.exists():
                meta_map[entry["filename"]] = entry
                target_files.append(p)
                seen_names.add(p.name)
    for ocr_p in sorted(target_dir.glob("*.ocr.json")):
        if ocr_p.name not in seen_names:
            target_files.append(ocr_p)
            seen_names.add(ocr_p.name)

    store = RediscoverStore(db_path)
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=target_files,
            metadata_by_filename=meta_map,
            reference_vocab=ref_vocab,
            high_freq_vocab=hf_vocab,
            min_docs=2,
            reset_domain=True,
        )
        net = build_networks(store=store, domain="sanskrit_ayurveda", min_shared_clusters=2, min_co_docs=2)
        didx = SanskritDictionaryIndex(dict_index_path)
        dcounts = store.sync_dictionary_statuses(didx, domain="sanskrit_ayurveda")
        stats = store.summary_stats(domain="sanskrit_ayurveda")
    finally:
        store.close()
    console.print("[bold green]Sanskrit Ayurveda / Nighaṇṭu / Rasaśāstra corpus ingested & synced![/bold green]")
    for k, v in stats.items():
        console.print(f"  {k}: [bold]{v:,}[/bold]")
    console.print(f"  Dictionary statuses: {dcounts}")
    console.print(f"  Communities: {net['doc_communities']} text communities, {net['guild_communities']} ingredient guilds")


@app.command("fetch-syriac")
def fetch_syriac_cmd(
    out_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "syriac" / "tei",
        help="Output folder for Digital Syriac Corpus TEI-XML files",
    ),
    index_path: Path = typer.Option(
        DEFAULT_DATA_DIR / "vocabs" / "syriac_etymons.json",
        help="Output path for the compiled Syriac <-> Arabic consonant-skeleton etymon index",
    ),
    max_files: int = typer.Option(80, help="Max TEI-XML texts to download from srophe/syriac-corpus"),
) -> None:
    """Download Digital Syriac Corpus TEI-XML texts and build the Syriac etymon bridge index."""
    console.print(f"[bold]Fetching up to {max_files} Digital Syriac Corpus TEI-XML texts...[/bold]")
    files = fetch_syriac_corpus_tei(out_dir=out_dir, max_files=max_files)
    idx = build_syriac_etymon_index(files, output_path=index_path)
    console.print(
        f"[bold green]Built Syriac etymon index:[/bold green] {idx['document_count']} Syriac works, "
        f"{idx['total_tokens']:,} tokens, {idx['skeleton_count']:,} consonant skeletons -> {index_path}"
    )


@app.command("ingest-pgp")
def ingest_pgp_cmd(
    pgp_csv: Path = typer.Argument(..., help="Path to Princeton Geniza Project (PGP) CSV/TSV export"),
    out_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
        help="Destination corpus directory (drop straight into OpenITI target to cross-link via rasm!)",
    ),
    max_docs: int = typer.Option(200, help="Max medical/trade prescriptions to extract"),
) -> None:
    """Convert Princeton Geniza Project Judaeo-Arabic prescriptions into Rediscover corpus files."""
    written = export_pgp_csv_to_corpus(pgp_csv, out_dir=out_dir, max_docs=max_docs)
    console.print(f"[bold green]Exported {len(written)} Genizah documents[/bold green] -> {out_dir}")


@app.command("demo-metallurgy")
def demo_metallurgy_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    corpus_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "corpora" / "metallurgy_demo",
        help="Output folder for the 6-text early modern metallurgy & patent demo corpus",
    ),
) -> None:
    """Phase 5 validation: run the exact same core engine on early modern metallurgy & patent texts."""
    files = write_metallurgy_demo_corpus(corpus_dir)
    pack = get_domain_pack("historical_technical", min_key_len=4)
    store = RediscoverStore(db_path)
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=files,
            metadata_by_filename=None,
            reference_vocab=set(),
            high_freq_vocab=set(),
            min_docs=2,
            reset_domain=True,
        )
        net = build_networks(store=store, domain=pack.name, min_shared_clusters=1, min_co_docs=2)
        top = store.top_clusters(domain=pack.name, limit=15, exclude_near_known=True, min_variants=2)
    finally:
        store.close()

    console.print("[bold green]Phase 5 Historical Metallurgy & Patent Demo Complete![/bold green]")
    console.print(f"  Docs: {len(files)} | Text edges: {net['doc_edges']} ({net['doc_communities']} communities) | Guild edges: {net['guild_edges']}")
    table = Table(title="Unified Early Modern Spelling Variants (Multi-Variant Clusters)")
    table.add_column("Canonical", style="cyan")
    table.add_column("Variant Key", style="magenta")
    table.add_column("Docs", justify="right")
    table.add_column("Unified Variants")
    for c in top:
        vars_str = ", ".join(f"{k} ({v})" for k, v in c["variant_forms"].items())
        table.add_row(c["canonical_form"], c["variant_key"], str(c["doc_count"]), vars_str)
    console.print(table)


@app.command("build-network")
def build_network_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    min_shared: int = typer.Option(2, help="Min shared rare clusters for a Text<->Text edge"),
    min_co_docs: int = typer.Option(2, help="Min docs where two rare clusters co-occur in a passage"),
) -> None:
    """Build weighted Text<->Text & Ingredient Guild networks with Leiden communities."""
    store = RediscoverStore(db_path)
    try:
        net_stats = build_networks(
            store=store,
            min_shared_clusters=min_shared,
            min_co_docs=min_co_docs,
        )
    finally:
        store.close()
    console.print("[bold green]Networks & Leiden communities built![/bold green]")
    for k, v in net_stats.items():
        console.print(f"  {k}: [bold]{v:,}[/bold]")


@app.command("analyze")
def analyze_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    domain: str = typer.Option("arabic_premodern", help="Domain to analyze (arabic_premodern | greek_ancient | latin_medieval)"),
    dict_status: Optional[str] = typer.Option(None, help="Only clusters with this dictionary status (e.g. unattested, not_in_dicts)"),
    limit: int = typer.Option(10, help="Number of rare clusters to analyze & translate"),
    min_docs: int = typer.Option(2, help="Min manuscripts"),
    max_docs: Optional[int] = typer.Option(4, help="Max manuscripts (use 4 for rare tail, omit for all)"),
    min_variants: int = typer.Option(2, help="Min distinct spelling variants"),
    model: Optional[str] = typer.Option(None, help="Explicit Lemonade/Gemini model ID (auto-picks best if omitted)"),
    provider: str = typer.Option("lemonade", help="Provider: 'lemonade' or 'gemini'"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
    include_embeddings: bool = typer.Option(False, help="Also compute Qwen3-Embedding-8B homograph coherence"),
    force: bool = typer.Option(False, help="Re-analyze clusters that already have a cached dossier"),
) -> None:
    """Batch-generate English Philological Dossiers & passage translations via LemonadeSDK (or Gemini)."""
    store = RediscoverStore(db_path)
    router = LLMRouter(lemonade_url=base_url)
    try:
        candidates = store.top_clusters(
            domain=domain,
            limit=limit * 3,
            exclude_near_known=True,
            min_docs=min_docs,
            max_docs=max_docs,
            min_variants=min_variants,
            dict_status=dict_status,
        )
        done = 0
        for c in candidates:
            if not force and c.get("english_gloss"):
                continue
            cid = int(c["cluster_id"])
            console.print(f"Analyzing [cyan]{c['romanized']}[/cyan] ({c['canonical_form']}, {c['doc_count']} docs)...")
            try:
                dos = analyze_cluster(
                    store=store,
                    router=router,
                    cluster_id=cid,
                    model=model,
                    provider=provider,
                    role="dossier",
                    include_embeddings=include_embeddings,
                )
                console.print(
                    f"  -> [bold green]{dos['english_gloss']}[/bold green] "
                    f"[[magenta]{dos['category']}[/magenta], conf={dos['confidence']}] "
                    f"({len(dos.get('passage_translations', []))} passages translated)"
                )
                done += 1
            except Exception as exc:
                console.print(f"  -> [red]Skipped due to error:[/red] {exc}")
            if done >= limit:
                break
    finally:
        store.close()
    console.print(f"[bold green]Completed {done} English dossiers![/bold green]")


@app.command("embed-coherence")
def embed_coherence_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    limit: int = typer.Option(30, help="Number of clusters to score"),
    min_docs: int = typer.Option(2, help="Min manuscripts"),
    max_docs: Optional[int] = typer.Option(6, help="Max manuscripts"),
    model: Optional[str] = typer.Option(None, help="Embedding model ID (defaults to Qwen3-Embedding-8B-GGUF)"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Score cross-manuscript context coherence with local embeddings to flag rasm homographs."""
    store = RediscoverStore(db_path)
    router = LLMRouter(lemonade_url=base_url)
    try:
        candidates = store.top_clusters(
            limit=limit,
            exclude_near_known=True,
            min_docs=min_docs,
            max_docs=max_docs,
            min_variants=2,
        )
        for c in candidates:
            sem = score_cluster_coherence(store, router, int(c["cluster_id"]), embedding_model=model)
            flag = "[red]HOMOGRAPH?[/red]" if sem["homograph_flag"] else "[green]coherent[/green]"
            console.print(
                f"  {c['romanized']:<18} min={sem['semantic_min_sim']} mean={sem['semantic_mean_sim']} {flag}"
            )
    finally:
        store.close()


@app.command("serve")
def serve(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8088, help="Bind port"),
    lemonade_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Launch the interactive Web Explorer (graphs + RTL concordances + English Lemonade dossiers)."""
    import uvicorn

    from rediscover.ui.server import create_app

    console.print(f"[bold green]Rediscover Explorer[/bold green] -> http://{host}:{port}")
    uvicorn.run(create_app(db_path=db_path, lemonade_url=lemonade_url), host=host, port=port)


@app.command("report")
def report(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    limit: int = typer.Option(50, help="Number of top clusters to include"),
    min_variants: int = typer.Option(1, help="Filter to clusters with at least N distinct spelling variants"),
    include_near_known: bool = typer.Option(False, help="Include near-known noise-flagged clusters"),
    html_out: Optional[Path] = typer.Option(
        DEFAULT_DATA_DIR / "phase1_report.html",
        help="Write an RTL-friendly HTML inspection report",
    ),
    md_out: Optional[Path] = typer.Option(
        DEFAULT_DATA_DIR / "phase1_report.md",
        help="Write a UTF-8 Markdown inspection report",
    ),
) -> None:
    """Summarize Phase 1 discoveries and export RTL-readable HTML and Markdown reports."""
    store = RediscoverStore(db_path)
    try:
        stats = store.summary_stats()
        clusters = store.top_clusters(
            limit=limit,
            exclude_near_known=not include_near_known,
            min_variants=min_variants,
        )
        multi_variant = store.top_clusters(
            limit=25,
            exclude_near_known=True,
            min_variants=2,
        )
        rare_tail = store.top_clusters(
            limit=30,
            exclude_near_known=True,
            min_docs=2,
            max_docs=4,
            min_variants=2,
        )
        pairs = store.shared_text_pairs(limit=20)
        samples_by_cid = {
            c["cluster_id"]: store.cluster_samples(c["cluster_id"], per_doc=1, max_docs=4)
            for c in clusters
        }
        mv_samples = {
            c["cluster_id"]: store.cluster_samples(c["cluster_id"], per_doc=1, max_docs=4)
            for c in multi_variant
        }
        rare_samples = {
            c["cluster_id"]: store.cluster_samples(c["cluster_id"], per_doc=1, max_docs=4)
            for c in rare_tail
        }
    finally:
        store.close()

    console.print("[bold]Corpus & Cluster Summary[/bold]")
    for k, v in stats.items():
        console.print(f"  {k}: {v:,}")

    if md_out:
        lines: list[str] = [
            "# Rediscover — Phase 1 Signal Inspection Report",
            "",
            "## Summary Statistics",
            "",
            "| Metric | Count |",
            "|---|---:|",
        ]
        for k, v in stats.items():
            lines.append(f"| {k} | {v:,} |")

        lines += [
            "",
            "## Top Strongest Document Pairs (Shared Clean Rare Clusters)",
            "",
            "| Text A | Text B | Shared Clusters | Weighted Score |",
            "|---|---|---:|---:|",
        ]
        for p in pairs:
            lines.append(
                f"| `{p['doc_a']}` | `{p['doc_b']}` | {p['shared_clusters']} | {p['weighted_score']} |"
            )

        lines += [
            "",
            "## Multi-Variant Rasm Clusters (Catching Spelling / Dot-Shift Drift)",
            "",
        ]
        for idx, c in enumerate(multi_variant, 1):
            variants_str = ", ".join(f"`{k}` ({v})" for k, v in list(c["variant_forms"].items())[:6])
            lines.append(
                f"### {idx}. {c['canonical_form']} — rasm `{c['variant_key']}` "
                f"({c['doc_count']} docs, {c['total_occurrences']} occs, {c['attestation_kind']})"
            )
            lines.append(f"- Variants: {variants_str}")
            for s in mv_samples.get(c["cluster_id"], []):
                date_tag = f"{s['date_ah']} AH" if s["date_ah"] else "undated"
                lines.append(
                    f"  - **{s['doc_id']}** ({date_tag}): …{s['context_before']} **【{s['surface_form']}】** {s['context_after']}…"
                )
            lines.append("")

        lines += [
            "",
            "## Rare Tail Multi-Variant Clusters (2–4 Manuscripts Only — High Mystery Potential)",
            "",
        ]
        for idx, c in enumerate(rare_tail, 1):
            variants_str = ", ".join(f"`{k}` ({v})" for k, v in list(c["variant_forms"].items())[:6])
            lines.append(
                f"### {idx}. {c['canonical_form']} — rasm `{c['variant_key']}` "
                f"({c['doc_count']} docs, {c['total_occurrences']} occs, {c['attestation_kind']})"
            )
            lines.append(f"- Variants: {variants_str}")
            for s in rare_samples.get(c["cluster_id"], []):
                date_tag = f"{s['date_ah']} AH" if s["date_ah"] else "undated"
                lines.append(
                    f"  - **{s['doc_id']}** ({date_tag}): …{s['context_before']} **【{s['surface_form']}】** {s['context_after']}…"
                )
            lines.append("")

        lines += ["## Top Clean Rare/Unknown Clusters", ""]
        for idx, c in enumerate(clusters, 1):
            variants_str = ", ".join(f"`{k}` ({v})" for k, v in list(c["variant_forms"].items())[:6])
            lines.append(
                f"### {idx}. {c['canonical_form']} — rasm `{c['variant_key']}` "
                f"({c['doc_count']} docs, {c['total_occurrences']} occs, idf={c['idf_score']}, {c['attestation_kind']})"
            )
            lines.append(f"- Variants: {variants_str}")
            for s in samples_by_cid.get(c["cluster_id"], []):
                date_tag = f"{s['date_ah']} AH" if s["date_ah"] else "undated"
                lines.append(
                    f"  - **{s['doc_id']}** ({date_tag}): …{s['context_before']} **【{s['surface_form']}】** {s['context_after']}…"
                )
            lines.append("")

        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text("\n".join(lines), encoding="utf-8")
        console.print(f"Wrote Markdown report -> [green]{md_out}[/green]")

    if html_out:
        cards: list[str] = []
        for idx, c in enumerate(clusters, 1):
            variants_html = " · ".join(
                f"<span class='chip' dir='rtl'>{html.escape(k)} <small>({v})</small></span>"
                for k, v in list(c["variant_forms"].items())[:8]
            )
            occ_items = []
            for s in samples_by_cid.get(c["cluster_id"], []):
                date_tag = f"{s['date_ah']} AH" if s["date_ah"] else "undated"
                occ_items.append(
                    f"<div class='occ'>"
                    f"<div class='meta'>{html.escape(s['doc_id'])} ({date_tag})</div>"
                    f"<div class='ctx' dir='rtl'>…{html.escape(s['context_before'])} "
                    f"<mark>{html.escape(s['surface_form'])}</mark> "
                    f"{html.escape(s['context_after'])}…</div>"
                    f"</div>"
                )
            cards.append(
                f"<section class='card'>"
                f"<h3>{idx}. <span dir='rtl'>{html.escape(c['canonical_form'])}</span> "
                f"<span class='rasm' dir='rtl'>{html.escape(c['variant_key'])}</span>"
                f"<span class='badge {c['attestation_kind']}'>{c['attestation_kind']}</span></h3>"
                f"<div class='stats'>Docs: <b>{c['doc_count']}</b> | Occurrences: <b>{c['total_occurrences']}</b> | IDF: <b>{c['idf_score']}</b> | Max ctx sim: {c['max_context_sim']}</div>"
                f"<div class='variants'>{variants_html}</div>"
                f"{''.join(occ_items)}"
                f"</section>"
            )

        html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Rediscover Phase 1 Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; background: #0f1117; color: #e6edf3; }}
  h1, h2 {{ color: #f0f6fc; }}
  .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.75rem; margin-bottom: 2rem; }}
  .stat {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 0.75rem 1rem; }}
  .stat .k {{ font-size: 0.8rem; color: #8b949e; }}
  .stat .v {{ font-size: 1.4rem; font-weight: 700; color: #58a6ff; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1rem; }}
  .card h3 {{ margin: 0 0 0.4rem 0; display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; }}
  .rasm {{ background: #21262d; padding: 0.15rem 0.5rem; border-radius: 6px; font-family: 'Amiri', 'Traditional Arabic', serif; color: #d2a8ff; }}
  .badge {{ font-size: 0.75rem; padding: 0.15rem 0.5rem; border-radius: 999px; margin-left: auto; }}
  .badge.independent {{ background: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb; }}
  .badge.verbatim_reuse {{ background: #d2992233; color: #e3b341; border: 1px solid #d29922; }}
  .badge.mixed {{ background: #8957e533; color: #bc8cff; border: 1px solid #8957e5; }}
  .stats {{ font-size: 0.85rem; color: #8b949e; margin-bottom: 0.6rem; }}
  .variants {{ margin-bottom: 0.75rem; display: flex; gap: 0.4rem; flex-wrap: wrap; }}
  .chip {{ background: #21262d; border: 1px solid #30363d; padding: 0.15rem 0.55rem; border-radius: 6px; font-size: 1rem; }}
  .occ {{ border-top: 1px solid #21262d; padding: 0.5rem 0; }}
  .occ .meta {{ font-size: 0.8rem; color: #8b949e; margin-bottom: 0.2rem; }}
  .occ .ctx {{ font-size: 1.15rem; line-height: 1.8; font-family: 'Amiri', 'Segoe UI', serif; }}
  mark {{ background: #f0883e44; color: #ffa657; padding: 0 0.25rem; border-radius: 4px; font-weight: 700; }}
</style>
</head>
<body>
<h1>Rediscover — Phase 1 Signal Report</h1>
<div class="summary">
{''.join(f"<div class='stat'><div class='k'>{html.escape(k)}</div><div class='v'>{v:,}</div></div>" for k, v in stats.items())}
</div>
{''.join(cards)}
</body>
</html>"""
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(html_doc, encoding="utf-8")
        console.print(f"Wrote RTL HTML report -> [green]{html_out}[/green]")


# =====================================================================================
# Safety, reproducibility, evaluation & automation commands
# =====================================================================================

ALL_LANG_DOMAINS = ("arabic_premodern", "greek_ancient", "latin_medieval")


def _dict_index_for_domain(domain: str):
    if domain in {"greek_ancient", "latin_medieval"}:
        from rediscover.domains.classical_dictionaries import ClassicalDictionaryIndex

        fname = "official_dict_greek.json" if domain == "greek_ancient" else "official_dict_latin.json"
        return ClassicalDictionaryIndex(DEFAULT_DATA_DIR / "vocabs" / fname, domain=domain)
    return OfficialDictionaryIndex(DEFAULT_DATA_DIR / "vocabs" / "official_dictionaries.json")


@app.command("backup")
def backup_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    keep: int = typer.Option(3, help="Number of rotating full-DB backups to keep"),
) -> None:
    """Consistent online backup of rediscover.db + curation vault sync + git-trackable curation JSON."""
    from rediscover.core.curation import backup_database

    store = RediscoverStore(db_path)
    try:
        counts = store.sync_curation()
        export = store.vault.export_path if store.vault else None
    finally:
        store.close()
    dest = backup_database(db_path, db_path.parent / "backups", keep=keep)
    console.print(f"[bold green]Curation vault synced:[/bold green] {counts}")
    console.print(f"  Git-trackable curation export -> [cyan]{export}[/cyan]")
    console.print(f"  Full DB backup ({dest.stat().st_size / 1e6:,.0f} MB) -> [cyan]{dest}[/cyan] (keeping last {keep})")


@app.command("curation")
def curation_cmd(
    action: str = typer.Argument("stats", help="stats | export | restore | import"),
    path: Optional[Path] = typer.Option(None, help="JSON file for 'import' (defaults to data/curation/curation_export.json)"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Manage the rebuild-proof Curation Vault (dossiers, verified glosses, bookmarks, triage, OCR flags)."""
    store = RediscoverStore(db_path)
    try:
        vault = store.vault
        if vault is None:
            console.print("[red]Curation vault disabled.[/red]")
            raise typer.Exit(code=1)
        if action == "export":
            console.print(f"[green]Synced:[/green] {store.sync_curation()} -> {vault.export_path}")
        elif action == "restore":
            console.print(f"[green]Restored into rediscover.db:[/green] {store.restore_curation()}")
        elif action == "import":
            src = path or vault.export_path
            console.print(f"[green]Imported into vault:[/green] {vault.import_json(src)}")
            console.print(f"[green]Restored into rediscover.db:[/green] {store.restore_curation()}")
        else:
            console.print(f"[bold]Curation vault[/bold] ({vault.path}): {vault.stats()}")
    finally:
        store.close()


@app.command("mine-synonyms")
def mine_synonyms_cmd(
    domain: str = typer.Option("all", help="arabic_premodern | greek_ancient | latin_medieval | all"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Harvest explicit 'called in Persian / Greek / Berber / Syriac ...' statements from the primary sources."""
    from rediscover.core.synonyms import mine_explicit_synonyms

    targets = ALL_LANG_DOMAINS if domain == "all" else (domain,)
    store = RediscoverStore(db_path)
    try:
        for dom in targets:
            res = mine_explicit_synonyms(store, dom)
            console.print(
                f"[bold green]{dom}[/bold green]: {res['mined']} explicit synonym statements "
                f"({res.get('anchored_to_clusters', 0)} anchored to rare clusters) — {res['by_language']}"
            )
    finally:
        store.close()


@app.command("build-xlinks")
def build_xlinks_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    limit_cognates: int = typer.Option(80, help="Top-N cross-lingual bridges to enrich (UI default 80)"),
    limit_guild: int = typer.Option(30, help="Max non-cognate guild candidates (UI default 30)"),
) -> None:
    """Precompute & cache cross-lingual bridges so the Cross-Cultural tab loads instantly."""
    import time

    from rediscover.core.cross_lingual import get_cross_lingual_bridges_cached

    store = RediscoverStore(db_path)
    syr = SyriacEtymonIndex(db_path.parent / "vocabs" / "syriac_etymons.json")
    try:
        t0 = time.time()
        res = get_cross_lingual_bridges_cached(store, syr, limit_cognates=limit_cognates, limit_guild_candidates=limit_guild, force=True)
    finally:
        store.close()
    console.print(
        f"[bold green]Cross-lingual cache built in {time.time() - t0:.1f}s:[/bold green] "
        f"{res['cognate_bridge_count']} bridges, {res.get('trilingual_bridge_count', 0)} live 3-way, "
        f"{len(res.get('unknown_translation_candidates', []))} Ar↔Gr + {len(res.get('unknown_latin_candidates', []))} Ar↔La guild candidates"
    )


@app.command("eval-xlinks")
def eval_xlinks_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Score the cross-lingual matcher against gold positives/negatives; writes data/eval/xling_eval_latest.json."""
    from rediscover.core.cross_lingual import get_cross_lingual_bridges_cached
    from rediscover.core.xling_eval import evaluate_cross_lingual, write_eval_report

    store = RediscoverStore(db_path)
    syr = SyriacEtymonIndex(db_path.parent / "vocabs" / "syriac_etymons.json")
    try:
        res = get_cross_lingual_bridges_cached(store, syr)
        report = evaluate_cross_lingual(store, res)
    finally:
        store.close()
    out = write_eval_report(report, db_path.parent / "eval")
    table = Table(title="Latin attachment precision by match kind")
    for col in ("kind", "precision", "correct", "incorrect", "unverifiable", "needs_review"):
        table.add_column(col)
    for kind, v in sorted(report["latin_attachment_precision"].items()):
        table.add_row(kind, str(v.get("precision")), str(v.get("correct", 0)), str(v.get("incorrect", 0)), str(v.get("unverifiable", 0)), str(v.get("needs_review", 0)))
    console.print(table)
    for s in report.get("english_pivot_samples_for_review", [])[:12]:
        console.print(f"  [dim]pivot for review:[/dim] {s}")
    console.print(f"Gold negatives hit: [bold]{len(report['gold_negatives_hit'])}/{report['gold_negatives_checked']}[/bold] {report['gold_negatives_hit']}")
    console.print(f"Lexicon 3-way recall: {report['lexicon_trilingual_recall']}")
    console.print(f"Report -> [cyan]{out}[/cyan]")


@app.command("expand")
def expand_cmd(
    target: str = typer.Argument(
        ...,
        help="genizah | openiti-material | greek-galen | greek-byzantine | greek-hippocratic | greek-ddbdp | papyri | latin-medieval | latin-receptaria",
    ),
    to: int = typer.Option(1000, help="genizah: total Genizah documents to export"),
    max_works: int = typer.Option(40, help="greek-galen: max additional Galenic treatises to add"),
    rebuild: bool = typer.Option(False, help="Re-run the domain pipeline + networks after expanding"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Top up partially-sampled corpora we already integrate (one command per source)."""
    if target == "genizah":
        res = fetch_pgp_genizah_medical(
            cache_dir=DEFAULT_DATA_DIR / "corpora" / "pgp",
            out_dir=DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
            max_docs=to,
            force=False,
        )
        console.print(f"[bold green]Genizah now exports {res['exported_docs']} documents[/bold green] ({res['metadata_matches']} metadata matches)")
        if rebuild:
            run(
                corpus_dir=DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
                domain="arabic_premodern",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "arabic_layer0_general.json",
                extra_vocab=None,
                db_path=db_path,
                min_docs=2,
                min_key_len=4,
            )
    elif target == "greek-galen":
        from rediscover.domains.greek_ancient.fetcher import fetch_galen_extended

        res = fetch_galen_extended(DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target", max_works=max_works)
        console.print(f"[bold green]Added {res['added']} Galenic treatises[/bold green] (manifest now {res['manifest_works']} Greek works)")
        if rebuild:
            fetch_greek_cmd(
                target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
                background_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "background",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "greek_layer0_general.json",
                db_path=db_path,
            )
    elif target == "greek-byzantine":
        from rediscover.domains.greek_ancient.fetcher import fetch_byzantine_greek_corpus

        res = fetch_byzantine_greek_corpus(DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target")
        console.print(
            f"[bold green]Added {res['added']} Late Antique / Byzantine Greek medical works[/bold green] "
            f"(skipped {res['skipped']}; manifest now {res['manifest_works']} Greek works)"
        )
        if rebuild:
            fetch_greek_cmd(
                target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
                background_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "background",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "greek_layer0_general.json",
                db_path=db_path,
            )
    elif target == "greek-hippocratic":
        from rediscover.domains.greek_ancient.fetcher import fetch_hippocratic_pharma_corpus

        res = fetch_hippocratic_pharma_corpus(DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target")
        console.print(
            f"[bold green]Added {res['added']} Hippocratic therapeutic & Alexander of Aphrodisias works[/bold green] "
            f"(skipped {res['skipped']}; manifest now {res['manifest_works']} Greek works)"
        )
        if rebuild:
            fetch_greek_cmd(
                target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
                background_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "background",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "greek_layer0_general.json",
                db_path=db_path,
            )
    elif target == "greek-ddbdp":
        from rediscover.domains.greek_ancient.fetcher import fetch_ddbdp_medical_papyri

        res = fetch_ddbdp_medical_papyri(
            hgv_xml_path=DEFAULT_DATA_DIR / "corpora" / "papyri_hgv" / "HGV.xml",
            target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
            max_docs=to,
        )
        console.print(
            f"[bold green]Exported {res['exported_docs']} DDbDP documentary medical/druggist papyri[/bold green] "
            f"({res['bridge_3rd_8th_c_docs']} in 3rd–8th c. CE bridge; manifest now {res['manifest_works']} Greek works)"
        )
        if rebuild:
            fetch_greek_cmd(
                target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
                background_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "background",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "greek_layer0_general.json",
                db_path=db_path,
            )
    elif target == "papyri":
        from rediscover.domains.greek_ancient.fetcher import fetch_dclp_medical_papyri

        res = fetch_dclp_medical_papyri(
            cache_dir=DEFAULT_DATA_DIR / "corpora" / "papyri_dclp_repo",
            target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
            max_docs=to,
            on_progress=lambda msg: console.print(f"[cyan]{msg}[/cyan]"),
        )
        console.print(
            f"[bold green]Exported {res['exported_docs']} DCLP medical papyri[/bold green] "
            f"({res['bridge_3rd_8th_c_docs']} in 3rd–8th c. CE bridge; "
            f"{res['medical_matches']} matches out of {res['scanned_xml']:,} DCLP XMLs; "
            f"manifest now {res['manifest_works']} Greek works)"
        )
        if rebuild:
            fetch_greek_cmd(
                target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
                background_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "background",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "greek_layer0_general.json",
                db_path=db_path,
            )
    elif target == "openiti-material":
        from rediscover.domains.arabic_premodern.fetcher import fetch_openiti_material_culture_pack

        res = fetch_openiti_material_culture_pack(
            meta_cache=DEFAULT_DATA_DIR / "corpora" / "openiti" / "OpenITI_metadata_light.csv",
            target_dir=DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
        )
        console.print(
            f"[bold green]Added {res['added']} Arabic Material Culture / Trade / Crafts OpenITI works[/bold green] "
            f"(matched {res['matched_in_metadata']}, skipped {len(res['skipped'])}; manifest now {res['manifest_total']} works)"
        )
        if rebuild:
            run(
                corpus_dir=DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
                domain="arabic_premodern",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "arabic_layer0_general.json",
                extra_vocab=None,
                db_path=db_path,
                min_docs=2,
                min_key_len=4,
            )
    elif target == "latin-medieval":
        from rediscover.domains.latin_medieval.fetcher import fetch_latin_medical_corpus

        res = fetch_latin_medical_corpus(
            target_dir=DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "target",
            background_dir=DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "background",
        )
        console.print(
            f"[bold green]Latin corpus now has {res['target_count']} works[/bold green] "
            f"(+{res['background_count']} background prose works)"
        )
        if rebuild:
            fetch_latin_cmd(
                target_dir=DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "target",
                background_dir=DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "background",
                vocab_path=DEFAULT_DATA_DIR / "vocabs" / "layer0_latin_general.json",
                db_path=db_path,
            )
    elif target == "latin-receptaria":
        console.print(
            "[yellow]Not automatable yet:[/yellow] Marcellus Empiricus, Scribonius Largus & Pseudo-Apuleius "
            "are not in Perseus/Latin Library; Corpus Corporum or IIIF + OCR needed (roadmap)."
        )
    else:
        console.print(f"[red]Unknown expand target '{target}'.[/red]")
        raise typer.Exit(code=1)


@app.command("rebuild-all")
def rebuild_all_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    skip_arabic: bool = typer.Option(False, help="Skip the (slow) 350-document Arabic re-ingestion"),
    skip_backup: bool = typer.Option(False, help="Skip the pre-rebuild DB backup"),
) -> None:
    """Reproduce every domain from local manifests: ingest → dictionaries → synonyms → xlinks → eval (curation auto-restored)."""
    if not skip_backup and db_path.exists():
        backup_cmd(db_path=db_path, keep=3)
    if not skip_arabic:
        console.rule("[bold]Arabic (OpenITI + Genizah + Cookbooks + OCR)")
        run(
            corpus_dir=DEFAULT_DATA_DIR / "corpora" / "openiti" / "target",
            domain="arabic_premodern",
            vocab_path=DEFAULT_DATA_DIR / "vocabs" / "arabic_layer0_general.json",
            extra_vocab=None,
            db_path=db_path,
            min_docs=2,
            min_key_len=4,
        )
    console.rule("[bold]Ancient Greek (First1KGreek)")
    fetch_greek_cmd(
        target_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "target",
        background_dir=DEFAULT_DATA_DIR / "corpora" / "greek_ancient" / "background",
        vocab_path=DEFAULT_DATA_DIR / "vocabs" / "greek_layer0_general.json",
        db_path=db_path,
    )
    console.rule("[bold]Classical & Medieval Latin")
    fetch_latin_cmd(
        target_dir=DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "target",
        background_dir=DEFAULT_DATA_DIR / "corpora" / "latin_medieval" / "background",
        vocab_path=DEFAULT_DATA_DIR / "vocabs" / "layer0_latin_general.json",
        db_path=db_path,
    )
    console.rule("[bold]Official dictionaries, synonyms, cross-links, evaluation")
    store = RediscoverStore(db_path)
    try:
        for dom in ALL_LANG_DOMAINS:
            didx = _dict_index_for_domain(dom)
            if didx.stats().get("loaded"):
                console.print(f"  {dom} dict sync: {store.sync_dictionary_statuses(didx, domain=dom)}")
        console.print(f"  Curation restored: {store.restore_curation()}")
    finally:
        store.close()
    mine_synonyms_cmd(domain="all", db_path=db_path)
    build_xlinks_cmd(db_path=db_path, limit_cognates=80, limit_guild=30)
    eval_xlinks_cmd(db_path=db_path)
    console.print("[bold green]Rebuild complete.[/bold green]")


@app.command("nightly")
def nightly_cmd(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    domains: str = typer.Option("greek_ancient,latin_medieval,arabic_premodern", help="Comma-separated domains"),
    dossiers_per_domain: int = typer.Option(8, help="New Lemonade dossiers per domain (unattested clusters first)"),
    research: bool = typer.Option(True, help="Also run the Autonomous Researcher per domain"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Unattended overnight run: backup → new dossiers → research reports → xlinks → eval → log to RESEARCH_ROADMAP.md."""
    from datetime import datetime

    from rediscover.core.cross_lingual import get_cross_lingual_bridges_cached
    from rediscover.core.xling_eval import evaluate_cross_lingual, write_eval_report

    started = datetime.now()
    log: list[str] = []
    backup_cmd(db_path=db_path, keep=3)
    router = LLMRouter(lemonade_url=base_url)
    syr = SyriacEtymonIndex(db_path.parent / "vocabs" / "syriac_etymons.json")
    store = RediscoverStore(db_path)
    try:
        for dom in [d.strip() for d in domains.split(",") if d.strip()]:
            done, new_glosses = 0, []
            for dstat in ("unattested", "unrecorded_variant", None):
                if done >= dossiers_per_domain:
                    break
                cands = store.top_clusters(domain=dom, limit=dossiers_per_domain * 4, min_docs=2, dict_status=dstat)
                for c in cands:
                    if done >= dossiers_per_domain:
                        break
                    if c.get("english_gloss"):
                        continue
                    try:
                        dos = analyze_cluster(store=store, router=router, cluster_id=int(c["cluster_id"]), role="dossier")
                        done += 1
                        new_glosses.append(f"{c['romanized']} → {dos.get('english_gloss', '')}")
                    except Exception as exc:  # Lemonade offline etc.
                        log.append(f"- `{dom}`: dossier error ({exc.__class__.__name__}); stopping this domain")
                        break
            log.append(f"- `{dom}`: **{done}** new AI dossiers" + (f" — e.g. {'; '.join(new_glosses[:4])}" if new_glosses else ""))
            if research:
                try:
                    plan = propose_research_plan(store, syriac_index=syr, domain=dom, max_targets=5)
                    rep = execute_research_plan(
                        store=store, router=router, reports_dir=db_path.parent / "research_reports",
                        plan=plan, syriac_index=syr, run_llm=True,
                    )
                    log.append(f"  - research report: `{Path(rep['markdown_path']).name}`")
                except Exception as exc:
                    log.append(f"  - research skipped ({exc.__class__.__name__})")
        xres = get_cross_lingual_bridges_cached(store, syr, force=True)
        report = evaluate_cross_lingual(store, xres)
        write_eval_report(report, db_path.parent / "eval")
        prec = report["latin_attachment_precision"].get("ALL", {}).get("precision")
        log.append(
            f"- cross-lingual: {xres['cognate_bridge_count']} bridges, {xres.get('trilingual_bridge_count', 0)} live 3-way; "
            f"Latin-attachment precision = {prec}; gold negatives hit = {len(report['gold_negatives_hit'])}"
        )
        store.sync_curation()
    finally:
        store.close()

    roadmap = Path("RESEARCH_ROADMAP.md")
    header = "## 4. Automated Nightly Log"
    entry = f"\n### {started:%Y-%m-%d %H:%M} (took {(datetime.now() - started).seconds // 60} min)\n" + "\n".join(log) + "\n"
    if roadmap.exists():
        txt = roadmap.read_text(encoding="utf-8")
        if header not in txt:
            txt += f"\n---\n\n{header}\n\n> Appended automatically by `rediscover nightly`. AI dossiers are hypotheses until human-verified.\n"
        roadmap.write_text(txt + entry, encoding="utf-8")
    console.print("[bold green]Nightly run complete.[/bold green]\n" + "\n".join(log))


@app.command("stale")
def stale_cmd(
    domain: Optional[str] = typer.Option(None, help="Filter by domain (or omit for all domains)"),
    limit: int = typer.Option(20, help="Max stale dossiers to display or re-analyze"),
    reanalyze: bool = typer.Option(False, help="Re-analyze stale dossiers on Lemonade (preserving old versions only on factual/nuance evolution)"),
    model: Optional[str] = typer.Option(None, help="Optional Lemonade model ID"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """List analyzed dossiers whose corpus/synonym/bridge evidence grew, optionally re-analyzing them."""
    from rediscover.core.memory import compute_batch_staleness

    store = RediscoverStore(db_path)
    try:
        rep = compute_batch_staleness(store, domain=domain, limit=limit)
        items = rep.get("items") or []
        console.print(
            f"[bold]Evidence Staleness Audit:[/bold] [yellow]{rep['stale_count']}[/yellow] / {rep['total_dossiers']} dossiers have new evidence."
        )
        tbl = Table(show_header=True, header_style="bold cyan")
        tbl.add_column("ID", justify="right")
        tbl.add_column("Domain")
        tbl.add_column("Term")
        tbl.add_column("Current Gloss")
        tbl.add_column("New Evidence")
        for it in items:
            tbl.add_row(
                str(it["cluster_id"]),
                it["domain"],
                it["romanized"],
                (it["english_gloss"] or "")[:36],
                "; ".join(it["reasons"][:3]),
            )
        console.print(tbl)
        if reanalyze and items:
            router = LLMRouter()
            evolved = 0
            discarded = 0
            for it in items:
                res = analyze_cluster(
                    store=store,
                    router=router,
                    cluster_id=int(it["cluster_id"]),
                    model=model,
                    judge_evolution=True,
                )
                ev = res.get("evolution") or {}
                if ev.get("archived_old"):
                    evolved += 1
                    console.print(f"  [green]EVOLVED[/green] {it['romanized']}: {ev.get('change_summary')}")
                else:
                    discarded += 1
                    console.print(f"  [dim]UNCHANGED[/dim] {it['romanized']}: rephrasing discarded, snapshot updated")
            console.print(f"[bold green]Done:[/bold green] {evolved} evolved (old kept), {discarded} mere rephrasings discarded.")
    finally:
        store.close()


@app.command("clean-pgp")
def clean_pgp_cmd(
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, help="Root data directory"),
    max_docs: int = typer.Option(600, help="Max genuine primary PGP transcriptions to export"),
) -> None:
    """Re-export Cairo Genizah PGP corpus strictly from primary transcriptions (purging leaked translations)."""
    cache_dir = data_dir / "corpora" / "pgp"
    out_dir = data_dir / "corpora" / "openiti" / "target"
    res = fetch_pgp_genizah_medical(cache_dir=cache_dir, out_dir=out_dir, max_docs=max_docs, force=False, clean_stale=True)
    console.print(
        f"[bold green]Clean PGP export complete:[/bold green] "
        f"removed_stale={res['removed_stale']}, skipped_translations={res['skipped_translations']}, "
        f"exported_primary_transcriptions={res['exported_docs']} -> {res['out_dir']}"
    )


@app.command("bench-ocr")
def bench_ocr_cmd(
    limit: int = typer.Option(6, help="Number of transcribed PGP Genizah fragments with IIIF scans to test"),
    script: str = typer.Option("any", help="Script filter: any | arabic | hebrew"),
    iiif_width: int = typer.Option(2600, help="IIIF image width in pixels"),
    kraken_preset: Optional[str] = typer.Option(None, help="Optional Kraken preset override (arabic_muharaf | hebrew_biblia | hebrew_sephardi)"),
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, help="Root data directory"),
) -> None:
    """Benchmark manuscript preprocessing recipes against real human-transcribed PGP Genizah fragments (CER/WER/Rasm-CER)."""
    from rediscover.ocr.benchmark import run_ocr_preprocessing_benchmark

    console.print(f"[bold]Running PGP Ground-Truth OCR Preprocessing Benchmark[/bold] (limit={limit}, script={script}, width={iiif_width}px)...")
    rep = run_ocr_preprocessing_benchmark(
        data_root=data_dir,
        eval_dir=data_dir / "eval",
        limit=limit,
        script=script,
        iiif_width=iiif_width,
        kraken_preset=kraken_preset,
    )
    tbl = Table(title=f"OCR Benchmark Winner: {rep.get('best_recipe') or 'n/a'} (N={rep['fragments_tested']})")
    tbl.add_column("Recipe", style="cyan")
    tbl.add_column("N", justify="right")
    tbl.add_column("Mean CER ↓", justify="right")
    tbl.add_column("Mean Rasm-CER ↓", justify="right")
    tbl.add_column("Rasm Recall ↑", justify="right")
    tbl.add_column("Yield Ratio", justify="right")
    for rec, s in (rep.get("summary_by_recipe") or {}).items():
        if not s.get("n"):
            continue
        tbl.add_row(
            rec,
            str(s["n"]),
            f"{s['mean_cer']:.3f}",
            f"{s['mean_rasm_cer']:.3f}",
            f"{s['mean_rasm_recall']:.3f}",
            f"{s['mean_yield_ratio']:.2f}",
        )
    console.print(tbl)
    console.print(f"Saved report -> [green]{data_dir / 'eval' / 'ocr_bench_latest.md'}[/green]")


@app.command("agent-research")
def agent_research_cmd(
    goal: str = typer.Argument(
        "Investigate top clean dictionary-unmatched terms, protocols, or corpus gaps, rule out false positives, and identify corroborating primary manuscripts.",
        help="Open-ended research question or goal for the autonomous agent",
    ),
    domain: str = typer.Option("arabic_premodern", help="Primary domain"),
    playbook: str = typer.Option("mystery_lexicon", help="Research playbook ID (run `rediscover playbooks` to list)"),
    lens: str = typer.Option("general_research", help="Active research lens ID (run `rediscover lenses` to list)"),
    instructions: str = typer.Option("", help="Optional custom research instructions or guardrails"),
    max_steps: int = typer.Option(8, help="Maximum Observe/Think/Act steps"),
    allow_fetch: bool = typer.Option(False, help="Allow the agent to download and Kraken-OCR new IIIF folios live"),
    skeptic: bool = typer.Option(True, "--skeptic/--no-skeptic", help="Run adversarial Skeptic critique before promoting leads"),
    min_free_gb: float = typer.Option(20.0, help="Disk space safety floor (GB): refuse IIIF downloads if free disk falls below this"),
    max_scan_cache_gb: float = typer.Option(10.0, help="Max total size of data/scans/ cache (GB) before refusing new downloads"),
    max_fetches: int = typer.Option(3, help="Max live IIIF downloads per agent run"),
    model: Optional[str] = typer.Option(None, help="Optional Lemonade model override"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Run the bounded tool-using Agentic Auto-Researcher (Scientist + Skeptic + Playbooks)."""
    from rediscover.core.agentic_researcher import AgenticResearcher

    store = RediscoverStore(db_path)
    syr = SyriacEtymonIndex(db_path.parent / "vocabs" / "syriac_etymons.json")
    router = LLMRouter(lemonade_url=base_url)
    try:
        agent = AgenticResearcher(
            store=store,
            router=router,
            data_root=db_path.parent,
            syriac_index=syr,
            allow_fetch=allow_fetch,
            model=model,
            min_free_gb=min_free_gb,
            max_scan_cache_gb=max_scan_cache_gb,
            max_fetches_per_run=max_fetches,
            enable_skeptic=skeptic,
        )
        res = agent.run(
            goal=goal,
            domain=domain,
            max_steps=max_steps,
            reports_dir=db_path.parent / "research_reports",
            on_progress=lambda p, msg: console.print(f"[dim][{int(p * 100):2d}%][/dim] {msg}"),
            playbook=playbook,
            lens=lens,
            custom_instructions=instructions,
        )
        rep = res.get("report") or {}
        sk = res.get("skeptic_review") or {}
        hyp = res.get("hypothesis") or {}
        console.print(f"\n[bold green]Agentic Research Complete:[/bold green] {rep.get('title', res['run_id'])}")
        console.print(
            f"Scientist Verdict: [cyan]{rep.get('verdict', 'open')}[/cyan]"
            + (f" | Skeptic: [magenta]{sk.get('overall_verdict')}[/magenta]" if sk else "")
            + (f" | Hypothesis `{hyp.get('hyp_id')}` -> [bold]{hyp.get('status')}[/bold]" if hyp else "")
            + f" | Steps: {res['steps_taken']}"
        )
        console.print(f"Summary: {rep.get('executive_summary', '')}")
        if sk.get("summary"):
            console.print(f"[yellow]Skeptic Critique:[/yellow] {sk['summary']}")
        if res.get("md_path"):
            console.print(f"Lab Report -> [bold]{res['md_path']}[/bold]")
    finally:
        store.close()


@app.command("social-serve")
def social_serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8089, help="Bind port (separate from main :8088 Explorer)"),
    social_db_path: Path = typer.Option(Path("data/social.db"), help="Separate SQLite DB for Rediscover Social"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Launch Rediscover Social (Ancient Correspondence, Gossip & Signed Social Graph) standalone."""
    import uvicorn
    from rediscover.social.router import create_social_app

    console.print(f"[bold magenta]Rediscover Social[/bold magenta] -> http://{host}:{port}  (DB: {social_db_path})")
    uvicorn.run(create_social_app(social_db_path=social_db_path, lemonade_url=base_url), host=host, port=port)


@app.command("ocr-serve")
def ocr_serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8090, help="Bind port (standalone OCR & Paleography Studio)"),
    data_root: Path = typer.Option(Path("data"), help="Root data directory (scans & corpora)"),
    db_path: Path = typer.Option(Path("data/rediscover.db"), help="Rediscover Explorer DB for cross-import"),
    social_db_path: Path = typer.Option(Path("data/social.db"), help="Rediscover Social DB for cross-import"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Launch standalone Rediscover OCR & Paleography Studio (layout, dewarping, joins, stylometry & cross-import)."""
    import uvicorn
    from rediscover.ocr_studio.router import create_ocr_studio_app

    console.print(f"[bold cyan]Rediscover OCR Studio[/bold cyan] -> http://{host}:{port}  (Cross-import: Explorer + Social)")
    uvicorn.run(
        create_ocr_studio_app(
            data_root=data_root,
            db_path=db_path,
            social_db_path=social_db_path,
            lemonade_url=base_url,
        ),
        host=host,
        port=port,
    )


@app.command("social-ingest")
def social_ingest(
    archive: str = typer.Option("cairo_genizah_letters", help="cairo_genizah_letters | vindolanda_tablets | zenon_archive | oxyrhynchus_letters"),
    max_letters: int = typer.Option(120, help="Max letters to ingest"),
    topic_filter: str = typer.Option("", help="Optional keyword filter for Cairo Genizah letters"),
    social_db_path: Path = typer.Option(Path("data/social.db"), help="Separate SQLite DB for Rediscover Social"),
) -> None:
    """Ingest an open historical correspondence archive into data/social.db."""
    from rediscover.social.fetchers import fetch_and_ingest_epidoc_archive, ingest_genizah_personal_letters
    from rediscover.social.store import SocialStore

    st = SocialStore(social_db_path)
    try:
        if archive == "cairo_genizah_letters":
            res = ingest_genizah_personal_letters(st, max_letters=max_letters, topic_filter=topic_filter)
        else:
            res = fetch_and_ingest_epidoc_archive(st, archive_key=archive, max_letters=max_letters)
        console.print(f"[bold green]Ingested:[/bold green] {res}")
    finally:
        st.close()


@app.command("audit-lexicon")
def audit_lexicon_cmd(
    domain: str = typer.Option("all", help="Domain: all | arabic_premodern | greek_ancient | latin_medieval | sanskrit_ayurveda"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="Rediscover SQLite database (opened read-only)"),
    audit_db_path: Path = typer.Option(DEFAULT_DATA_DIR / "vocabs" / "lexicon_audit.sqlite", help="Resumable audit SQLite database"),
    vocabs_dir: Path = typer.Option(DEFAULT_DATA_DIR / "vocabs", help="Compiled dictionaries directory"),
    report_path: Path = typer.Option(DEFAULT_DATA_DIR / "research_reports" / "lexicon_audit_report.md", help="Output Markdown report"),
    run_tier0: bool = typer.Option(True, help="Run Tier 0 upgraded local dictionary recheck"),
    run_tier1_embed: bool = typer.Option(False, help="Run Tier 1 local Lemonade embedding similarity pre-filter"),
    run_tier2_llm: bool = typer.Option(False, help="Run Tier 2 batched LLM sense-comparison (16 words/call)"),
    run_tier3_web: bool = typer.Option(False, help="Run Tier 3 batched Wiktionary web lookup (50 words/req)"),
    max_llm_per_domain: int = typer.Option(250, help="Max pending clusters per domain for Tier 2 LLM batching"),
    batch_size: int = typer.Option(8, help="Words per LLM batch prompt in Tier 2"),
    max_web_per_domain: int = typer.Option(300, help="Max unmatched clusters per domain for Tier 3 Wiktionary lookup"),
    provider: str = typer.Option("lemonade", help="LLM provider for Tier 2: lemonade | gemini"),
    model: Optional[str] = typer.Option(None, help="Optional LLM model override for Tier 2"),
    base_url: str = typer.Option(DEFAULT_LEMONADE_URL, help="Lemonade Server API base URL"),
) -> None:
    """Run non-disruptive multi-tier lexicon audit & sense-shift detection over 'not in dicts' clusters."""
    from rediscover.core.lexicon_audit import (
        ALL_DOMAINS,
        generate_lexicon_audit_report,
        run_tier0_local_recheck,
        run_tier1_embedding_prefilter,
        run_tier2_batched_llm_audit,
        run_tier3_web_lookup,
    )

    doms = ALL_DOMAINS if domain == "all" else (domain,)
    if run_tier0:
        console.print(f"[bold]Tier 0:[/bold] Local multi-sense recheck ({', '.join(doms)})...")
        r0 = run_tier0_local_recheck(db_path, audit_db_path, vocabs_dir=vocabs_dir, domains=doms)
        console.print(f"[green]Tier 0 done in {r0['elapsed_s']}s:[/green] {json.dumps(r0['domains'], ensure_ascii=False)}")

    if run_tier3_web:
        console.print(f"[bold]Tier 3:[/bold] Batched Wiktionary web lookup (50 words/req)...")
        r3 = run_tier3_web_lookup(audit_db_path, domains=doms, limit_per_domain=max_web_per_domain)
        console.print(f"[cyan]Tier 3 done in {r3['elapsed_s']}s:[/cyan] {json.dumps(r3['domains'], ensure_ascii=False)}")

    router = LLMRouter(lemonade_url=base_url) if (run_tier1_embed or run_tier2_llm) else None
    if run_tier1_embed:
        console.print("[bold]Tier 1:[/bold] Local embedding similarity pre-filter...")
        r1 = run_tier1_embedding_prefilter(audit_db_path, router=router, domains=doms)
        console.print(f"[cyan]Tier 1 done in {r1['elapsed_s']}s:[/cyan] {json.dumps(r1['domains'], ensure_ascii=False)}")

    if run_tier2_llm:
        console.print(f"[bold]Tier 2:[/bold] Batched LLM sense-comparison ({provider}, {batch_size} words/prompt)...")
        r2 = run_tier2_batched_llm_audit(
            audit_db_path,
            router=router,
            domains=doms,
            batch_size=batch_size,
            max_items_per_domain=max_llm_per_domain,
            provider=provider,
            model=model,
        )
        console.print(f"[magenta]Tier 2 done in {r2['elapsed_s']}s:[/magenta] {json.dumps(r2['domains'], ensure_ascii=False)}")

    rep = generate_lexicon_audit_report(audit_db_path, output_md_path=report_path)
    console.print(f"[bold green]Lexicon audit report written ->[/bold green] {rep['report_path']}")


@app.command("lenses")
def lenses_cmd(
    data_root: Path = typer.Option(DEFAULT_DATA_DIR, help="Data root (also loads custom `data/lenses/*.yaml`)"),
) -> None:
    """List available built-in and custom Research Lenses for general-purpose exploration."""
    from rediscover.core.lenses import list_research_lenses

    table = Table(title="Rediscover Research Lenses")
    table.add_column("ID", style="cyan")
    table.add_column("Label", style="bold")
    table.add_column("Default Disciplines")
    table.add_column("Description")
    for lens in list_research_lenses(data_root=data_root):
        table.add_row(
            lens["id"],
            f"{lens.get('icon', '')} {lens['label']}".strip(),
            ", ".join(lens.get("default_disciplines") or ["all"]),
            lens.get("description", ""),
        )
    console.print(table)


@app.command("playbooks")
def playbooks_cmd(
    data_root: Path = typer.Option(DEFAULT_DATA_DIR, help="Data root (also loads custom `data/playbooks/*.yaml`)"),
) -> None:
    """List available built-in and custom Agentic Researcher Playbooks."""
    from rediscover.core.research_playbooks import list_research_playbooks

    table = Table(title="Agentic Researcher Playbooks")
    table.add_column("ID", style="cyan")
    table.add_column("Label", style="bold")
    table.add_column("Default Lens")
    table.add_column("Skeptic Profiles")
    for pb in list_research_playbooks(data_root=data_root):
        table.add_row(
            pb["id"],
            f"{pb.get('icon', '')} {pb['label']}".strip(),
            pb.get("default_lens", "general_research"),
            ", ".join(pb.get("skeptic_profiles") or []),
        )
    console.print(table)


@app.command("htr-list")
def htr_list_cmd(
    script: Optional[str] = typer.Option(None, help="Filter by script (e.g. latin, arabic, greek, syriac, devanagari)"),
    commercial_safe: bool = typer.Option(False, "--commercial-safe", help="Only show commercial-safe datasets"),
    data_root: Path = typer.Option(DEFAULT_DATA_DIR, help="Data root (merges `data/corpora_htr/registry_local.yaml`)"),
) -> None:
    """List all registered HTR training datasets from the declarative registry."""
    from rediscover.ocr.datasets import filter_datasets

    specs = filter_datasets(script=script, commercial_safe_only=commercial_safe, data_root=data_root)
    table = Table(title=f"Registered HTR Corpora ({len(specs)})")
    table.add_column("ID", style="cyan")
    table.add_column("Script")
    table.add_column("Route")
    table.add_column("Source / Format")
    table.add_column("License")
    table.add_column("Max W")
    for sp in specs:
        lic_style = "green" if sp.commercial_safe else "yellow"
        table.add_row(
            sp.id,
            sp.script,
            sp.route_bucket,
            f"{sp.source_kind} / {sp.format}",
            f"[{lic_style}]{sp.license}[/{lic_style}]",
            str(sp.max_line_width),
        )
    console.print(table)


@app.command("htr-convert")
def htr_convert_cmd(
    fmt: str = typer.Argument(..., help="Source format: alto_xml | cvat_xml | line_pairs | parquet_lines | parquet_nomikos"),
    input_path: Path = typer.Argument(..., help="Input directory (or CVAT XML file for cvat_xml)"),
    output_dir: Path = typer.Argument(..., help="Destination directory for canonical PAGE-XML 2019 + JPEGs"),
    img_dir: Optional[Path] = typer.Option(None, help="Optional separate image directory (for ALTO or CVAT)"),
    unicode_norm: str = typer.Option("NFC", help="Unicode normalization form: NFC | NFD | NONE"),
    max_width: Optional[int] = typer.Option(1600, help="Downscale images wider than this many px (0 to disable)"),
    limit: Optional[int] = typer.Option(None, help="Optional max pages/lines to convert"),
) -> None:
    """Convert ALTO, CVAT, HF Parquet, or line-pair HTR datasets to canonical PAGE-XML 2019 + JPEGs."""
    from rediscover.ocr.datasets import (
        convert_alto_to_page,
        convert_cvat_to_page,
        convert_line_pairs_to_page,
        convert_parquet_lines_to_page,
    )

    mw = max_width if (max_width and max_width > 0) else None
    key = fmt.strip().lower()
    if key == "alto_xml":
        res = convert_alto_to_page(input_path, output_dir, img_dir=img_dir, unicode_norm=unicode_norm, max_width=mw, limit=limit)
    elif key == "cvat_xml":
        res = convert_cvat_to_page(input_path, img_dir or input_path.parent, output_dir, unicode_norm=unicode_norm, max_width=mw, limit=limit)
    elif key == "line_pairs":
        res = convert_line_pairs_to_page(input_path, output_dir, unicode_norm=unicode_norm, max_width=mw, limit=limit)
    elif key in {"parquet_lines", "parquet_nomikos"}:
        res = convert_parquet_lines_to_page(input_path, output_dir, unicode_norm=unicode_norm, max_width=mw, limit=limit)
    else:
        raise typer.BadParameter(f"Unknown format '{fmt}'. Choose: alto_xml, cvat_xml, line_pairs, parquet_lines, parquet_nomikos")
    console.print(f"[bold green]Conversion complete:[/bold green] {json.dumps(res, ensure_ascii=False)}")


@app.command("htr-preflight")
def htr_preflight_cmd(
    dataset_dir: Path = typer.Argument(..., help="Directory containing PAGE-XML, ALTO-XML, or line-pair GT"),
    script: Optional[str] = typer.Option(None, help="Expected script for purity check (e.g. latin, arabic, greek, armenian, devanagari)"),
    eval_root: Path = typer.Option(DEFAULT_DATA_DIR / "eval", help="Held-out eval root for zero-leakage check"),
    max_width: int = typer.Option(1600, help="Recommended max line width (px) before warning"),
    out_json: Optional[Path] = typer.Option(None, help="Optional JSON report output path"),
    out_md: Optional[Path] = typer.Option(None, help="Optional Markdown report output path"),
) -> None:
    """Run pre-flight sanity, width/epoch-time, Unicode/script-purity, and zero-leakage audit before training."""
    from rediscover.ocr.datasets import render_preflight_markdown, run_preflight_audit

    rep = run_preflight_audit(
        dataset_dir,
        expected_script=script,
        eval_root=eval_root,
        max_recommended_line_width=max_width,
    )
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_preflight_markdown(rep)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    console.print(md)
    if rep["verdict"] == "FAIL":
        raise typer.Exit(code=2)


@app.command("htr-ingest")
def htr_ingest_cmd(
    dataset_id: str = typer.Argument(..., help="Registered dataset ID (run `rediscover htr-list` to see options)"),
    data_root: Path = typer.Option(DEFAULT_DATA_DIR, help="Data root directory"),
    skip_fetch: bool = typer.Option(False, help="Skip network download (reuse already-extracted files)"),
    skip_convert: bool = typer.Option(False, help="Skip canonical PAGE-XML conversion"),
    max_width: Optional[int] = typer.Option(None, help="Optional max line width override (px)"),
    limit: Optional[int] = typer.Option(None, help="Optional max pages/lines to convert"),
) -> None:
    """Run resumable HTR dataset Fetch -> Scrub -> Canonical PAGE-XML Convert -> Pre-Flight Audit."""
    from rediscover.ocr.datasets import ingest_dataset

    manifest = ingest_dataset(
        dataset_id,
        data_root=data_root,
        skip_fetch=skip_fetch,
        skip_convert=skip_convert,
        max_width=max_width,
        limit=limit,
    )
    pf = manifest.get("preflight") or {}
    console.print(
        f"[bold green]Ingest complete for {dataset_id}[/bold green] | "
        f"converted={manifest['convert_summary']} | preflight={pf.get('verdict', 'skipped')}"
    )


@app.command("import-collection")
def import_collection_cmd(
    source_path: Path = typer.Argument(..., help="Folder or file (.txt, .md, .csv, .tsv, .json, .jsonl, .xml/TEI, .ocr.json)"),
    domain: Optional[str] = typer.Option(None, help="Target domain slug (auto-prefixed with `custom_` if needed)"),
    title: Optional[str] = typer.Option(None, help="Human-readable collection title"),
    language: str = typer.Option(
        "multilingual_unicode",
        help="Language/script profile: multilingual_unicode | english_historical | latin | greek | arabic | sanskrit",
    ),
    lens: str = typer.Option("general_research", help="Default Research Lens ID (run `rediscover lenses` to list)"),
    discipline: str = typer.Option("", help="Optional default discipline (e.g. ritual_magic_liturgy, civic_festival_admin, alchemy_chemistry)"),
    min_docs: int = typer.Option(2, help="Min independent docs for a rare cluster (auto-set to 1 for single-file imports)"),
    append: bool = typer.Option(False, "--append", help="Keep existing docs in this custom domain instead of resetting"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Import any folder or file of user-supplied source material into a custom Rediscover domain."""
    from rediscover.domains.custom_collection import ingest_custom_collection

    store = RediscoverStore(db_path)
    try:
        res = ingest_custom_collection(
            source_path=source_path,
            store=store,
            domain=domain,
            title=title,
            language_profile=language,
            default_lens=lens,
            default_discipline=discipline,
            min_docs=min_docs,
            reset_domain=not append,
            build_networks=True,
            data_root=db_path.parent,
        )
        pipe = res["pipeline"]
        n_cl = pipe.get("clusters_clean", pipe.get("clusters_total", 0))
        console.print(
            f"[bold green]Imported '{res['title']}' into domain `{res['domain']}`[/bold green]\n"
            f"  Files: {res['files_ingested']} | Docs: {pipe.get('documents', 0)} | "
            f"Clusters: {n_cl} | Language: {res['language_profile']} | Lens: {res['default_lens']}\n"
            f"  Config saved -> {res['config_path']}"
        )
    finally:
        store.close()


@app.command("import-starter-packs")
def import_starter_packs_cmd(
    pack: Optional[list[str]] = typer.Option(
        None,
        "--pack",
        "-p",
        help="Starter pack ID(s) to import (default: all). Options: custom_assyrian_rituals, custom_civic_festivals, custom_alchemy_crafts",
    ),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, help="SQLite database path"),
) -> None:
    """Import curated open-license non-medical starter packs (Assyrian rituals, civic festivals, alchemy/crafts)."""
    from rediscover.domains.custom_collection import STARTER_PACK_CATALOG, import_starter_packs

    store = RediscoverStore(db_path)
    try:
        results = import_starter_packs(
            store=store,
            pack_ids=pack or None,
            data_root=db_path.parent,
        )
        for res in results:
            pipe = res["pipeline"]
            n_cl = pipe.get("clusters_clean", pipe.get("clusters_total", 0))
            console.print(
                f"[bold green]✓ {res['domain']}[/bold green] ({res['era']} · lens={res['default_lens']})\n"
                f"  Docs: {pipe.get('documents', 0)} | Passages: {pipe.get('passages', 0)} | "
                f"Clusters: {n_cl} | License: {res['license']}"
            )
        console.print(
            f"[dim]Available starter packs: {', '.join(sorted(STARTER_PACK_CATALOG))}[/dim]"
        )
    finally:
        store.close()


@app.command("custom-collections")
def custom_collections_cmd(
    data_root: Path = typer.Option(DEFAULT_DATA_DIR, help="Data root directory"),
) -> None:
    """List all imported Bring-Your-Own-Source-Material custom collections."""
    from rediscover.domains.custom_collection import list_custom_collections

    cols = list_custom_collections(data_root=data_root)
    if not cols:
        console.print("[yellow]No custom collections imported yet.[/yellow] Run `rediscover import-collection <folder>` to create one.")
        return
    table = Table(title=f"Custom Source Collections ({len(cols)})")
    table.add_column("Domain", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Language Profile")
    table.add_column("Default Lens")
    table.add_column("Discipline")
    for c in cols:
        table.add_row(
            c["domain"],
            c["title"],
            c["language_profile"],
            c["default_lens"],
            c.get("default_discipline") or "(auto)",
        )
    console.print(table)


@app.command("synth-calibrate")
def synth_calibrate_cmd(
    real_dir: Path = typer.Argument(..., help="Directory of real historical manuscript scans (e.g. data/eval/packs/.../imgs)"),
    synth_dir: Path = typer.Argument(..., help="Directory of generated synthetic images to evaluate"),
    max_samples: int = typer.Option(60, help="Max images sampled per side"),
    out_json: Optional[Path] = typer.Option(None, help="Optional JSON report path"),
    out_md: Optional[Path] = typer.Option(None, help="Optional Markdown report path"),
) -> None:
    """Compare real archival scans vs synthetic images across luminance, contrast, Lab tint, sharpness & stroke width."""
    from rediscover.ocr.synth_lab import calibrate_real_vs_synthetic, render_calibration_markdown

    rep = calibrate_real_vs_synthetic(real_dir, synth_dir, max_samples=max_samples)
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_calibration_markdown(rep)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    console.print(md)


@app.command("synth-weights")
def synth_weights_cmd(
    base_preset: str = typer.Option("genizah_fragment", help="Baseline DomainPreset name in ocr/synthetic/presets.py"),
    investigation_jsonl: Path = typer.Option(DEFAULT_DATA_DIR / "eval" / "ocr_needs_investigation.jsonl", help="OCR investigation log JSONL"),
    chaos_audit_json: Path = typer.Option(DEFAULT_DATA_DIR / "eval" / "chaos_and_missed_ink_audit.json", help="Layout chaos & missed-ink audit JSON"),
    script: Optional[str] = typer.Option(None, help="Optional script filter for investigation logs (e.g. hebrew, arabic, latin)"),
    preset_filter: Optional[str] = typer.Option(None, help="Optional OCR preset filter"),
    out_json: Optional[Path] = typer.Option(None, help="Optional JSON preset-override output path"),
    out_md: Optional[Path] = typer.Option(None, help="Optional Markdown report output path"),
) -> None:
    """Compute bounded Wave 4 synthetic preset & layout-mix weights directly from real OCR failure logs."""
    from rediscover.ocr.synth_lab import optimize_preset_weights, render_optimizer_markdown

    plan = optimize_preset_weights(
        base_preset_name=base_preset,
        investigation_jsonl=investigation_jsonl,
        chaos_audit_json=chaos_audit_json,
        script_filter=script,
        preset_filter=preset_filter,
    )
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_optimizer_markdown(plan)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    console.print(md)


@app.command("synth-layout")
def synth_layout_cmd(
    source_dir: Path = typer.Argument(..., help="Directory of clean line crops (img + .gt.txt) or PAGE-XML pages"),
    output_dir: Path = typer.Argument(..., help="Output directory for multi-zone PAGE-XML 2019 + JPEGs + QC sheet"),
    count: int = typer.Option(12, help="Number of synthetic multi-zone pages to generate"),
    templates: str = typer.Option(
        "all",
        help="Comma-separated templates or 'all' (marginal_glosses,bilingual_two_column,interlinear_gloss,ledger_table,cudl_blue_mat_scrap,jts_graph_grid_card)",
    ),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
) -> None:
    """Generate ground-truthed multi-zone layout PAGE-XML pages (marginalia, 2-col, interlinear, tables, CUDL/JTS mats)."""
    from rediscover.ocr.synth_lab import LAYOUT_TEMPLATES, generate_layout_synthetic_set

    chosen = list(LAYOUT_TEMPLATES) if templates.strip().lower() == "all" else [t.strip() for t in templates.split(",") if t.strip()]
    summary = generate_layout_synthetic_set(
        source_dir=source_dir,
        output_dir=output_dir,
        count=count,
        templates=chosen,
        seed=seed,
        qc_sheet=True,
    )
    console.print(f"[bold green]Multi-zone layout synthesis complete:[/bold green] {json.dumps(summary, ensure_ascii=False)}")


@app.command("synth-compose")
def synth_compose_cmd(
    source_dirs: list[Path] = typer.Argument(..., help="One or more directories of human-GT PAGE-XML, ALTO-XML, or line-pair crops"),
    output_dir: Path = typer.Option(Path("data/eval/synth_multi_orient"), "--output-dir", "-o", help="Output directory for composed pages, PAGE-XML 2019, .meta.json & QC overlays"),
    count: int = typer.Option(10, help="Number of multi-orientation synthetic pages to compose"),
    recipes: str = typer.Option(
        "all",
        help="Comma-separated recipes or 'all' (straight_perp_margins,diag_postscript,genizah_reuse_180,wrapping_arc_margins,wavy_multi_origin)",
    ),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
    width: int = typer.Option(1200, help="Output page width in pixels"),
    height: int = typer.Option(1600, help="Output page height in pixels"),
    framing: str = typer.Option("auto", help="Archival framing mode: auto, dark_cradle, full_parchment, cudl_blue_mat, jts_grid"),
    substrate_library: Optional[Path] = typer.Option(
        DEFAULT_DATA_DIR / "synth_substrate_library",
        help="Zero-leakage real blank substrate swatch & edge contour library (falls back to procedural if absent)",
    ),
    survey_json: Optional[Path] = typer.Option(
        DEFAULT_DATA_DIR / "eval" / "substrate_survey" / "substrate_survey.json",
        help="Empirical Script -> Substrate survey JSON for realistic script-matched material & defect weights",
    ),
    use_real_swatches: bool = typer.Option(
        True,
        "--use-real-swatches/--procedural-only",
        help="Quilt real zero-leakage archival paper swatches & torn leaf contours when available",
    ),
    archival_defects: str = typer.Option(
        "auto",
        help="Wave 7+ archival defects profile: none, light, auto, heavy (quill feathering, palimpsest, iron-gall pinholes, diagrams/tables, conservation tape/glare/straps, 3D normal lighting/curl, microfilm)",
    ),
    enable_3d_curl: bool = typer.Option(
        True,
        "--3d-curl/--no-3d-curl",
        help="Apply exact analytic 3D perspective/gutter curl warp with pixel-accurate PAGE-XML baseline propagation",
    ),
    eval_root: Optional[Path] = typer.Option(DEFAULT_DATA_DIR / "eval", help="Eval root for strict zero-leakage stem quarantine (set empty to skip)"),
    qc_overlays: bool = typer.Option(True, "--qc-overlays/--no-qc-overlays", help="Write per-page *_qc.jpg visual overlays"),
    max_lines: int = typer.Option(500, help="Max total isolated lines loaded into the line bank"),
    max_lines_per_origin: int = typer.Option(100, help="Max lines sampled per source origin"),
) -> None:
    """Compose Wave 7 multi-orientation, multi-origin & curved-line synthetic archival pages (Kraken BLLA-compatible PAGE-XML + .meta.json)."""
    from rediscover.ocr.synth_lab import (
        MULTI_ORIENT_RECIPES,
        generate_multi_orient_dataset,
        load_eval_exclude_stems,
    )

    chosen = (
        list(MULTI_ORIENT_RECIPES)
        if recipes.strip().lower() == "all"
        else [r.strip() for r in recipes.split(",") if r.strip()]
    )
    exclude_stems = load_eval_exclude_stems(eval_root) if (eval_root is not None and eval_root.exists()) else set()
    summary = generate_multi_orient_dataset(
        sources=source_dirs,
        output_dir=output_dir,
        count=count,
        recipes=chosen,
        seed=seed,
        width=width,
        height=height,
        exclude_stems=exclude_stems,
        write_qc_overlays=qc_overlays,
        qc_sheet=True,
        framing_mode=framing,
        archival_defects=archival_defects,
        enable_3d_curl=enable_3d_curl,
        substrate_library_dir=substrate_library,
        survey_json=survey_json,
        use_real_swatches=use_real_swatches,
        max_lines=max_lines,
        max_lines_per_origin=max_lines_per_origin,
    )
    console.print(
        f"[bold green]Wave 7 multi-orientation synthesis complete:[/bold green] "
        f"{summary['pages_generated']} pages, {summary['lines_placed']} lines across "
        f"{len(summary['available_origins'])} origin(s) -> {output_dir}"
    )


@app.command("synth-survey")
def synth_survey_cmd(
    corpora_root: Path = typer.Option(DEFAULT_DATA_DIR / "corpora_htr", help="Root directory of HTR manuscript corpora"),
    scans_root: Path = typer.Option(DEFAULT_DATA_DIR / "scans", help="Root directory of downloaded archival scans"),
    eval_packs_root: Path = typer.Option(DEFAULT_DATA_DIR / "eval" / "packs", help="Root directory of held-out eval packs (measured only, never harvested)"),
    eval_root: Optional[Path] = typer.Option(DEFAULT_DATA_DIR / "eval", help="Eval root for strict zero-leakage quarantine when harvesting swatches"),
    output_dir: Path = typer.Option(DEFAULT_DATA_DIR / "eval" / "substrate_survey", "--output-dir", "-o", help="Output directory for substrate_survey.json, substrate_survey.md & substrate_atlas_qc.jpg"),
    library_dir: Path = typer.Option(DEFAULT_DATA_DIR / "synth_substrate_library", help="Output directory for zero-leakage harvested real blank substrate swatches & edge contours"),
    max_per_corpus: int = typer.Option(28, help="Max pages sampled deterministically per corpus/collection"),
    max_side: int = typer.Option(1024, help="Max image dimension for fast CPU feature analysis"),
    workers: int = typer.Option(4, help="Worker threads (capped at 4 to keep Chrome Remote Desktop responsive)"),
    harvest_library: bool = typer.Option(True, "--harvest-library/--no-harvest-library", help="Harvest zero-leakage real blank substrate swatches & edge contours from train_pool images"),
    commercial_safe_only: bool = typer.Option(False, "--commercial-safe-only", help="Only harvest swatches/contours from verified commercial-safe corpora (skips NC/institutional/unverified scans)"),
    swatch_size: int = typer.Option(256, help="Harvested square swatch size in pixels"),
    max_swatches_per_bucket: int = typer.Option(18, help="Max swatches harvested per (material, script) bucket"),
) -> None:
    """Survey ink-masked paper/parchment/papyrus substrates across all scripts and build a zero-leakage material library."""
    from rediscover.ocr.synth_lab import run_substrate_survey

    rep = run_substrate_survey(
        corpora_root=corpora_root,
        scans_root=scans_root,
        eval_packs_root=eval_packs_root,
        eval_root=eval_root,
        output_dir=output_dir,
        library_dir=library_dir if harvest_library else None,
        max_per_corpus=max_per_corpus,
        max_side=max_side,
        workers=workers,
        harvest_library=harvest_library,
        commercial_safe_only=commercial_safe_only,
        swatch_size=swatch_size,
        max_swatches_per_bucket=max_swatches_per_bucket,
    )
    s = rep["summary"]
    lib = rep["material_library"]
    console.print(
        f"[bold green]Archival Substrate Survey complete:[/bold green] "
        f"{s['total_images_surveyed']} pages across {s['scripts_covered']} scripts / {s['corpora_covered']} corpora "
        f"(train_pool={s['train_pool_images']}, eval_pack={s['eval_pack_images']})"
    )
    console.print(
        f"[bold cyan]Zero-Leakage Material Library:[/bold cyan] "
        f"{lib['swatch_count']} swatches + {lib['contour_count']} edge contours "
        f"(eval_overlap_count={lib['eval_overlap_count']}) -> {library_dir}"
    )
    console.print(f"Reports: {rep['md_path']} | {rep['json_path']} | Atlas QC: {s.get('atlas_qc_path')}")


@app.command("synth-font-harvest")
def synth_font_harvest_cmd(
    source_dirs: list[Path] = typer.Argument(..., help="One or more human-GT PAGE-XML, ALTO-XML, or line-pair corpus directories"),
    output_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "eval" / "synth_living_font_preview" / "bank",
        "--output-dir",
        "-o",
        help="Output directory for bank_index.json, glyphs.npz, and alphabet_qc.jpg",
    ),
    bank_id: Optional[str] = typer.Option(None, help="Identifier for this scribal allograph bank (defaults to first source dir name)"),
    script: Optional[str] = typer.Option(None, help="Override script name (e.g. hebrew, latin, greek, coptic)"),
    max_lines: int = typer.Option(320, help="Max total isolated lines loaded for harvesting"),
    max_lines_per_origin: int = typer.Option(240, help="Max lines sampled per manuscript origin"),
    max_variants: int = typer.Option(32, help="Max diverse allograph variants retained per character"),
    outlier_prune_frac: float = typer.Option(0.18, help="Fraction of furthest medoid outliers pruned per character (when >= 5 candidates)"),
    eval_root: Optional[Path] = typer.Option(DEFAULT_DATA_DIR / "eval", help="Eval root for strict zero-leakage stem quarantine"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
) -> None:
    """Harvest a zero-leakage Per-Scribe Allograph 'Living Font' bank on pure CPU (0% GPU / 0% WSL2)."""
    from rediscover.ocr.synth_lab import (
        harvest_allograph_bank,
        render_allograph_contact_sheet,
    )

    bank = harvest_allograph_bank(
        sources=source_dirs,
        bank_id=bank_id,
        script=script,
        eval_root=eval_root,
        max_lines=max_lines,
        max_lines_per_origin=max_lines_per_origin,
        max_variants_per_char=max_variants,
        outlier_prune_frac=outlier_prune_frac,
        seed=seed,
    )
    bank.save(output_dir)
    qc_path = output_dir / "alphabet_qc.jpg"
    render_allograph_contact_sheet(bank, out_path=qc_path)
    s = bank.summary()
    console.print(
        f"[bold green]Allograph Living Font harvested:[/bold green] {s['bank_id']} "
        f"({s['script']}, {'RTL' if s['is_rtl'] else 'LTR'}) — "
        f"{s['char_count']} chars, {s['total_glyphs']} variants "
        f"(zero_leakage={s['zero_leakage_verified']}, eval_overlap={s['eval_overlap_count']})"
    )
    console.print(f"Saved: {output_dir / 'bank_index.json'} | {output_dir / 'glyphs.npz'} | QC: {qc_path}")


@app.command("synth-font-render")
def synth_font_render_cmd(
    bank_dir: Path = typer.Argument(..., help="Directory containing a saved AllographBank (bank_index.json + glyphs.npz)"),
    texts: list[str] = typer.Option([], "--text", "-t", help="Text line(s) to synthesize (repeatable)"),
    text_file: Optional[Path] = typer.Option(None, "--text-file", "-f", help="UTF-8 file with one line of text per row to synthesize"),
    output_dir: Path = typer.Option(
        DEFAULT_DATA_DIR / "eval" / "synth_living_font_preview" / "rendered",
        "--output-dir",
        "-o",
        help="Output directory for rendered line crops (or composed multi-orientation manuscript page)",
    ),
    compose_page: bool = typer.Option(
        False,
        "--compose-page/--lines-only",
        help="Also compose rendered Living Font lines into a full Wave 7+ multi-orientation manuscript page + QC overlay",
    ),
    secondary_bank_dir: Optional[Path] = typer.Option(
        None,
        help="Optional second AllographBank for multi-origin / multi-script margins when --compose-page is enabled",
    ),
    recipe: str = typer.Option("wrapping_arc_margins", help="Wave 7+ page recipe when --compose-page is enabled"),
    archival_defects: str = typer.Option("auto", help="Archival defects profile for --compose-page (none|light|auto|heavy)"),
    vertical_jitter: Optional[float] = typer.Option(None, "--vertical-jitter", help="Per-letter vertical bounce jitter in px (auto-derived from scribe's measured dy_step_std_px if omitted)"),
    horizontal_jitter: Optional[float] = typer.Option(None, "--horizontal-jitter", help="Per-letter horizontal spacing jitter in px (auto-derived from scribe's measured dx_gap_std_px if omitted)"),
    use_measured_spacing: bool = typer.Option(True, "--measured-spacing/--uniform-spacing", help="Drive inter-letter gaps, bigram kerning & vertical bounce from the scribe's real measured spacing_stats"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
) -> None:
    """Render arbitrary novel text on-the-fly using a harvested Per-Scribe Allograph 'Living Font' bank."""
    import cv2
    from PIL import Image
    from rediscover.ocr.synth_lab import (
        AllographBank,
        compose_multi_orient_page,
        draw_multi_orient_qc_overlay,
        render_living_font_lines,
        write_kraken_blla_pagexml,
    )

    bank = AllographBank.load(bank_dir)
    all_texts: list[str] = [t.strip() for t in texts if t and t.strip()]
    if text_file is not None and text_file.exists():
        all_texts.extend(
            ln.strip() for ln in text_file.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    if not all_texts:
        raise typer.BadParameter("Provide at least one --text or --text-file line to render")

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered_lines, boxes_list = render_living_font_lines(
        all_texts,
        bank,
        seed=seed,
        vertical_jitter_px=vertical_jitter,
        horizontal_jitter_px=horizontal_jitter,
        use_measured_spacing=use_measured_spacing,
        return_char_boxes=True,
    )
    meta_records: list[dict[str, object]] = []
    for idx, (iso, cboxes) in enumerate(zip(rendered_lines, boxes_list)):
        stem = f"lf_{idx:04d}"
        img_p = output_dir / f"{stem}.png"
        Image.fromarray(cv2.cvtColor(iso.image_bgr, cv2.COLOR_BGR2RGB)).save(img_p, format="PNG")
        (output_dir / f"{stem}.gt.txt").write_text(iso.text, encoding="utf-8")
        meta_records.append(
            {
                "line_id": iso.line_id,
                "image_path": str(img_p),
                "text": iso.text,
                "script": iso.script,
                "origin_id": iso.origin_id,
                "baseline": [[round(x, 2), round(y, 2)] for x, y in iso.baseline],
                "polygon": [[round(x, 2), round(y, 2)] for x, y in iso.polygon],
                "char_boxes": cboxes,
            }
        )
    (output_dir / "living_font_lines.json").write_text(
        json.dumps({"bank_id": bank.bank_id, "script": bank.script, "lines": meta_records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if compose_page:
        pool = list(rendered_lines)
        if secondary_bank_dir is not None and secondary_bank_dir.exists():
            bank2 = AllographBank.load(secondary_bank_dir)
            # Reuse texts if same script, otherwise synthesize short glyph samples from bank2
            chars2 = bank2.sorted_chars()
            sec_texts = [
                " ".join("".join(chars2[(k + j) % len(chars2)] for j in range(5)) for k in range(i * 3, i * 3 + 3))
                for i in range(6)
            ] if chars2 else []
            if sec_texts:
                pool.extend(render_living_font_lines(sec_texts, bank2, seed=seed + 101))
        canvas, placed, pmeta = compose_multi_orient_page(
            pool,
            recipe=recipe,
            seed=seed,
            archival_defects=archival_defects,
        )
        page_p = output_dir / "living_font_composed_page.jpg"
        qc_p = output_dir / "living_font_composed_page_qc.jpg"
        xml_p = output_dir / "living_font_composed_page.xml"
        Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(page_p, format="JPEG", quality=92)
        qc_img = draw_multi_orient_qc_overlay(canvas, placed, recipe=recipe, origins_info=pmeta["origins"])
        Image.fromarray(cv2.cvtColor(qc_img, cv2.COLOR_BGR2RGB)).save(qc_p, format="JPEG", quality=90)
        write_kraken_blla_pagexml(xml_p, page_p.name, canvas.shape[1], canvas.shape[0], placed)
        console.print(f"[bold cyan]Composed Living Font page:[/bold cyan] {page_p} ({len(placed)} lines) | QC: {qc_p}")

    console.print(
        f"[bold green]Living Font rendered {len(rendered_lines)} line(s)[/bold green] "
        f"from '{bank.bank_id}' -> {output_dir}"
    )


@app.command("synth-font-prior")
def synth_font_prior_cmd(
    source_dirs: list[Path] = typer.Argument(..., help="One or more human-GT manuscript directories for the target script"),
    output_dir: Path = typer.Option(Path("data/synth_living_font_priors/prior"), "--output-dir", "-o", help="Output directory for generalized ScriptConsensusPrior (prior_index.json + prior_masks.npz)"),
    script: str = typer.Option("auto", help="Script label (hebrew, latin, greek, coptic, auto)"),
    max_lines_per_source: int = typer.Option(350, help="Max isolated lines harvested per source corpus"),
    eval_root: Optional[Path] = typer.Option(DEFAULT_DATA_DIR / "eval", help="Eval root for strict zero-leakage quarantine"),
    commercial_safe_only: bool = typer.Option(False, "--commercial-safe-only", help="Strictly refuse non-commercial / unverified source corpora"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
) -> None:
    """Build a generalized cross-corpus zero-leakage ScriptConsensusPrior for rare-letter Living Font fallback."""
    from rediscover.ocr.synth_lab import (
        build_script_consensus_prior,
        harvest_allograph_bank,
        load_eval_exclude_stems,
    )

    excl = load_eval_exclude_stems(eval_root) if (eval_root is not None and eval_root.exists()) else set()
    banks = []
    for idx, sdir in enumerate(source_dirs):
        if not sdir.exists():
            continue
        b = harvest_allograph_bank(
            sdir,
            script=script,
            max_lines=max_lines_per_source,
            max_variants_per_char=32,
            min_variants_per_char=1,
            exclude_stems=excl,
            seed=seed + idx * 17,
        )
        if b.glyphs_by_char:
            banks.append(b)
    if not banks:
        raise typer.BadParameter("No usable glyphs could be harvested from the supplied source directories")
    eff_script = banks[0].script if script == "auto" else script
    prior = build_script_consensus_prior(banks, script=eff_script, commercial_safe_only=commercial_safe_only)
    prior.save(output_dir)
    console.print(
        f"[bold green]ScriptConsensusPrior saved:[/bold green] script={prior.script}, "
        f"license={prior.license} (commercial_safe={prior.commercial_safe}), "
        f"{len(prior.masks_by_char)} chars from {len(prior.source_bank_ids)} corpus bank(s) -> {output_dir}"
    )


@app.command("synth-font-blend")
def synth_font_blend_cmd(
    bank_dirs: list[Path] = typer.Argument(..., help="Two or more harvested AllographBank directories to compare and blend"),
    output_dir: Path = typer.Option(Path("data/eval/synth_living_font_preview/blended_bank"), "--output-dir", "-o", help="Output directory for blended bank, similarity JSON & visual comparison sheet"),
    mode: str = typer.Option("similar", help="Blending mode: similar (plausible school hybrid), diverse (heterogeneous eclectic hand), chimera_per_char (fictional coherent scribe)"),
    bank_id: str = typer.Option("blended_scribe", help="Identifier for the synthesized blended hand"),
    min_similarity: float = typer.Option(0.55, help="Minimum anchor similarity for 'similar' blending mode"),
    commercial_safe_only: bool = typer.Option(False, "--commercial-safe-only", help="Strictly refuse non-commercial / unverified donor banks"),
    sample_text: str = typer.Option("", help="Optional sample phrase to render across original & blended hands in the QC sheet"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
) -> None:
    """Compare paleographic letterform similarity across multiple scribes and blend them into a novel Living Font bank."""
    import cv2
    from PIL import Image
    from rediscover.ocr.synth_lab import (
        AllographBank,
        blend_allograph_banks,
        build_bank_similarity_matrix,
        render_allograph_contact_sheet,
        render_living_font_line,
        render_similarity_and_blend_sheet,
    )

    banks = [AllographBank.load(p) for p in bank_dirs if p.exists()]
    if len(banks) < 2:
        raise typer.BadParameter("Provide at least two existing AllographBank directories to compare and blend")

    sim_mat = build_bank_similarity_matrix(banks)
    blended = blend_allograph_banks(
        banks,
        bank_id=bank_id,
        mode=mode,
        min_similarity=min_similarity,
        commercial_safe_only=commercial_safe_only,
        seed=seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    blended.save(output_dir)
    (output_dir / "similarity_matrix.json").write_text(
        json.dumps(sim_mat, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    sheet = render_allograph_contact_sheet(blended)
    Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(
        output_dir / "alphabet_qc.jpg", format="JPEG", quality=92
    )

    txt = sample_text.strip()
    if not txt:
        chars = blended.sorted_chars()
        txt = " ".join("".join(chars[(i + j) % len(chars)] for j in range(5)) for i in range(0, min(15, len(chars)), 3))
    if txt:
        samples = []
        for b in banks[:4]:
            try:
                samples.append((f"Original: {b.bank_id}", render_living_font_line(txt, b, seed=seed)))
            except Exception:
                continue
        samples.append((f"Blend ({mode}): {blended.bank_id}", render_living_font_line(txt, blended, seed=seed)))
        cmp_sheet = render_similarity_and_blend_sheet(banks, sim_mat, samples)
        Image.fromarray(cv2.cvtColor(cmp_sheet, cv2.COLOR_BGR2RGB)).save(
            output_dir / "similarity_and_blend_qc.jpg", format="JPEG", quality=92
        )

    console.print(
        f"[bold green]Cross-author Living Font blend complete:[/bold green] mode={mode}, "
        f"license={blended.license} (commercial_safe={blended.commercial_safe}), "
        f"{len(blended.glyphs_by_char)} chars, {sum(len(v) for v in blended.glyphs_by_char.values())} variants "
        f"from {len(banks)} scribes -> {output_dir}"
    )


@app.command("synth-font-scout")
def synth_font_scout_cmd(
    bank_dirs: list[Path] = typer.Argument(..., help="Two or more harvested AllographBank directories to scout and cluster into hybrid fonts"),
    output_dir: Path = typer.Option(Path("data/eval/synth_living_font_preview/scouted_hybrids"), "--output-dir", "-o", help="Output directory for scout report & quality-ranked hybrid banks"),
    min_similarity: float = typer.Option(0.74, help="Complete-linkage minimum paleographic similarity threshold across every pair in a cluster"),
    min_style_similarity: float = typer.Option(0.72, help="Minimum hand-style compatibility (slant, stroke weight, ascender ratio, angularity)"),
    allow_mixed_styles: bool = typer.Option(False, "--allow-mixed-styles", help="Explicit escape hatch: allow mixing divergent hand styles (e.g., Gothic bookhand + cursive)"),
    max_donors: int = typer.Option(4, help="Maximum donor manuscripts merged into a single hybrid font"),
    blend_mode: str = typer.Option("similar", help="Blend mode for each scouted cluster: similar, diverse, chimera_per_char"),
    max_variants: int = typer.Option(28, help="Top-K highest-ranking variants retained per character"),
    license_policy: str = typer.Option("same_license", help="License grouping policy: same_license (default, clean inheritance), commercial_safe, or any"),
    ignore_license: bool = typer.Option(False, "--ignore-license", help="Explicit escape hatch: ignore license boundaries when clustering (still records combined license & attributions)"),
    seed: int = typer.Option(42, help="Deterministic RNG seed"),
) -> None:
    """Scout paleographically similar manuscripts (prioritizing identical hand style & parent license) and build quality-ranked hybrid Living Fonts."""
    import cv2
    from PIL import Image
    from rediscover.ocr.synth_lab import (
        AllographBank,
        render_allograph_contact_sheet,
        scout_and_build_hybrid_fonts,
    )

    banks = [AllographBank.load(p) for p in bank_dirs if p.exists()]
    if len(banks) < 2:
        raise typer.BadParameter("Provide at least two existing AllographBank directories to scout")

    res = scout_and_build_hybrid_fonts(
        banks,
        min_similarity=min_similarity,
        min_style_similarity=min_style_similarity,
        allow_mixed_styles=allow_mixed_styles,
        max_donors_per_hybrid=max_donors,
        blend_mode=blend_mode,
        max_variants_per_char=max_variants,
        license_policy=license_policy,
        ignore_licenses=ignore_license,
        seed=seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for hyb in res["hybrids"]:
        h_dir = output_dir / hyb.bank_id
        hyb.save(h_dir)
        sheet = render_allograph_contact_sheet(hyb)
        Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(
            h_dir / "alphabet_qc.jpg", format="JPEG", quality=92
        )

    report_payload = {k: v for k, v in res.items() if k != "hybrids"}
    (output_dir / "scout_report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(
        f"[bold green]Living Font scout complete:[/bold green] policy={res['license_policy']} "
        f"(ignore_licenses={res['ignore_licenses']}), {res['hybrid_count']} hybrid font(s) built "
        f"from {res['input_bank_count']} banks -> {output_dir}"
    )


@app.command("synth-font-backfill")
def synth_font_backfill_cmd(
    target_bank_dir: Path = typer.Argument(..., help="Target AllographBank directory with missing/rare letters to fill"),
    donor_bank_dirs: Optional[list[Path]] = typer.Argument(None, help="Optional donor AllographBank directories (omit for pure Tier-2 zero-donor component synthesis)"),
    output_dir: Path = typer.Option(Path("data/eval/synth_living_font_preview/backfilled_bank"), "--output-dir", "-o", help="Output directory for gap-filled bank, backfill report & alphabet QC sheet"),
    min_variants: int = typer.Option(2, help="Backfill any character with fewer than this many native variants"),
    max_backfill: int = typer.Option(6, help="Maximum adapted variants added per backfilled character"),
    chars: str = typer.Option("", help="Optional explicit characters to ensure (default: full canonical script alphabet)"),
    license_policy: str = typer.Option("same_license", help="License grouping policy: same_license (default), commercial_safe, or any"),
    ignore_license: bool = typer.Option(False, "--ignore-license", help="Explicit escape hatch: ignore license boundaries when borrowing missing letters"),
    diacritics: bool = typer.Option(True, "--diacritics/--no-diacritics", help="Tier-2a: synthesize accented/polytonic letters from base + harvested/nib-matched marks"),
    compounds: bool = typer.Option(True, "--compounds/--no-compounds", help="Tier-2b: synthesize medieval compounds & ligatures (w/W, æ/Æ, œ/Œ, ĳ/Ĳ)"),
    smallcaps: bool = typer.Option(True, "--smallcaps/--no-smallcaps", help="Tier-2c: synthesize homomorphic missing capitals (C,K,O,P,S,U,V,W,X,Y,Z; Greek Κ,Ο,Τ,Χ)"),
    medieval_equivs: bool = typer.Option(True, "--medieval-equivs/--no-medieval-equivs", help="Tier-2d: allow historically exact medieval fallbacks (Latin U<->V, I<->J)"),
) -> None:
    """Fill missing letters in a Living Font bank via Tier-1 style-adapted donor borrowing + Tier-2 paleographic component synthesis (0% GPU)."""
    import cv2
    from PIL import Image
    from rediscover.ocr.synth_lab import (
        AllographBank,
        backfill_missing_glyphs,
        render_allograph_contact_sheet,
    )

    tgt = AllographBank.load(target_bank_dir)
    donors = [AllographBank.load(p) for p in (donor_bank_dirs or []) if p.exists()]
    filled, rep = backfill_missing_glyphs(
        tgt,
        donors,
        target_chars=(chars if chars.strip() else None),
        min_variants=min_variants,
        max_backfill_per_char=max_backfill,
        license_policy=license_policy,
        ignore_licenses=ignore_license,
        allow_compound_synthesis=compounds,
        allow_diacritic_synthesis=diacritics,
        allow_smallcaps_synthesis=smallcaps,
        allow_medieval_equivalents=medieval_equivs,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    filled.save(output_dir)
    (output_dir / "backfill_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    qc = render_allograph_contact_sheet(filled)
    Image.fromarray(cv2.cvtColor(qc, cv2.COLOR_BGR2RGB)).save(output_dir / "alphabet_qc.jpg", format="JPEG", quality=92)
    console.print(
        f"[bold green]Living Font gap backfill complete:[/bold green] "
        f"{rep['chars_before']} -> {rep['chars_after']} chars (+{rep['glyphs_added']} glyphs, "
        f"methods={rep['method_counts']}, license={rep['inherited_license']}, "
        f"still_missing={len(rep['still_missing'])}) -> {output_dir}"
    )
