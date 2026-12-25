"""Thread-safe Windows client for the Persistent Warm WSL2 Kraken + CTC Beam Daemon.

Eliminates the ~12-15s cold PyTorch/Kraken startup overhead on every WSL2 call by maintaining a
single warm `kraken_daemon_worker.py` subprocess per Python process, keeping `blla.mlmodel`,
active `.mlmodel` weights, and Historical LM (unigrams + bigrams) cached in RAM.
"""

from __future__ import annotations

import atexit
import json
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rediscover.ocr.adapters.kraken_wsl import (
    KRAKEN_ROCM_WSL_PYTHON,
    KRAKEN_WSL_PYTHON,
    ROCM_BLLA_ENV,
    is_gpu_blla_device,
    is_gpu_rec_device,
    resolve_blla_device,
    resolve_model_version_meta,
    resolve_rec_device,
    resolve_seg_model_version_meta,
    windows_to_wsl_path,
)
from rediscover.ocr.schema import OcrChar, OcrLine, OcrPage, OcrWord

_WORKER_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "kraken_daemon_worker.py"
_DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[4] / "data"


class WarmKrakenDaemonClient:
    """Thread-safe persistent JSONL bridge to WSL2 `scripts/kraken_daemon_worker.py`.

    When `use_rocm_venv=False` (default), runs strictly in CPU `~/kraken-venv` with 0% GPU contact.
    When `use_rocm_venv=True` (opt-in via `seg_device="cuda:0"` or `REDISCOVER_KRAKEN_BLLA_DEVICE=cuda:0`),
    spawns `~/kraken-rocm-venv` with the validated ROCm/DXG environment variables so 2D-Conv BLLA
    segmentation runs on Radeon 890M GPU while 1D BiLSTM line recognition remains on Zen 5 CPU.
    """

    def __init__(
        self,
        *,
        threads: int = 8,
        distro: str | None = None,
        use_rocm_venv: bool = False,
    ) -> None:
        self.threads = max(1, int(threads))
        self.distro = distro
        self.use_rocm_venv = bool(use_rocm_venv)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def build_wsl_command(self) -> list[str]:
        py_bin = KRAKEN_ROCM_WSL_PYTHON if self.use_rocm_venv else KRAKEN_WSL_PYTHON
        env_prefix = ""
        if self.use_rocm_venv:
            exports = " ".join(f"{k}={v}" for k, v in ROCM_BLLA_ENV.items())
            env_prefix = f"export {exports}; "
        bash_cmd = (
            f'{env_prefix}case "$1" in "~"/*) py="$HOME/${{1:2}}" ;; *) py="$1" ;; esac; '
            'exec "$py" "$2" --threads "$3"'
        )
        return (
            ["wsl.exe"]
            + (["-d", self.distro] if self.distro else [])
            + [
                "-e",
                "bash",
                "-lc",
                bash_cmd,
                "_",
                py_bin,
                windows_to_wsl_path(_WORKER_SCRIPT),
                str(self.threads),
            ]
        )

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._stop_locked()
        cmd = self.build_wsl_command()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            proc.kill()
            raise RuntimeError("Warm Kraken daemon failed to start (empty handshake)")
        info = json.loads(ready_line)
        if not info.get("ready"):
            proc.kill()
            raise RuntimeError(f"Unexpected warm Kraken daemon handshake: {ready_line[:200]}")
        self._proc = proc

    def _stop_locked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._stop_locked()

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for attempt in range(2):
                try:
                    self._start_locked()
                    assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                    self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    self._proc.stdin.flush()
                    resp_line = self._proc.stdout.readline()
                    if not resp_line:
                        raise RuntimeError("Warm Kraken daemon closed stdout unexpectedly")
                    resp = json.loads(resp_line)
                    if not resp.get("ok"):
                        raise RuntimeError(f"Warm Kraken daemon error: {resp.get('error', 'unknown')}")
                    return resp
                except Exception:
                    self._stop_locked()
                    if attempt == 1:
                        raise
            raise RuntimeError("Warm Kraken daemon unreachable")


_GLOBAL_DAEMONS: dict[bool, WarmKrakenDaemonClient] = {}
_GLOBAL_LOCK = threading.Lock()


def get_warm_kraken_daemon(
    *,
    threads: int = 8,
    seg_device: str | None = None,
    rec_device: str | None = None,
) -> WarmKrakenDaemonClient:
    """Return cached CPU-only (default) or opt-in ROCm hybrid warm Kraken daemon."""
    use_rocm = is_gpu_blla_device(seg_device) or is_gpu_rec_device(rec_device)
    with _GLOBAL_LOCK:
        client = _GLOBAL_DAEMONS.get(use_rocm)
        if client is None:
            client = WarmKrakenDaemonClient(threads=threads, use_rocm_venv=use_rocm)
            atexit.register(client.close)
            _GLOBAL_DAEMONS[use_rocm] = client
        return client


def transcribe_page_kraken_warm(
    image_path: Path | str,
    *,
    page_num: int = 1,
    model_path: str,
    seg_model_path: str | None = None,
    seg_device: str | None = None,
    rec_device: str | None = None,
    script: str = "hebrew",
    rtl: bool = True,
    legacy_segment: bool = False,
    decode_mode: str = "greedy",  # "greedy" | "beam"
    lexicon_json: Path | None = None,
    bigrams_json: Path | None = None,
    ensemble_model_path: str | None = None,
    ensemble_weight: float = 0.45,
    beam_width: int = 16,
    alpha_word: float = 0.50,
    gamma_char: float = 0.13,
    beta_space: float = 1.10,
    alpha_bigram: float = 0.45,
    data_root: Path | None = None,
    threads: int = 8,
) -> OcrPage:
    """Run Kraken HTR via the persistent warm WSL2 daemon and return a standard `OcrPage`.

    `seg_device` and `rec_device` default to `"cpu"` (or `REDISCOVER_KRAKEN_BLLA_DEVICE` /
    `REDISCOVER_KRAKEN_REC_DEVICE`, also `"cpu"` by default) so the local Radeon 890M GPU stays
    100% idle unless explicitly opted in. `.safetensors` `PP-OCRv6` models support ROCm GPU
    recognition (`rec_device="cuda:0"`, `2.73x` faster) as well as CTC Beam & entropy extraction.
    """
    img_p = Path(image_path)
    sc = (script or "hebrew").strip().lower()
    if sc in {"persian", "ottoman"}:
        sc = "arabic"
    eff_seg_device = resolve_blla_device(seg_device)
    eff_rec_device = resolve_rec_device(rec_device) if str(model_path).lower().endswith(".safetensors") else "cpu"

    lex_p = lexicon_json
    bg_p = bigrams_json
    if decode_mode == "beam":
        root = data_root or _DEFAULT_DATA_ROOT
        if lex_p is None:
            cand = root / "corpora" / "pgp" / f"_ocr_lexicon_{sc}.json"
            if not cand.exists():
                from rediscover.ocr.lexicon import load_script_lexicon

                load_script_lexicon(sc, data_root=root)
            if cand.exists():
                lex_p = cand
        if bg_p is None:
            cand_bg = root / "corpora" / "pgp" / f"_ocr_bigrams_{sc}.json"
            if not cand_bg.exists():
                from rediscover.ocr.lexicon import load_script_bigrams

                load_script_bigrams(sc, data_root=root)
            if cand_bg.exists():
                bg_p = cand_bg

    payload: dict[str, Any] = {
        "cmd": "ocr",
        "image_path": windows_to_wsl_path(img_p),
        "model_path": model_path,
        "seg_model_path": seg_model_path or "",
        "seg_device": eff_seg_device,
        "rec_device": eff_rec_device,
        "ensemble_model_path": ensemble_model_path or "",
        "ensemble_weight": float(ensemble_weight),
        "script": sc,
        "rtl": bool(rtl),
        "legacy_segment": bool(legacy_seg := legacy_segment),
        "decode_mode": decode_mode,
        "lexicon_json": windows_to_wsl_path(lex_p) if lex_p and lex_p.exists() else "",
        "bigrams_json": windows_to_wsl_path(bg_p) if bg_p and bg_p.exists() else "",
        "beam_width": int(beam_width),
        "alpha_word": float(alpha_word),
        "gamma_char": float(gamma_char),
        "beta_space": float(beta_space),
        "alpha_bigram": float(alpha_bigram),
    }

    daemon = get_warm_kraken_daemon(threads=threads, seg_device=eff_seg_device, rec_device=eff_rec_device)
    resp = daemon.request(payload)

    from rediscover.ocr.reading_order import repair_page_reading_order

    raw_lines = list(resp.get("lines") or [])
    raw_regions = list(resp.get("regions") or [])
    raw_page_size = resp.get("page_size")
    page_size_tuple = (
        (int(raw_page_size[0]), int(raw_page_size[1]))
        if isinstance(raw_page_size, (list, tuple)) and len(raw_page_size) == 2
        else None
    )
    ro = repair_page_reading_order(
        raw_lines,
        regions=raw_regions,
        page_size=page_size_tuple,
        rtl=bool(rtl),
    )
    ordered_lines_raw = ro["lines"]

    lines: list[OcrLine] = []
    for ln in ordered_lines_raw:
        txt = (ln.get("text") or "").strip()
        if not txt:
            continue
        conf = float(ln.get("conf", 0.0))
        bbox = ln.get("bbox")
        raw_words = ln.get("words") or []
        if raw_words:
            words = [
                OcrWord(
                    text=str(w.get("text") or ""),
                    confidence=float(w.get("conf", conf)),
                    bbox=w.get("bbox") or bbox,
                )
                for w in raw_words
                if (w.get("text") or "").strip()
            ]
        else:
            words = [OcrWord(text=w, confidence=conf, bbox=bbox) for w in txt.split() if w]
        chars = [
            OcrChar(
                char=str(c.get("c") or c.get("char") or ""),
                confidence=float(c.get("conf", c.get("confidence", conf))),
                bbox=c.get("bbox"),
            )
            for c in (ln.get("chars") or [])
            if (c.get("c") or c.get("char")) and c.get("bbox")
        ]
        lines.append(
            OcrLine(
                text=txt,
                confidence=conf,
                bbox=bbox,
                words=words,
                chars=chars,
                region_id=str(ln.get("region_id") or ""),
                zone_role=str(ln.get("zone_role") or ""),
            )
        )

    repaired_text = "\n".join(ln.text for ln in lines) if lines else str(resp.get("text") or "")
    repaired_greedy = (
        "\n".join(str(ln.get("greedy") or ln.get("text") or "").strip() for ln in ordered_lines_raw if (ln.get("greedy") or ln.get("text") or "").strip())
        if ordered_lines_raw
        else str(resp.get("greedy_text") or "")
    )

    model_label = Path(model_path).stem
    if ensemble_model_path:
        model_label = f"{model_label}+{Path(ensemble_model_path).stem}"
    if decode_mode == "beam":
        model_label = f"{model_label} [CTC-Beam]"
    if legacy_seg:
        model_label = f"{model_label} [legacy]"

    daemon_prov = dict(resp.get("provenance") or {})
    rec_meta = resolve_model_version_meta(model_path)
    ens_meta = resolve_model_version_meta(ensemble_model_path) if ensemble_model_path else None
    seg_meta = resolve_seg_model_version_meta(seg_model_path)
    rec_file = dict(daemon_prov.get("rec_model") or {})
    ens_file = dict(daemon_prov.get("ensemble_model") or {}) if ensemble_model_path else None
    seg_file = dict(daemon_prov.get("seg_model") or {})

    model_provenance: dict[str, Any] = {
        "preset_id": rec_meta["preset_id"],
        "model_version": rec_meta["model_version"],
        "model_filename": rec_file.get("filename") or Path(model_path).name,
        "model_sha256_12": rec_file.get("sha256_12", ""),
        "model_mtime_utc": rec_file.get("mtime_utc", ""),
        "synthetic_augmented": bool(
            rec_meta["synthetic_augmented"] or (ens_meta["synthetic_augmented"] if ens_meta else False)
        ),
        "base_clean_model": rec_meta["base_clean_model"],
        "ensemble_preset": ens_meta["preset_id"] if ens_meta else "",
        "ensemble_model_version": ens_meta["model_version"] if ens_meta else "",
        "ensemble_sha256_12": (ens_file or {}).get("sha256_12", ""),
        "ensemble_weight": float(ensemble_weight) if ensemble_model_path else 0.0,
        "seg_model_id": seg_meta["seg_model_id"],
        "seg_model_version": seg_meta["seg_model_version"],
        "seg_model_sha256_12": seg_file.get("sha256_12", ""),
        "seg_synthetic_augmented": bool(seg_meta["seg_synthetic_augmented"]),
        "legacy_segment": bool(legacy_seg),
        "decode_mode": decode_mode,
        "kraken_version": daemon_prov.get("kraken_version", ""),
        "torch_version": daemon_prov.get("torch_version", ""),
        "seg_device_requested": daemon_prov.get("seg_device_requested", eff_seg_device),
        "seg_device_used": daemon_prov.get("seg_device_used", "cpu"),
        "seg_device_fallback": daemon_prov.get("seg_device_fallback", ""),
        "rec_device_used": daemon_prov.get("rec_device_used", "cpu"),
        "ocr_timestamp_utc": daemon_prov.get("ocr_timestamp_utc") or datetime.now(timezone.utc).isoformat(),
    }

    return OcrPage(
        page_num=page_num,
        image_path=str(img_p),
        text=repaired_text,
        lines=lines,
        confidence=float(resp.get("mean_conf", 0.0)),
        engine="kraken_warm_daemon",
        model_used=model_label,
        metadata={
            "decode_mode": decode_mode,
            "greedy_text": repaired_greedy,
            "changed_lines": resp.get("changed_lines", 0),
            "total_uncertain_chars": resp.get("total_uncertain_chars", 0),
            "ctc_entropy": float(resp.get("mean_ctc_entropy") or 0.0),
            "ctc_norm_entropy": float(resp.get("mean_ctc_norm_entropy") or 0.0),
            "model_provenance": model_provenance,
            "sec": resp.get("sec", 0.0),
            "layout_mode": ro["layout_mode"],
            "reading_order_repaired": ro["reordered"],
            "marginal_reattached": ro["marginal_reattached"],
            "supralinear_filtered": ro["supralinear_filtered"],
            "streams": ro["streams"],
            "apparatus_marks": ro["apparatus_marks"],
            "regions": raw_regions,
            "lines_detail": ordered_lines_raw,
        },
    )
