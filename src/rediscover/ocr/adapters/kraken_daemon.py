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
from pathlib import Path
from typing import Any

from rediscover.ocr.adapters.kraken_wsl import KRAKEN_WSL_PYTHON, windows_to_wsl_path
from rediscover.ocr.schema import OcrChar, OcrLine, OcrPage, OcrWord

_WORKER_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "kraken_daemon_worker.py"
_DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[4] / "data"


class WarmKrakenDaemonClient:
    """Thread-safe persistent JSONL bridge to WSL2 `scripts/kraken_daemon_worker.py`."""

    def __init__(self, *, threads: int = 8, distro: str | None = None) -> None:
        self.threads = max(1, int(threads))
        self.distro = distro
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._stop_locked()
        cmd = (
            ["wsl.exe"]
            + (["-d", self.distro] if self.distro else [])
            + [
                "-e",
                "bash",
                "-lc",
                'case "$1" in "~"/*) py="$HOME/${1:2}" ;; *) py="$1" ;; esac; exec "$py" "$2" --threads "$3"',
                "_",
                KRAKEN_WSL_PYTHON,
                windows_to_wsl_path(_WORKER_SCRIPT),
                str(self.threads),
            ]
        )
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


_GLOBAL_DAEMON: WarmKrakenDaemonClient | None = None
_GLOBAL_LOCK = threading.Lock()


def get_warm_kraken_daemon(*, threads: int = 8) -> WarmKrakenDaemonClient:
    global _GLOBAL_DAEMON
    with _GLOBAL_LOCK:
        if _GLOBAL_DAEMON is None:
            _GLOBAL_DAEMON = WarmKrakenDaemonClient(threads=threads)
            atexit.register(_GLOBAL_DAEMON.close)
        return _GLOBAL_DAEMON


def transcribe_page_kraken_warm(
    image_path: Path | str,
    *,
    page_num: int = 1,
    model_path: str,
    seg_model_path: str | None = None,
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
    """Run Kraken HTR via the persistent warm WSL2 daemon and return a standard `OcrPage`."""
    img_p = Path(image_path)
    sc = (script or "hebrew").strip().lower()
    if sc in {"persian", "ottoman"}:
        sc = "arabic"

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

    daemon = get_warm_kraken_daemon(threads=threads)
    resp = daemon.request(payload)

    lines: list[OcrLine] = []
    for ln in resp.get("lines") or []:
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
        lines.append(OcrLine(text=txt, confidence=conf, bbox=bbox, words=words, chars=chars))

    model_label = Path(model_path).stem
    if ensemble_model_path:
        model_label = f"{model_label}+{Path(ensemble_model_path).stem}"
    if decode_mode == "beam":
        model_label = f"{model_label} [CTC-Beam]"
    if legacy_seg:
        model_label = f"{model_label} [legacy]"

    return OcrPage(
        page_num=page_num,
        image_path=str(img_p),
        text=str(resp.get("text") or ""),
        lines=lines,
        confidence=float(resp.get("mean_conf", 0.0)),
        engine="kraken_warm_daemon",
        model_used=model_label,
        metadata={
            "decode_mode": decode_mode,
            "greedy_text": resp.get("greedy_text", ""),
            "changed_lines": resp.get("changed_lines", 0),
            "total_uncertain_chars": resp.get("total_uncertain_chars", 0),
            "sec": resp.get("sec", 0.0),
            "lines_detail": resp.get("lines") or [],
        },
    )
