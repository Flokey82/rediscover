"""Wave 6 unit & integration tests for Kraken 7 PP-OCRv6 (.safetensors) CTC Beam & ROCm GPU rec_device."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from rediscover.ocr.adapters.kraken_daemon import WarmKrakenDaemonClient
from rediscover.ocr.adapters.kraken_wsl import (
    ROCM_BLLA_ENV,
    is_gpu_rec_device,
    resolve_rec_device,
)
from rediscover.ocr.ctc_beam import (
    HistoricalLanguageModel,
    compute_ctc_entropy,
    ctc_prefix_beam_decode,
)


def _load_daemon_worker_mod():
    p = Path(__file__).resolve().parents[1] / "scripts" / "kraken_daemon_worker.py"
    spec = importlib.util.spec_from_file_location("kraken_daemon_worker_test", str(p))
    assert spec and spec.loader
    # Verify pure helpers without needing WSL kraken installed on Windows
    src = p.read_text(encoding="utf-8")
    return src


def test_resolve_rec_device_defaults_cpu_and_supports_opt_in(monkeypatch):
    monkeypatch.delenv("REDISCOVER_KRAKEN_REC_DEVICE", raising=False)
    assert resolve_rec_device() == "cpu"
    assert is_gpu_rec_device() is False
    assert resolve_rec_device("rocm") == "cuda:0"
    assert resolve_rec_device("gpu") == "cuda:0"
    assert resolve_rec_device("cuda:0") == "cuda:0"
    assert is_gpu_rec_device("cuda:0") is True
    monkeypatch.setenv("REDISCOVER_KRAKEN_REC_DEVICE", "rocm")
    assert resolve_rec_device() == "cuda:0"
    assert is_gpu_rec_device() is True


def test_rocm_env_disables_torch_compile_inductor():
    assert ROCM_BLLA_ENV.get("TORCH_COMPILE_DISABLE") == "1"
    assert ROCM_BLLA_ENV.get("MIOPEN_FIND_MODE") == "FAST"
    client = WarmKrakenDaemonClient(threads=4, use_rocm_venv=True)
    cmd = " ".join(client.build_wsl_command())
    assert "TORCH_COMPILE_DISABLE=1" in cmd
    assert "kraken-rocm-venv" in cmd
    cpu_client = WarmKrakenDaemonClient(threads=8, use_rocm_venv=False)
    cpu_cmd = " ".join(cpu_client.build_wsl_command())
    assert "kraken-rocm-venv" not in cpu_cmd


def test_ppocrv6_raw_logits_to_probs_and_beam_decode():
    """Simulate Kraken 7 PPOCRv6Model raw negative/positive CTC logits (C, T) -> softmax -> beam decode + entropy."""
    # Codec: 1='a', 2='b', 3=' ', 0=blank
    id_to_char = {1: "a", 2: "b", 3: " "}
    # Construct raw unnormalized logits spelling "ab" with a slight ambiguity between 'a' and 'b' at t=0
    logits = np.full((4, 6), -10.0, dtype=np.float32)
    logits[1, 0] = 4.0   # 'a'
    logits[2, 0] = 2.0   # 'b' (runner up)
    logits[0, 1] = 8.0   # blank
    logits[2, 2] = 6.0   # 'b'
    logits[0, 3] = 8.0   # blank
    logits[0, 4] = 8.0   # blank
    logits[0, 5] = 8.0   # blank

    # Column-wise softmax (exact logic of _logits_to_probs)
    shifted = logits - logits.max(axis=0, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.clip(probs.sum(axis=0, keepdims=True), 1e-8, None)

    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-5)
    ent = compute_ctc_entropy(probs)
    assert ent["active_frames"] == 2
    assert ent["mean_entropy"] > 0.0

    lm = HistoricalLanguageModel({"ab": 500, "bb": 1}, script="latin")
    dec = ctc_prefix_beam_decode(probs, id_to_char, lm=lm, rtl_reverse=False, beam_width=8)
    assert dec["greedy_text"] == "ab"
    assert dec["text"] == "ab"
    assert dec["ctc_entropy"] > 0.0


def test_daemon_worker_supports_safetensors_return_logits_and_rec_device():
    src = _load_daemon_worker_mod()
    assert "return_logits=True" in src
    assert "_logits_to_probs" in src
    assert "rec_device" in src
    assert 'if (decode_mode == "beam" and id_to_char)' in src
