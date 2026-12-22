"""Unit tests for optional ROCm BLLA wiring (off/CPU by default) and OCR model provenance tracking."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from rediscover.ocr.adapters.kraken_daemon import (
    WarmKrakenDaemonClient,
    transcribe_page_kraken_warm,
)
from rediscover.ocr.adapters.kraken_wsl import (
    KRAKEN_MODELS,
    KRAKEN_MODEL_VERSIONS,
    KRAKEN_ROCM_WSL_PYTHON,
    KRAKEN_WSL_PYTHON,
    is_gpu_blla_device,
    resolve_blla_device,
    resolve_model_version_meta,
    resolve_seg_model_version_meta,
)
from rediscover.ocr.schema import OcrDocument, OcrPage


def test_blla_device_defaults_to_cpu_and_opt_in_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REDISCOVER_KRAKEN_BLLA_DEVICE", raising=False)
    assert resolve_blla_device() == "cpu"
    assert is_gpu_blla_device() is False

    assert resolve_blla_device("cpu") == "cpu"
    assert resolve_blla_device("rocm") == "cuda:0"
    assert resolve_blla_device("gpu") == "cuda:0"
    assert resolve_blla_device("cuda:0") == "cuda:0"
    assert is_gpu_blla_device("rocm") is True

    monkeypatch.setenv("REDISCOVER_KRAKEN_BLLA_DEVICE", "cuda:0")
    assert resolve_blla_device() == "cuda:0"
    assert is_gpu_blla_device() is True
    # Explicit cpu overrides env var so busy-GPU runs stay 100% CPU
    assert resolve_blla_device("cpu") == "cpu"
    assert is_gpu_blla_device("cpu") is False


def test_warm_daemon_command_cpu_vs_rocm() -> None:
    cpu_client = WarmKrakenDaemonClient(threads=6, use_rocm_venv=False)
    cpu_cmd = cpu_client.build_wsl_command()
    assert KRAKEN_WSL_PYTHON in cpu_cmd
    assert KRAKEN_ROCM_WSL_PYTHON not in cpu_cmd
    bash_str_cpu = " ".join(cpu_cmd)
    assert "HSA_ENABLE_DXG_DETECTION" not in bash_str_cpu

    rocm_client = WarmKrakenDaemonClient(threads=6, use_rocm_venv=True)
    rocm_cmd = rocm_client.build_wsl_command()
    assert KRAKEN_ROCM_WSL_PYTHON in rocm_cmd
    bash_str_rocm = " ".join(rocm_cmd)
    assert "HSA_ENABLE_DXG_DETECTION=1" in bash_str_rocm
    assert "HSA_TOOLS_DISABLE_REGISTER=1" in bash_str_rocm
    assert "MIOPEN_FIND_MODE=FAST" in bash_str_rocm


def test_all_kraken_models_have_semantic_versions() -> None:
    for preset_id, meta in KRAKEN_MODELS.items():
        assert preset_id in KRAKEN_MODEL_VERSIONS, f"Missing version entry for {preset_id}"
        by_id = resolve_model_version_meta(preset_id)
        by_path = resolve_model_version_meta(meta["path"])
        assert by_id["preset_id"] == preset_id
        assert by_id["model_version"] == KRAKEN_MODEL_VERSIONS[preset_id]
        assert by_path["preset_id"] == preset_id
        assert by_path["model_version"] == KRAKEN_MODEL_VERSIONS[preset_id]

    stock = resolve_seg_model_version_meta("")
    assert stock["seg_model_id"] == "stock_blla"
    assert stock["seg_model_version"] == "stock_blla_default"
    assert stock["seg_synthetic_augmented"] is False

    w4 = resolve_seg_model_version_meta("~/kraken-models/blla_wave4_archival.mlmodel")
    assert w4["seg_model_id"] == "blla_wave4_archival"
    assert w4["seg_model_version"] == "wave4_archival_v1"
    assert w4["seg_synthetic_augmented"] is True


def test_warm_transcribe_attaches_provenance_and_defaults_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REDISCOVER_KRAKEN_BLLA_DEVICE", raising=False)
    img = tmp_path / "folio_0001.jpg"
    img.write_bytes(b"fake")

    seen_payloads: list[dict] = []

    class _FakeDaemon:
        def request(self, payload: dict) -> dict:
            seen_payloads.append(payload)
            return {
                "ok": True,
                "text": "test line",
                "greedy_text": "test line",
                "mean_conf": 0.91,
                "lines": [{"text": "test line", "conf": 0.91, "bbox": [0, 0, 100, 20]}],
                "provenance": {
                    "kraken_version": "7.2",
                    "torch_version": "2.14.0+cpu",
                    "seg_device_requested": payload["seg_device"],
                    "seg_device_used": "cpu",
                    "seg_device_fallback": "",
                    "rec_device_used": "cpu",
                    "rec_model": {
                        "filename": "hebrew_genizah_ft.mlmodel",
                        "sha256_12": "abcdef123456",
                        "mtime_utc": "2026-11-30T17:49:00+00:00",
                    },
                    "seg_model": {
                        "filename": "blla_wave4_archival.mlmodel",
                        "sha256_12": "fedcba654321",
                    },
                    "ocr_timestamp_utc": "2026-12-17T12:00:00+00:00",
                },
            }

    with patch("rediscover.ocr.adapters.kraken_daemon.get_warm_kraken_daemon", return_value=_FakeDaemon()) as m_get:
        page = transcribe_page_kraken_warm(
            img,
            model_path="~/kraken-models/hebrew_genizah_ft.mlmodel",
            seg_model_path="~/kraken-models/blla_wave4_archival.mlmodel",
            script="hebrew",
        )

    m_get.assert_called_once_with(threads=8, seg_device="cpu", rec_device="cpu")
    assert seen_payloads[0]["seg_device"] == "cpu"
    prov = page.metadata["model_provenance"]
    assert prov["preset_id"] == "hebrew_genizah_ft"
    assert prov["model_version"] == "v4_clean"
    assert prov["model_sha256_12"] == "abcdef123456"
    assert prov["seg_model_id"] == "blla_wave4_archival"
    assert prov["seg_model_version"] == "wave4_archival_v1"
    assert prov["seg_model_sha256_12"] == "fedcba654321"
    assert prov["seg_device_used"] == "cpu"
    assert prov["rec_device_used"] == "cpu"

    # Verify OcrDocument save/load preserves model_provenance & translation
    page.translation = "sample gloss"
    doc = OcrDocument(doc_id="test_doc", title="Test Doc", pages=[page], metadata={"model_version": "v4_clean"})
    out = doc.save(tmp_path / "test_doc.ocr.json")
    loaded = OcrDocument.load(out)
    assert loaded.pages[0].translation == "sample gloss"
    assert loaded.pages[0].metadata["model_provenance"]["model_sha256_12"] == "abcdef123456"
    assert loaded.pages[0].metadata["model_provenance"]["model_version"] == "v4_clean"
