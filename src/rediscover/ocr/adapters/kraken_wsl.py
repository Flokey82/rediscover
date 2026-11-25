"""Optional WSL2 Kraken HTR adapter (polygon segmentation + per-word bboxes + confidence)."""

from __future__ import annotations

import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from rediscover.ocr.schema import OcrLine, OcrPage, OcrWord


def windows_to_wsl_path(path: Path) -> str:
    resolved = str(path.resolve())
    if len(resolved) >= 2 and resolved[1] == ":":
        drive = resolved[0].lower()
        rest = resolved[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return resolved.replace("\\", "/")


def check_wsl_kraken_status(distro: str | None = None) -> dict[str, Any]:
    """Check whether WSL2 and Kraken HTR are available on this Windows host."""
    status: dict[str, Any] = {
        "wsl_available": False,
        "kraken_available": False,
        "kraken_version": "",
        "install_hint": (
            "In WSL2 (Debian/Ubuntu): python3 -m venv ~/kraken-venv && "
            "~/kraken-venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && "
            "~/kraken-venv/bin/pip install kraken && "
            "~/kraken-venv/bin/kraken get 10.5281/zenodo.7050270  # Muharaf Arabic manuscript model"
        ),
    }
    try:
        probe = "command -v kraken || (test -x \"$HOME/kraken-venv/bin/kraken\" && echo \"$HOME/kraken-venv/bin/kraken\")"
        cmd = ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", "bash", "-lc", probe]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        status["wsl_available"] = True
        kpath = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        if res.returncode == 0 and kpath:
            status["kraken_available"] = True
            status["kraken_path"] = kpath
            v = subprocess.run(
                ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", kpath, "--version"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            status["kraken_version"] = (v.stdout or v.stderr).strip()
    except Exception as exc:
        status["error"] = str(exc)
    return status


def parse_alto_xml(alto_xml: str, image_path: Path, page_num: int, model_name: str) -> OcrPage:
    """Parse Kraken ALTO-XML output into OcrPage with exact line/word pixel bboxes & confidences."""
    root = ET.fromstring(alto_xml)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    lines: list[OcrLine] = []
    all_confs: list[float] = []

    for tl in root.iter(f"{ns}TextLine"):
        lh = int(float(tl.attrib.get("HPOS", 0)))
        lv = int(float(tl.attrib.get("VPOS", 0)))
        lw = int(float(tl.attrib.get("WIDTH", 0)))
        lht = int(float(tl.attrib.get("HEIGHT", 0)))
        line_bbox = [lh, lv, lh + lw, lv + lht] if lw > 0 and lht > 0 else None

        words: list[OcrWord] = []
        word_confs: list[float] = []
        for st in tl.findall(f"{ns}String"):
            content = (st.attrib.get("CONTENT") or "").strip()
            if not content:
                continue
            wc = float(st.attrib.get("WC", 0.85))
            wh = int(float(st.attrib.get("HPOS", 0)))
            wv = int(float(st.attrib.get("VPOS", 0)))
            ww = int(float(st.attrib.get("WIDTH", 0)))
            wht = int(float(st.attrib.get("HEIGHT", 0)))
            wbbox = [wh, wv, wh + ww, wv + wht] if ww > 0 and wht > 0 else line_bbox
            words.append(OcrWord(text=content, confidence=wc, bbox=wbbox))
            word_confs.append(wc)
            all_confs.append(wc)

        if words:
            line_text = " ".join(w.text for w in words)
            line_conf = round(sum(word_confs) / len(word_confs), 4)
            lines.append(OcrLine(text=line_text, confidence=line_conf, bbox=line_bbox, words=words))

    mean_conf = round(sum(all_confs) / len(all_confs), 4) if all_confs else 0.0
    return OcrPage(
        page_num=page_num,
        image_path=str(image_path.resolve()),
        text="\n".join(ln.text for ln in lines),
        engine="kraken_wsl",
        model_used=model_name,
        confidence=mean_conf,
        lines=lines,
    )


def resolve_wsl_kraken_bin(distro: str | None = None, kraken_bin: str = "kraken") -> str:
    """Resolve kraken binary path inside WSL2 (checking $PATH and ~/kraken-venv/bin/kraken)."""
    if "/" in kraken_bin:
        return kraken_bin
    probe = f'command -v {kraken_bin} || (test -x "$HOME/kraken-venv/bin/{kraken_bin}" && echo "$HOME/kraken-venv/bin/{kraken_bin}")'
    cmd = ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", "bash", "-lc", probe]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip().splitlines()[-1]
    return kraken_bin


def transcribe_page_kraken_wsl(
    image_path: Path,
    page_num: int,
    model_path: str,
    distro: str | None = None,
    kraken_bin: str = "kraken",
    rtl: bool = True,
) -> OcrPage:
    """Invoke Kraken inside WSL2 on a manuscript image and return bbox-aligned OcrPage."""
    wsl_img = windows_to_wsl_path(image_path)
    resolved_bin = resolve_wsl_kraken_bin(distro=distro, kraken_bin=kraken_bin)
    resolved_model = model_path
    if model_path.startswith("~/"):
        hres = subprocess.run(
            ["wsl.exe"] + (["-d", distro] if distro else []) + ["--", "bash", "-lc", "getent passwd $(whoami) | cut -d: -f6"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        home = hres.stdout.strip().splitlines()[-1] if hres.stdout.strip() else ""
        if home:
            resolved_model = f"{home}/{model_path[2:]}"
    with tempfile.TemporaryDirectory() as td:
        out_xml = Path(td) / "page.alto.xml"
        wsl_out = windows_to_wsl_path(out_xml)
        cmd = (
            ["wsl.exe"]
            + (["-d", distro] if distro else [])
            + [
                "--",
                resolved_bin,
                "-a",
                "-d",
                "cpu",
                "-i",
                wsl_img,
                wsl_out,
                "segment",
                "-bl",
                "-d",
                "horizontal-rl" if rtl else "horizontal-lr",
                "ocr",
                "-m",
                resolved_model,
                "--base-dir",
                "R" if rtl else "L",
            ]
        )
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode != 0 or not out_xml.exists():
            raise RuntimeError(f"WSL Kraken failed ({res.returncode}): {res.stderr.strip()}")
        xml_text = out_xml.read_text(encoding="utf-8", errors="replace")
    return parse_alto_xml(xml_text, image_path=image_path, page_num=page_num, model_name=model_path)
