#!/usr/bin/env python3
"""Resilient Zenodo Direct Bucket API File Uploader (with curl HTTP/1.1 streaming, retries & MD5 check).

Reads `ZENODO_TOKEN` from (in order):
  1. Environment variable `ZENODO_TOKEN`
  2. `.env` (`ZENODO_TOKEN=...`, gitignored)
  3. `data/private/zenodo.local.json` (`{"token": "..."}`, gitignored)

Uses Zenodo's documented high-reliability **direct bucket API** (`GET /api/deposit/depositions/{id}` ->
`links.bucket` -> `PUT {bucket}/{filename}` via `curl.exe --http1.1 -T`), bypassing InvenioRDM's
flaky `/draft/files/.../content` single-shot rollback bug!

Usage:
  .venv\\Scripts\\python.exe scripts/upload_zenodo_draft.py --draft-id 25756311 --file data/releases/bavarian_rural_courts_htr_v1.0_zenodo.zip --publish
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API_BASE = "https://zenodo.org/api"


def load_zenodo_token() -> str:
    tok = os.environ.get("ZENODO_TOKEN", "").strip()
    if tok:
        return tok
    env_p = ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line.startswith("ZENODO_TOKEN="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    priv_p = ROOT / "data/private/zenodo.local.json"
    if priv_p.exists():
        try:
            data = json.loads(priv_p.read_text(encoding="utf-8"))
            val = str(data.get("token") or data.get("ZENODO_TOKEN") or "").strip()
            if val:
                return val
        except Exception:
            pass
    raise SystemExit(
        "Missing Zenodo API token! Add `ZENODO_TOKEN=<your_token>` to `.env` or "
        "`{\"token\": \"...\"}` to `data/private/zenodo.local.json`."
    )


def _api_json(method: str, url: str, token: str, *, retries: int = 4) -> dict:
    headers = {"Authorization": f"Bearer {token}", "User-Agent": "RediscoverZenodoUploader/2.0"}
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            last_err = RuntimeError(f"HTTP {e.code} {method} {url}: {body[:400]}")
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(5 * attempt)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            time.sleep(5 * attempt)
    assert last_err is not None
    raise last_err


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_to_draft(draft_id: str, file_path: Path, token: str, publish: bool = False) -> None:
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    fname = file_path.name
    qname = urllib.parse.quote(fname, safe="")
    local_md5 = _md5(file_path)
    fsize = file_path.stat().st_size
    print(f"[ZENODO] Preparing {fname} ({fsize/1e6:.2f} MB, md5={local_md5}) -> draft {draft_id}", flush=True)

    # 1. Fetch deposition & direct bucket URL
    dep = _api_json("GET", f"{API_BASE}/deposit/depositions/{draft_id}", token)
    bucket_url = (dep.get("links") or {}).get("bucket")
    if not bucket_url:
        raise RuntimeError(f"No bucket URL found on deposition {draft_id}: {dep.get('links')}")

    # Check if already uploaded & matching MD5
    already_ok = any(
        (f.get("filename") == fname and f.get("checksum") == local_md5)
        for f in (dep.get("files") or [])
    )
    if already_ok:
        print(f"  [OK] {fname} ALREADY present & MD5-verified on draft {draft_id}!", flush=True)
    else:
        put_url = f"{bucket_url.rstrip('/')}/{qname}"
        ok = False
        # Convert Windows path to WSL path so we stream via Linux OpenSSL curl (avoids Windows Schannel EOF resets!)
        p_abs = file_path.resolve()
        wsl_path = f"/mnt/{p_abs.drive[0].lower()}" + p_abs.as_posix()[2:] if p_abs.drive else p_abs.as_posix()
        for attempt in range(1, 6):
            print(f"  [PUT attempt {attempt}/5] Streaming via WSL2 OpenSSL curl -> {bucket_url}/...", flush=True)
            proc = subprocess.run(
                [
                    "wsl", "--", "curl",
                    "-sS",
                    "--fail-with-body",
                    "--max-time", "300",
                    "-H", f"Authorization: Bearer {token}",
                    "-H", "Expect:",
                    "-T", wsl_path,
                    put_url,
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                info = json.loads(proc.stdout)
                srv_md5 = str(info.get("checksum") or "")
                print(f"  [UPLOADED] size={info.get('size')} checksum={srv_md5}", flush=True)
                if srv_md5 and srv_md5 != f"md5:{local_md5}" and srv_md5 != local_md5:
                    raise RuntimeError(f"Checksum mismatch! local={local_md5} vs server={srv_md5}")
                ok = True
                break
            err_msg = (proc.stderr or proc.stdout or "").strip()[:300]
            print(f"  [RETRY {attempt}/5] curl rc={proc.returncode}: {err_msg}", flush=True)
            time.sleep(8 * attempt)
        if not ok:
            raise RuntimeError(f"Failed to upload {fname} to {draft_id} after 5 bucket attempts")

    if publish:
        print(f"  [PUBLISH] Publishing draft {draft_id}...", flush=True)
        pub = _api_json("POST", f"{API_BASE}/records/{draft_id}/draft/actions/publish", token)
        doi = (pub.get("pids") or {}).get("doi", {}).get("identifier") or pub.get("doi")
        concept_doi = (pub.get("parent") or {}).get("pids", {}).get("doi", {}).get("identifier")
        print(f"  [LIVE!] Published DOI: https://doi.org/{doi}", flush=True)
        if concept_doi:
            print(f"  [CONCEPT DOI] Cite-all-versions DOI: https://doi.org/{concept_doi}", flush=True)
    else:
        print(f"  [READY] Draft ready at: https://zenodo.org/uploads/{draft_id}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft-id", required=True, help="Existing Zenodo draft record ID")
    ap.add_argument("--file", required=True, help="Path to ZIP file to upload")
    ap.add_argument("--publish", action="store_true", help="Publish immediately after verified upload")
    args = ap.parse_args()

    token = load_zenodo_token()
    upload_to_draft(args.draft_id.strip(), Path(args.file), token, publish=args.publish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
