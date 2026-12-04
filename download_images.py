#!/usr/bin/env python3
"""Download the curated real-world tank/APC/IFV starter set from manifest.csv.

Run:
    python -m pip install -r requirements.txt
    python download_images.py

Images are saved to images/<class>/<view>/<filename>.
The script does not create labels or train/validation/test splits.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Dict

import requests

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.csv"
# Wikimedia asks for a descriptive User-Agent with a way to contact the requester,
# and rate-limits (HTTP 429) clients that download too fast.
USER_AGENT = ("CompSci471FinalDatasetDownloader/1.1 "
              "(https://github.com/ib34-co/CompSci471Final; educational class project) "
              "python-requests")
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6
DELAY_BETWEEN_FILES = 3.0  # seconds; be polite to source hosts


def get_with_retry(url: str, session: requests.Session) -> requests.Response:
    """GET a URL, waiting and retrying when the host says 'too many requests'."""
    wait = 5.0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = session.get(url, timeout=(15, 90), stream=True)
        if response.status_code not in RETRY_STATUS or attempt == MAX_ATTEMPTS:
            response.raise_for_status()
            return response
        retry_after = response.headers.get("Retry-After", "")
        delay = float(retry_after) if retry_after.isdigit() else wait
        response.close()
        print(f"    host returned {response.status_code}; waiting {delay:.0f}s "
              f"(attempt {attempt}/{MAX_ATTEMPTS})")
        time.sleep(delay)
        wait = min(wait * 2, 120)
    raise RuntimeError("unreachable")


def download_one(row: Dict[str, str], session: requests.Session) -> str:
    out_path = ROOT / "images" / row["class"] / row["view"] / row["filename"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return f"EXISTS {out_path.relative_to(ROOT)}"

    response = get_with_retry(row["image_url"], session)
    content_type = response.headers.get("Content-Type", "").lower()
    if "image/" not in content_type:
        raise ValueError(f"Not an image response ({content_type or 'unknown type'}): {row['image_url']}")

    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    size = 0
    try:
        with tmp_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    size += len(chunk)
        if size < 5_000:
            raise ValueError(f"Downloaded file is unexpectedly small ({size} bytes)")
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return f"DOWNLOADED {out_path.relative_to(ROOT)} ({size:,} bytes)"


def main() -> int:
    if not MANIFEST.exists():
        print(f"Manifest not found: {MANIFEST}", file=sys.stderr)
        return 2
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    failures = []
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Found {len(rows)} image records in {MANIFEST.name}")
    for index, row in enumerate(rows, start=1):
        result = ""
        try:
            result = download_one(row, session)
            print(f"[{index}/{len(rows)}] {row['id']} {row['vehicle_or_scene']}: {result}", flush=True)
        except Exception as exc:  # keep trying other images if one source is unavailable
            failures.append((row["id"], row["image_url"], str(exc)))
            print(f"[{index}/{len(rows)}] ERROR {row['id']}: {exc}", file=sys.stderr)
        if not result.startswith("EXISTS"):
            time.sleep(DELAY_BETWEEN_FILES)  # no need to wait after skipping a file

    report = ROOT / "download_report.csv"
    with report.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "image_url", "error"])
        writer.writerows(failures)

    success_count = len(rows) - len(failures)
    print(f"\nFinished: {success_count}/{len(rows)} downloaded or already present.")
    print(f"Failure report: {report.name}")
    if failures:
        print("Run this script again later: files already downloaded are skipped.")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
