"""Resumable downloader for official OzNet (oznet.org.au) Yanco full-profile archives.

ISMN's OzNet archive ends at 2021-09-01, whereas the official OzNet data portal
(https://www.oznet.org.au/mdbdata/mdbdata.html) publishes Yanco Y1-Y13 90 cm profile
records through Summer 2025 (ending 2026-02-28, covering >79% of the 2024-08..2026-07
test split).

Usage:
    python -m src.data.download_oznet --min-year 2018 --workers 6
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from configs.paths import RAW_SOURCE_DIRS

OZNET_JSON_URL = "https://www.oznet.org.au/mdbdata/jsonData.json"
OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

# Official Yanco Y1-Y13 coordinates from https://www.oznet.org.au/y{1..13}.html
# (matching ISMN OZNET coordinates to 5 decimal places, plus Y3).
YANCO_CORE_META: dict[str, dict[str, object]] = {
    "Y1": {"ismn_name": "Uri-Park", "lat": -34.62888, "lon": 145.84895},
    "Y2": {"ismn_name": "Banandra", "lat": -34.65478, "lon": 146.11028},
    "Y3": {"ismn_name": "Yanco-Y3", "lat": -34.62080, "lon": 146.42390},
    "Y4": {"ismn_name": "Eulo", "lat": -34.71943, "lon": 146.02003},
    "Y5": {"ismn_name": "Dry-Lake", "lat": -34.72835, "lon": 146.29317},
    "Y6": {"ismn_name": "S-Coleambally", "lat": -34.84262, "lon": 145.86692},
    "Y7": {"ismn_name": "Yamma-Road", "lat": -34.85183, "lon": 146.11530},
    "Y8": {"ismn_name": "Wynella", "lat": -34.84697, "lon": 146.41398},
    "Y9": {"ismn_name": "Yammacoona", "lat": -34.96777, "lon": 146.01632},
    "Y10": {"ismn_name": "Cheverelis", "lat": -35.00535, "lon": 146.30988},
    "Y11": {"ismn_name": "Bundure", "lat": -35.10975, "lon": 145.93553},
    "Y12": {"ismn_name": "Spring-Bank", "lat": -35.06960, "lon": 146.16893},
    "Y13": {"ismn_name": "Widgiewa", "lat": -35.09025, "lon": 146.30648},
}


def _fetch_bytes(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cygnss-sm-forecast/0.2"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _is_valid_xls(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 512:
        return False
    with path.open("rb") as f:
        if f.read(8) != OLE2_MAGIC:
            return False
    try:
        import xlrd

        wb = xlrd.open_workbook(str(path), on_demand=True)
        ok = len(wb.sheet_names()) > 0
        wb.release_resources()
        return ok
    except Exception:
        return False


def _candidate_urls(url: str) -> list[str]:
    base, name = url.rsplit("/", 1)
    cands = [url]
    lower = f"{base}/{name.lower()}"
    if lower not in cands:
        cands.append(lower)
    return cands


def _download_one(url: str, dest: Path, timeout: int = 45) -> tuple[str, str]:
    if _is_valid_xls(dest):
        return dest.name, "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_status = "error:unknown"
    for cand in _candidate_urls(url):
        try:
            data = _fetch_bytes(cand, timeout=timeout, retries=3)
            if not data.startswith(OLE2_MAGIC):
                last_status = f"invalid_header:{data[:40]!r}"
                continue
            tmp.write_bytes(data)
            if not _is_valid_xls(tmp):
                tmp.unlink(missing_ok=True)
                last_status = "corrupt_xls"
                continue
            tmp.replace(dest)
            return dest.name, "downloaded"
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_status = f"error:{exc}"
    return dest.name, last_status


def download_oznet_yanco(
    out_dir: Path | None = None,
    *,
    min_year: int = 2018,
    workers: int = 6,
    refresh_index: bool = False,
) -> dict[str, int]:
    root = out_dir or (RAW_SOURCE_DIRS["ismn_insitu"] / "r2_au" / "oznet_official")
    root.mkdir(parents=True, exist_ok=True)

    index_path = root / "jsonData.json"
    if refresh_index or not index_path.is_file():
        raw = _fetch_bytes(OZNET_JSON_URL, timeout=30)
        index_path.write_bytes(raw)
    records = json.loads(index_path.read_text(encoding="utf-8"))["data"]

    (root / "stations_meta.json").write_text(
        json.dumps(YANCO_CORE_META, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    seen_urls: set[str] = set()
    jobs: list[tuple[str, Path]] = []
    for rec in records:
        if str(rec.get("site", "")).upper() != "YANCO":
            continue
        station = str(rec.get("station", "")).upper()
        if station not in YANCO_CORE_META:
            continue
        year = int(rec.get("year", 0))
        if year < min_year:
            continue
        m = re.search(r"href=['\"]([^'\"]+)['\"]", str(rec.get("link", "")))
        if not m:
            continue
        url = m.group(1).strip()
        if url in seen_urls:
            continue
        seen_urls.add(url)
        fname = Path(url).name
        jobs.append((url, root / station / fname))

    jobs.sort(key=lambda item: str(item[1]))
    counts = {"total": len(jobs), "downloaded": 0, "skipped": 0, "failed": 0}
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_download_one, url, dest): (url, dest) for url, dest in jobs}
        for done_idx, fut in enumerate(as_completed(futs), 1):
            url, dest = futs[fut]
            _, status = fut.result()
            if status == "downloaded":
                counts["downloaded"] += 1
            elif status == "skipped":
                counts["skipped"] += 1
            else:
                counts["failed"] += 1
                failures.append((url, status))
            if done_idx % 50 == 0 or done_idx == len(jobs):
                print(
                    f"[oznet] {done_idx}/{len(jobs)} "
                    f"(downloaded={counts['downloaded']}, skipped={counts['skipped']}, failed={counts['failed']})",
                    flush=True,
                )

    manifest = {
        "source_index": OZNET_JSON_URL,
        "min_year": min_year,
        "counts": counts,
        "failures": failures,
    }
    (root / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description="Download official OzNet Yanco Y1-Y13 XLS archives.")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--min-year", type=int, default=2018)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--refresh-index", action="store_true")
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Return exit code 0 even if some source files failed validation/download.",
    )
    args = p.parse_args()
    counts = download_oznet_yanco(
        args.out_dir,
        min_year=args.min_year,
        workers=args.workers,
        refresh_index=args.refresh_index,
    )
    print("Done:", counts)
    if counts["failed"] > 0 and not args.allow_partial:
        print(
            f"ERROR: {counts['failed']} OzNet file(s) failed; inspect download_manifest.json "
            "or pass --allow-partial to accept partial archives.",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
