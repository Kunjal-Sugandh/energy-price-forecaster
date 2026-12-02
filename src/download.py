"""Step 1 of the pipeline: download data from SMARD.de into SQLite.

Run from the project folder:
    python -m src.download            # first run: everything since START_DATE
    python -m src.download            # later runs: only the new weeks (incremental)

How SMARD stores data:
1. An index file lists the start timestamps of all weekly "chunks".
2. Each chunk is one week of hourly values: {"series": [[timestamp_ms, value], ...]}.
   Hours that are not known yet have the value null.
"""
import argparse
import time

import pandas as pd
import requests

from src.config import RESOLUTION, SERIES, SMARD_BASE_URL, START_DATE, TIMEZONE
from src.database import get_connection, last_timestamp, missing_hours, table_summary, upsert_measurements

ONE_WEEK_MS = 7 * 24 * 3600 * 1000

session = requests.Session()
session.headers["User-Agent"] = "energy-price-forecaster (student project)"


def get_json(url: str, retries: int = 3) -> dict:
    """GET a URL and return the JSON. Retries a few times if the network hiccups."""
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()  # turns 404/500 into an error
            return response.json()
        except requests.RequestException as error:
            if attempt == retries:
                raise
            print(f"  ! {error} - retrying ({attempt}/{retries})")
            time.sleep(2 * attempt)


def get_chunk_timestamps(filter_id: int, region: str) -> list[int]:
    url = f"{SMARD_BASE_URL}/{filter_id}/{region}/index_{RESOLUTION}.json"
    return sorted(get_json(url)["timestamps"])


def get_chunk(filter_id: int, region: str, chunk_ts: int) -> list:
    url = (f"{SMARD_BASE_URL}/{filter_id}/{region}/"
           f"{filter_id}_{region}_{RESOLUTION}_{chunk_ts}.json")
    return get_json(url)["series"]


def chunks_to_download(chunk_timestamps: list[int], from_ms: int) -> list[int]:
    """Keep every weekly chunk that contains data at or after `from_ms`.
    A chunk i covers [ts_i, ts_{i+1}), so we keep it if the NEXT chunk starts after from_ms."""
    keep = []
    for i, ts in enumerate(chunk_timestamps):
        is_last = i == len(chunk_timestamps) - 1
        if is_last or chunk_timestamps[i + 1] > from_ms:
            keep.append(ts)
    return keep


def download_series(conn, name: str, info: dict, start_ms: int, full: bool = False) -> int:
    last = None if full else last_timestamp(conn, name)
    # Incremental: start one week before the last stored hour (values can be corrected)
    from_ms = start_ms if last is None else max(start_ms, last - ONE_WEEK_MS)

    all_chunks = get_chunk_timestamps(info["filter"], info["region"])
    chunks = chunks_to_download(all_chunks, from_ms)
    print(f"- {name}: {len(chunks)} weekly file(s) to download")

    total = 0
    for n, chunk_ts in enumerate(chunks, start=1):
        rows = get_chunk(info["filter"], info["region"], chunk_ts)
        rows = [(ts, v) for ts, v in rows if ts >= start_ms]
        total += upsert_measurements(conn, name, rows)
        if n % 25 == 0:
            print(f"    {n}/{len(chunks)} done")
        time.sleep(0.05)  # be polite to the server
    print(f"  saved {total} hourly values")
    return total


def run(start: str = START_DATE, full: bool = False) -> None:
    start_ms = int(pd.Timestamp(start, tz=TIMEZONE).timestamp() * 1000)
    conn = get_connection()
    print(f"Downloading SMARD data from {start} ...")
    for name, info in SERIES.items():
        download_series(conn, name, info, start_ms, full=full)
    print("\nWhat is in the database now:")
    print(table_summary(conn).to_string(index=False))

    try:
        from src import weather
        print()
        weather.run(start)
    except Exception as error:  # SMARD data is still useful without weather
        print(f"(!) Weather download failed: {error}")

    print("\nData quality check (hours with no value from SMARD):")
    for name in [*SERIES, "wx_wind"]:
        gaps = missing_hours(conn, name)
        if gaps.empty:
            print(f"- {name}: no gaps")
        else:
            days = sorted({ts.strftime("%d.%m.%Y") for ts in gaps})
            print(f"- {name}: {len(gaps)} missing hour(s) on {', '.join(days[:10])}"
                  + (" ..." if len(days) > 10 else ""))
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SMARD data into SQLite")
    parser.add_argument("--start", default=START_DATE, help="first date, e.g. 2023-01-01")
    parser.add_argument("--full", action="store_true", help="re-download everything")
    args = parser.parse_args()
    run(args.start, args.full)
