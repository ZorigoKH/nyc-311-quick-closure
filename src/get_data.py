"""Download NYC 311 service requests filed in 2025 from NYC Open Data.

Source: "311 Service Requests from 2020 to Present" (dataset erm2-nwe9),
https://data.cityofnewyork.us/d/erm2-nwe9

The full dataset has tens of millions of rows, so we only download the
requests filed in 2025, and only the columns we need. Each month is saved as
its own compressed file in data/raw/, for example 311_2025_01.csv.gz.

Run from the project folder:
    python3 src/get_data.py

It takes about 10-30 minutes. If it stops, run it again: months that are
already saved are skipped.
"""

import io
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
YEAR = 2025
PAGE = 100_000   # rows per request

COLUMNS = [
    "unique_key", "created_date", "closed_date", "due_date",
    "agency", "complaint_type", "descriptor", "location_type",
    "incident_zip", "borough", "community_board", "open_data_channel_type",
    "status", "resolution_action_updated_date", "latitude", "longitude",
]


def get_page(start, end, offset):
    """One page of requests filed between start and end, retrying on errors."""
    params = {
        "$select": ",".join(COLUMNS),
        "$where": f"created_date >= '{start}' AND created_date < '{end}'",
        "$order": "unique_key",
        "$limit": PAGE,
        "$offset": offset,
    }
    for attempt in range(5):
        try:
            response = requests.get(URL, params=params, timeout=300)
            response.raise_for_status()
            return pd.read_csv(io.StringIO(response.text), dtype=str)
        except Exception as error:
            wait = 10 * (attempt + 1)
            print(f"    error ({error}); retrying in {wait} s")
            time.sleep(wait)
    raise RuntimeError("Download failed 5 times in a row. Check your internet and run again.")


def download_month(month):
    out = RAW / f"311_{YEAR}_{month:02d}.csv.gz"
    if out.exists():
        print(f"{out.name} already saved, skipping")
        return
    start = f"{YEAR}-{month:02d}-01T00:00:00"
    end = f"{YEAR + (month == 12)}-{month % 12 + 1:02d}-01T00:00:00"
    pages, offset = [], 0
    while True:
        page = get_page(start, end, offset)
        pages.append(page)
        print(f"  {YEAR}-{month:02d}: {offset + len(page):,} rows so far")
        if len(page) < PAGE:
            break
        offset += PAGE
    month_table = pd.concat(pages, ignore_index=True)
    month_table.to_csv(out, index=False, compression="gzip")
    print(f"Saved {out.name}: {len(month_table):,} requests")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for month in range(1, 13):
        download_month(month)
    print("Done.")
