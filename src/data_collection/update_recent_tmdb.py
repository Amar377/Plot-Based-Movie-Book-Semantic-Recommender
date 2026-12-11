"""Refresh recent TMDB release years and append unseen movies to the global CSV.

This is intended for a daily scheduled run. It rescans the last three calendar
years without resuming its separate checkpoint, while the collector's CSV ID
set prevents already stored movies from being appended again.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import requests

from src.data_collection.tmdb_collector import Collector, ROOT


def main() -> int:
    end_year = date.today().year
    start_year = max(1870, end_year - 2)
    output = ROOT / "datasets/tmdb_global_movies.csv"
    state_dir = ROOT / "datasets/tmdb_incremental_refresh"
    try:
        collector = Collector(output, state_dir)
        # Deliberately start a fresh rolling window each time. The output CSV
        # is reconciled at startup and remains the deduplication source of truth.
        report = collector.run(start_year, end_year, resume=False)
    except (RuntimeError, requests.RequestException) as exc:
        print(f"Recent TMDB refresh stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
