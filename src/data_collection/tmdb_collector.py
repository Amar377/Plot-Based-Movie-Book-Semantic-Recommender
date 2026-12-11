"""Resumable global movie collector using TMDB's official v3 API."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.themoviedb.org/3"
PAGE_LIMIT = 500
FIELDS = ["tmdb_id", "imdb_id", "movie_id", "title", "original_title", "description", "overview", "original_language", "release_date", "release_year", "genres", "rating", "vote_average", "vote_count", "popularity", "poster_path", "adult", "overview_source", "search_text"]


def normalized(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def month_ranges(start_year: int, end_year: int) -> Iterator[tuple[str, str, str]]:
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            first = date(year, month, 1)
            last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
            yield f"{year:04d}-{month:02d}", first.isoformat(), last.isoformat()


def make_session(token: str) -> requests.Session:
    retry = Retry(total=5, connect=5, read=5, status=5, backoff_factor=1,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(["GET"]), respect_retry_after_header=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"Authorization": f"Bearer {token}", "accept": "application/json"})
    return session


class Collector:
    def __init__(self, output: Path, state_dir: Path, delay: float = 0.25):
        load_dotenv(ROOT / ".env")
        token = os.getenv("TMDB_ACCESS_TOKEN", "").strip()
        if not token:
            raise RuntimeError("TMDB_ACCESS_TOKEN is missing; set it in the project .env file.")
        self.session = make_session(token)
        self.output, self.state_dir, self.delay = output, state_dir, max(0, delay)
        state_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint = state_dir / "checkpoint.json"
        self.report_file = state_dir / "collection_report.json"
        self.failed_file = state_dir / "failed_requests.jsonl"
        self.logger = logging.getLogger("tmdb_collector")
        handler = logging.FileHandler(state_dir / "collector.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
        # movies_written is scoped to this process invocation; output_rows is
        # the reconciled total of data rows currently present in the CSV.
        self.report = {"status": "in_progress", "partitions": {}, "movies_seen": 0, "movies_written": 0,
                       "skipped_missing_overview": 0, "duplicates": 0, "uncertain_matches": 0,
                       "truncated_partitions": [], "failed_requests": 0, "output_rows": 0,
                       "collection_ranges": [], "incomplete_partitions": {}, "unprocessed_partitions": []}
        self.ids: set[str] = set()
        self.imdbs: set[str] = set()
        self.fallbacks: set[tuple[str, int, str]] = set()
        self._load_csv()

    def _load_csv(self):
        if self.output.exists():
            with self.output.open(encoding="utf-8-sig", newline="") as f:
                rows = csv.DictReader(f)
                for row in rows:
                    self.report["output_rows"] += 1
                    if row.get("tmdb_id"): self.ids.add(str(row["tmdb_id"]))
                    if row.get("imdb_id"): self.imdbs.add(row["imdb_id"])
                    self.fallbacks.add((normalized(row.get("title")), int(row["release_year"] or 0), row.get("original_language", "")))

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self.session.get(API + path, params=params, timeout=(10, 45))
            response.raise_for_status()
            if self.delay: time.sleep(self.delay)
            return response.json()
        except requests.RequestException as exc:
            self.report["failed_requests"] += 1
            self.logger.exception("Request failed: %s params=%s", path, params)
            with self.failed_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"path": path, "params": params, "error": str(exc)}) + "\n")
            raise

    def languages(self) -> list[str]:
        return sorted({str(x.get("iso_639_1", "")).strip() for x in self.get("/configuration/languages", {})
                       if str(x.get("iso_639_1", "")).strip()})

    @staticmethod
    def _date_halves(start: str, end: str) -> list[tuple[str, str]]:
        a, b = date.fromisoformat(start), date.fromisoformat(end)
        if a >= b: return []
        mid = a + (b - a) // 2
        return [(a.isoformat(), mid.isoformat()), ((mid + timedelta(days=1)).isoformat(), b.isoformat())]

    def discover(self, start: str, end: str, lang: str | None = None, depth: int = 0) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"language": "en-US", "sort_by": "primary_release_date.asc", "include_adult": "false",
              "include_video": "false", "primary_release_date.gte": start, "primary_release_date.lte": end, "page": 1}
        if lang: params["with_original_language"] = lang
        data = self.get("/discover/movie", params)
        pages = int(data.get("total_pages", 0)); results = list(data.get("results", []))
        if pages > PAGE_LIMIT:
            if lang:
                halves = self._date_halves(start, end)
                if halves and depth < 16:
                    return sum((self.discover(a, b, lang, depth + 1) for a, b in halves), [])
                self.report["truncated_partitions"].append({"start": start, "end": end, "language": lang, "pages": pages})
                return results
            # Split the global range by date first so unlisted language codes
            # remain covered by the unfiltered query.
            halves = self._date_halves(start, end)
            if halves and depth < 16:
                return sum((self.discover(a, b, depth=depth + 1) for a, b in halves), [])

            # A single very dense day cannot be fully paged. Query known codes
            # plus TMDB's unknown-language marker, deduplicate overlaps, and
            # retain a truncation record for any other unrecognized codes.
            rows = []
            seen_ids = set()
            for code in sorted(set(self.lang_codes) | {"xx"}):
                for movie in self.discover(start, end, code, depth + 1):
                    movie_id = str(movie.get("id", ""))
                    if movie_id and movie_id not in seen_ids:
                        seen_ids.add(movie_id)
                        rows.append(movie)
            self.report["truncated_partitions"].append({
                "start": start, "end": end, "language": None, "pages": pages,
                "reason": "unfiltered day exceeds page limit; unrecognized language codes may be missing",
            })
            return rows
        for page in range(2, min(pages, PAGE_LIMIT) + 1):
            p = dict(params, page=page)
            results.extend(self.get("/discover/movie", p).get("results", []))
        if pages > PAGE_LIMIT:
            self.report["truncated_partitions"].append({"start": start, "end": end, "language": lang, "pages": pages})
        return results

    def details(self, item: dict[str, Any]) -> dict[str, Any]:
        # Discovery responses carry the requested English overview. Details add IMDb ID and genre names.
        detail = self.get(f"/movie/{item['id']}", {"language": "en-US"})
        overview = str(item.get("overview") or detail.get("overview") or "").strip()
        if not overview:
            self.report["skipped_missing_overview"] += 1
            return {}
        release = str(item.get("release_date") or detail.get("release_date") or "")
        year = int(release[:4]) if re.match(r"^\d{4}", release) else ""
        title = item.get("title") or detail.get("title") or ""
        genres = [g.get("name", "") for g in detail.get("genres", []) if g.get("name")]
        row = {"tmdb_id": str(item["id"]), "imdb_id": detail.get("imdb_id") or "", "movie_id": str(item["id"]),
               "title": title, "original_title": item.get("original_title") or detail.get("original_title") or "",
               "description": overview, "overview": overview,
               "original_language": item.get("original_language") or detail.get("original_language") or "",
               "release_date": release, "release_year": year, "genres": json.dumps(genres, ensure_ascii=False),
               "rating": item.get("vote_average", detail.get("vote_average", "")),
               "vote_average": item.get("vote_average", detail.get("vote_average", "")), "vote_count": item.get("vote_count", detail.get("vote_count", "")),
               "popularity": item.get("popularity", detail.get("popularity", "")), "poster_path": item.get("poster_path") or "",
               "adult": item.get("adult", False), "overview_source": "tmdb_en-US",
               "search_text": " ".join([str(title), " ".join(genres), overview]).strip()}
        return row

    def write(self, row: dict[str, Any]) -> bool:
        key = str(row["tmdb_id"]); imdb = str(row["imdb_id"] or "")
        fallback = (normalized(row["title"]), int(row["release_year"] or 0), row["original_language"])
        if key in self.ids or (imdb and imdb in self.imdbs):
            self.report["duplicates"] += 1; return False
        if fallback in self.fallbacks:
            self.report["duplicates"] += 1; self.report["uncertain_matches"] += 1; return False
        fresh = not self.output.exists()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if fresh: writer.writeheader()
            writer.writerow(row)
        self.ids.add(key)
        if imdb: self.imdbs.add(imdb)
        self.fallbacks.add(fallback)
        self.report["movies_written"] += 1
        self.report["output_rows"] += 1
        # Persist immediately after the append. If the process dies before this
        # save, startup reconciliation rebuilds output_rows and IDs from CSV.
        self.save_state(getattr(self, "current_partition", ""))
        return True

    def save_state(self, partition: str):
        self._refresh_status()
        self._write_json_atomic(self.checkpoint, {"last_partition": partition, "report": self.report})
        self._write_json_atomic(self.report_file, self.report)

    @staticmethod
    def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
        """Replace one JSON state file atomically without truncating its prior version."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(value, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            # Cloud sync and endpoint scanners can briefly hold the destination
            # open on Windows. Retry only that transient replacement failure.
            for attempt in range(8):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if attempt == 7:
                        raise
                    time.sleep(min(0.1 * (2 ** attempt), 1.0))
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def _refresh_status(self) -> None:
        partitions = self.report["partitions"]
        # Normalize legacy test-limit labels and any unknown checkpoint values
        # to a retryable partial state rather than treating them as complete.
        for key, status in list(partitions.items()):
            if status not in {"complete", "partial", "truncated", "failed"}:
                partitions[key] = "partial"
        incomplete = {key: status for key, status in partitions.items()
                      if status in {"partial", "truncated", "failed"}}
        known_years = [int(key[:4]) for key in partitions if re.match(r"^\d{4}-\d{2}$", key)]
        ranges = self.report.get("collection_ranges", [])
        known_years.extend(int(item[bound]) for item in ranges for bound in ("start_year", "end_year"))
        unprocessed = []
        if known_years:
            for year in range(min(known_years), max(known_years) + 1):
                for month in range(1, 13):
                    key = f"{year:04d}-{month:02d}"
                    if key not in partitions:
                        unprocessed.append(key)
        self.report["incomplete_partitions"] = incomplete
        self.report["unprocessed_partitions"] = unprocessed
        if any(status == "failed" for status in partitions.values()):
            self.report["status"] = "failed"
        elif any(status == "partial" for status in partitions.values()) or unprocessed:
            self.report["status"] = "partial"
        elif any(status == "truncated" for status in partitions.values()) or self.report["truncated_partitions"]:
            self.report["status"] = "complete_with_truncation"
        else:
            self.report["status"] = "complete"

    def run(self, start_year: int, end_year: int, resume: bool = False, limit: int | None = None):
        self.lang_codes = self.languages()
        completed = set()
        if resume and self.checkpoint.exists():
            try:
                saved = json.loads(self.checkpoint.read_text(encoding="utf-8")).get("report", {})
                if isinstance(saved, dict):
                    # Partition progress is resumable; counters remain scoped to
                    # this execution and output_rows comes from the CSV scan.
                    self.report["partitions"] = saved.get("partitions", {})
                    self.report["truncated_partitions"] = saved.get("truncated_partitions", [])
                    self.report["collection_ranges"] = saved.get("collection_ranges", [])
                    completed = {key for key, status in saved.get("partitions", {}).items() if status == "complete"}
            except (ValueError, OSError): pass
        requested_range = {"start_year": start_year, "end_year": end_year}
        if requested_range not in self.report["collection_ranges"]:
            self.report["collection_ranges"].append(requested_range)
        self._refresh_status()
        count = 0
        for key, start, end in month_ranges(start_year, end_year):
            if key in completed: continue
            try:
                # A retry replaces stale truncation details for this month.
                self.report["truncated_partitions"] = [
                    item for item in self.report["truncated_partitions"]
                    if not (start <= item.get("start", "") <= end)
                ]
                self.current_partition = key
                self.report["partitions"][key] = "partial"
                # Persist the in-progress month before any requests. If stopped
                # during discovery, resume will retry it instead of treating it
                # as absent from the collection history.
                self.save_state(key)
                candidates = self.discover(start, end)
                seen_page = set()
                for candidate in candidates:
                    if str(candidate.get("id")) in seen_page: continue
                    seen_page.add(str(candidate.get("id")))
                    self.report["movies_seen"] += 1
                    # The CSV is the durable source of truth if the process stopped
                    # after writing a row but before checkpointing its partition.
                    if str(candidate.get("id")) in self.ids:
                        continue
                    row = self.details(candidate)
                    if row: self.write(row)
                    count += 1
                    if limit is not None and count >= limit:
                        truncated = any(start <= item.get("start", "") <= end
                                        for item in self.report["truncated_partitions"])
                        self.report["partitions"][key] = "truncated" if truncated else "partial"
                        self.report["status"] = "partial_test"
                        self.save_state(key)
                        return self.report
                # discover() records any inaccessible pages for this attempt.
                is_truncated = any(start <= item.get("start", "") <= end
                                   for item in self.report["truncated_partitions"])
                self.report["partitions"][key] = "truncated" if is_truncated else "complete"
                self.save_state(key)
            except Exception:
                self.report["partitions"][key] = "failed"
                self.save_state(key)
                raise
        self.save_state("")
        return self.report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start-year", type=int, default=1900)
    p.add_argument("--end-year", type=int, default=date.today().year)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path, default=ROOT / "datasets/tmdb_global_movies.csv")
    p.add_argument("--state-dir", type=Path, default=ROOT / "datasets/tmdb_collection")
    p.add_argument("--delay", type=float, default=0.25)
    args = p.parse_args(argv)
    if args.start_year < 1870 or args.end_year < args.start_year: p.error("invalid year range")
    try:
        collector = Collector(args.output, args.state_dir, args.delay)
        report = collector.run(args.start_year, args.end_year, args.resume, args.limit)
    except (RuntimeError, requests.RequestException) as exc:
        print(f"Collection stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
