# TMDB global movie collector

The collector uses TMDB's v3 API with `language=en-US` for returned metadata and does not normally filter discovery by original language. It writes a separate CSV with an English overview in both `description` and `overview`, preserves `original_language`, and records a derived `search_text`. It does not generate embeddings or update existing datasets or indexes.

## Configure

Put your TMDB v4 Read Access Token in the repository root `.env` file:

```dotenv
TMDB_ACCESS_TOKEN=your_read_access_token
```

The collector does not print the token. `.env` is excluded by `.gitignore`.

## Date partitions, pagination, and coverage

Collection is partitioned into calendar months. Discovery pages are read up to the collector's 500-page accessible limit. When an unfiltered month exceeds that limit, the collector recursively splits the date range and retries the smaller ranges without an original-language filter. This retains movies in all languages for those ranges.

If a single day still exceeds 500 pages, the collector queries language codes returned by TMDB's language configuration plus `xx`. Results are deduplicated by TMDB ID across those language queries. TMDB does not provide a reliable list of every arbitrary or unrecognized original-language value, so such a day is explicitly recorded as `truncated`; some records with other unknown codes may not be retrievable. Any language-specific date range that still exceeds the page limit is also marked truncated. A `complete_with_truncation` status does **not** mean complete catalogue coverage.

The date filters also cannot collect records that lack a usable primary release date. Treat this output as the largest practical date-addressable catalogue, not a guarantee that every TMDB movie record is represented.

## Three-stage collection: 1900–2026

Run each stage with the same output CSV and state directory. Use `--resume` from stage two onward so earlier partition progress is preserved:

```powershell
.\.venv\Scripts\python.exe -m src.data_collection.tmdb_collector --start-year 1900 --end-year 1949 --output datasets/tmdb_global_movies.csv --state-dir datasets/tmdb_collection
.\.venv\Scripts\python.exe -m src.data_collection.tmdb_collector --start-year 1950 --end-year 1999 --resume --output datasets/tmdb_global_movies.csv --state-dir datasets/tmdb_collection
.\.venv\Scripts\python.exe -m src.data_collection.tmdb_collector --start-year 2000 --end-year 2026 --resume --output datasets/tmdb_global_movies.csv --state-dir datasets/tmdb_collection
```

Stages are useful for monitoring and recovery; they do not reduce the total catalogue or API work. After the final stage, inspect the entire `partitions` map and `unprocessed_partitions`, not only the top-level status. The report records requested year ranges in `collection_ranges`; confirm those cover 1900–2026 and all 1,524 monthly partitions have status `complete` before treating the run as complete. `incomplete_partitions` lists partial, truncated, and failed partitions. Top-level statuses mean:

- `complete`: all months in the recorded year span are complete.
- `complete_with_truncation`: no month is partial, failed, or unprocessed, but one or more partitions were truncated; catalogue coverage is incomplete.
- `partial`: some recorded-range months are unprocessed or a partition is partial.
- `failed`: at least one partition failed; inspect the partition map and request log.

A later stage preserves statuses from earlier stages. On resume, only partitions marked `complete` are skipped; partial, truncated, failed, and unprocessed months are retried. Keep the CSV and state directory together and reuse the same paths for every stage.

## Resume after interruption

Stop the interrupted process, then rerun the same stage with the same years, output path, and state path, adding `--resume`. For example:

```powershell
.\.venv\Scripts\python.exe -m src.data_collection.tmdb_collector --start-year 1950 --end-year 1999 --resume --output datasets/tmdb_global_movies.csv --state-dir datasets/tmdb_collection
```

The CSV is reconciled at startup and is the durable source for collected TMDB IDs and `output_rows`. Checkpoint and report files are written through temporary files and atomic replacement. Successful appends trigger a checkpoint save. Duplicate rows are prevented by TMDB ID, then IMDb ID, then normalized title + release year + original language.

## Backup

Back up the CSV and its state directory together while the collector is stopped. A checkpoint from a different CSV or state path is not a safe resume pair.

```powershell
$backup = "backups/tmdb-global-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
New-Item -ItemType Directory -Force $backup
Copy-Item datasets/tmdb_global_movies.csv $backup
Copy-Item datasets/tmdb_collection $backup -Recurse
```

Before collection begins, the default paths are `datasets/tmdb_global_movies.csv` and `datasets/tmdb_collection/`; they do not overwrite `cleaned_movies.csv` or `tmdb_5000_movies.csv`.

## Small test and reports

Use separate output and state paths for a limited test:

```powershell
.\.venv\Scripts\python.exe -m src.data_collection.tmdb_collector --start-year 2024 --end-year 2024 --limit 3 --output datasets/tmdb_global_movies_test.csv --state-dir datasets/tmdb_collection_test
```

`--limit` counts newly encountered candidates sent through detail processing, including candidates later skipped for missing overviews; it does not guarantee that many CSV rows. The report's `movies_written` is the current execution's successful appends, while `output_rows` is the total number of data rows in the CSV.

Progress files are `checkpoint.json`, `collection_report.json`, `failed_requests.jsonl`, and `collector.log` under the state directory. Check the report for missing-overview skips, duplicates, failed requests, incomplete/truncated partitions, and output row count. Failed requests use retries for connection errors and 429/5xx responses, with timeouts and a configurable delay (`--delay`).
