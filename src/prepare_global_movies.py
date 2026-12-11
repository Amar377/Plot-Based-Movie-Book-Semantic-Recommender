"""Clean the collected TMDB catalogue without touching legacy movie or book data."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/tmdb_global_movies.csv"
OUTPUT = ROOT / "datasets/cleaned_global_movies.csv"
REPORT = ROOT / "datasets/global_movie_quality_report.json"


def normalize(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def genres_list(value: object) -> list[str]:
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
    except (ValueError, SyntaxError, TypeError):
        parsed = [part.strip() for part in str(value).split(",")]
    if not isinstance(parsed, (list, tuple, set)):
        return []
    return list(dict.fromkeys(str(item).strip() for item in parsed if str(item).strip()))


def atomic_csv(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent,
                                         prefix=f".{output.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            frame.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def prepare(source: Path = SOURCE, output: Path = OUTPUT, report_path: Path = REPORT) -> pd.DataFrame:
    if not source.exists():
        raise FileNotFoundError(f"Collected movie CSV not found: {source}")
    raw = pd.read_csv(source, dtype={"tmdb_id": "string", "imdb_id": "string", "original_language": "string"})
    input_rows = len(raw)
    frame = raw.copy()
    for column in ("tmdb_id", "imdb_id", "title", "original_title", "description", "overview",
                   "original_language", "release_date", "release_year", "genres", "rating", "popularity",
                   "vote_average", "vote_count", "poster_path", "adult", "overview_source", "search_text"):
        if column not in frame:
            frame[column] = pd.NA
    # The old app and recommender depend on these compatible fields.
    frame["movie_id"] = frame["tmdb_id"].fillna(frame["movie_id"] if "movie_id" in frame else "")
    frame["title"] = frame["title"].fillna("").astype(str).str.strip()
    frame["original_title"] = frame["original_title"].fillna(frame["title"]).astype(str).str.strip()
    frame["description"] = frame["description"].fillna(frame["overview"]).fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    frame["original_language"] = frame["original_language"].fillna("").astype(str).str.strip()
    frame["genres"] = frame["genres"].apply(genres_list)
    date_year = pd.to_datetime(frame["release_date"], errors="coerce").dt.year
    supplied_year = pd.to_numeric(frame["release_year"], errors="coerce")
    frame["release_year"] = supplied_year.fillna(date_year).astype("Int64")
    frame["rating"] = pd.to_numeric(frame["rating"].fillna(frame["vote_average"]), errors="coerce")
    frame["popularity"] = pd.to_numeric(frame["popularity"], errors="coerce")
    frame["vote_average"] = pd.to_numeric(frame["vote_average"].fillna(frame["rating"]), errors="coerce")
    frame["vote_count"] = pd.to_numeric(frame["vote_count"], errors="coerce")
    frame["search_text"] = frame["search_text"].fillna("").astype(str).str.strip()
    derived = (frame["title"] + " " + frame["original_title"] + " " +
               frame["genres"].apply(lambda values: " ".join(values)) + " " + frame["description"]).str.replace(r"\s+", " ", regex=True).str.strip()
    frame["search_text"] = frame["search_text"].where(frame["search_text"].str.len() > 0, derived)

    usable = frame["title"].str.len().gt(0) & frame["description"].str.len().gt(0)
    frame = frame.loc[usable].copy()
    after_overview = len(frame)
    frame = frame.drop_duplicates(subset=["tmdb_id"], keep="first")
    nonempty_imdb = frame["imdb_id"].fillna("").astype(str).str.strip().ne("")
    frame = pd.concat([frame.loc[nonempty_imdb].drop_duplicates(subset=["imdb_id"], keep="first"),
                       frame.loc[~nonempty_imdb]], ignore_index=True)
    frame["_title_key"] = frame["title"].map(normalize)
    frame = frame.drop_duplicates(subset=["_title_key", "release_year", "original_language"], keep="first")
    frame.drop(columns="_title_key", inplace=True)
    frame.reset_index(drop=True, inplace=True)

    keep = ["movie_id", "tmdb_id", "imdb_id", "title", "original_title", "description", "overview",
            "original_language", "release_date", "release_year", "genres", "rating", "vote_average",
            "vote_count", "popularity", "poster_path", "adult", "overview_source", "search_text"]
    frame = frame[keep]
    atomic_csv(frame, output)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    quality = {
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": source_hash,
        "input_rows": input_rows,
        "rows_with_title_and_description_before_dedup": after_overview,
        "excluded_missing_title_or_description": input_rows - after_overview,
        "clean_rows": len(frame),
        "duplicates_removed": after_overview - len(frame),
        "duplicate_tmdb_ids_after_cleaning": int(frame["tmdb_id"].dropna().duplicated().sum()),
        "missing_description_after_cleaning": int(frame["description"].str.strip().eq("").sum()),
        "original_language_counts": {str(k): int(v) for k, v in frame["original_language"].value_counts(dropna=False).items()},
        "release_year_counts": {str(k): int(v) for k, v in frame["release_year"].value_counts(dropna=False).sort_index().items()},
        "output": str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"input_rows": input_rows, "clean_rows": len(frame), "quality_report": str(report_path)}, indent=2))
    return frame


if __name__ == "__main__":
    prepare()
