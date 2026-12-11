"""Generate resumable SBERT vectors for cleaned global movies only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "datasets/cleaned_global_movies.csv"
DEFAULT_OUTPUT = ROOT / "models/global_movie_embeddings.npy"
MODEL_NAME = "all-MiniLM-L6-v2"


def text_for(row: pd.Series) -> str:
    genres = row.get("genres", "")
    if isinstance(genres, str):
        try:
            import ast
            parsed = ast.literal_eval(genres)
            genres = " ".join(map(str, parsed)) if isinstance(parsed, (list, tuple)) else genres
        except (ValueError, SyntaxError):
            pass
    parts = [row.get("title", ""), row.get("original_title", ""), genres, row.get("description", "")]
    return " ".join(str(value).strip() for value in parts if pd.notna(value) and str(value).strip())


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False,
                                         prefix=f".{path.name}.", suffix=".tmp") as stream:
            temp = Path(stream.name)
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp and temp.exists(): temp.unlink()


def generate(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT, batch_size: int = 64) -> Path:
    if not source.exists(): raise FileNotFoundError(f"Clean global movie dataset not found: {source}")
    frame = pd.read_csv(source)
    if frame.empty: raise ValueError("Clean global movie dataset has no rows.")
    texts = [text_for(row) for _, row in frame.iterrows()]
    if any(not value for value in texts): raise ValueError("Every embedded row must have nonempty semantic text.")
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix(".meta.json")
    checkpoint = output.with_suffix(".checkpoint.json")
    partial = output.with_suffix(".partial.npy")

    if output.exists() and manifest.exists():
        try:
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            vectors = np.load(output, mmap_mode="r")
            if saved.get("source_sha256") == fingerprint and saved.get("row_count") == len(frame) and len(vectors) == len(frame):
                print(f"Embeddings already current: {len(frame)} rows, dimension {vectors.shape[1]}")
                return output
        except (ValueError, OSError, KeyError):
            pass

    model = SentenceTransformer(MODEL_NAME)
    dimension = int(model.get_sentence_embedding_dimension())
    done = 0
    if partial.exists() and checkpoint.exists():
        try:
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            if state.get("source_sha256") == fingerprint and state.get("row_count") == len(frame) and state.get("dimension") == dimension:
                done = min(int(state.get("completed_rows", 0)), len(frame))
            else:
                done = 0
        except (ValueError, OSError, TypeError):
            done = 0
    if done == 0:
        vectors = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(frame), dimension))
    else:
        vectors = np.lib.format.open_memmap(partial, mode="r+", dtype=np.float32, shape=(len(frame), dimension))
    for start in range(done, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch = model.encode(texts[start:end], batch_size=batch_size, show_progress_bar=False,
                             convert_to_numpy=True, normalize_embeddings=True)
        batch = np.asarray(batch, dtype=np.float32)
        if batch.shape != (end - start, dimension) or not np.isfinite(batch).all():
            raise ValueError(f"Invalid embedding batch at rows {start}:{end}: {batch.shape}")
        vectors[start:end] = batch
        vectors.flush()
        atomic_json(checkpoint, {"source_sha256": fingerprint, "row_count": len(frame), "dimension": dimension,
                                 "completed_rows": end, "model": MODEL_NAME})
        print(f"Embedded {end:,}/{len(frame):,} movies")
    del vectors
    os.replace(partial, output)
    final_vectors = np.load(output, mmap_mode="r")
    metadata = {"source_sha256": fingerprint, "row_count": len(frame), "dimension": dimension,
                "model": MODEL_NAME, "normalized": True}
    atomic_json(manifest, metadata)
    if checkpoint.exists(): checkpoint.unlink()
    print(f"Saved {len(final_vectors):,} movie vectors with dimension {dimension}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1: parser.error("--batch-size must be positive")
    generate(args.source, args.output, args.batch_size)


if __name__ == "__main__": main()
