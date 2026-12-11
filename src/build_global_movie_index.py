"""Build and validate the movie-only normalized inner-product FAISS index."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets/cleaned_global_movies.csv"
DEFAULT_EMBEDDINGS = ROOT / "models/global_movie_embeddings.npy"
DEFAULT_INDEX = ROOT / "models/global_movie_index.faiss"


def build(dataset: Path = DEFAULT_DATASET, embeddings_path: Path = DEFAULT_EMBEDDINGS,
          index_path: Path = DEFAULT_INDEX) -> None:
    if not dataset.exists() or not embeddings_path.exists():
        raise FileNotFoundError("Cleaned global movies and movie embeddings are both required.")
    frame = pd.read_csv(dataset, usecols=["movie_id", "title"])
    vectors = np.load(embeddings_path, mmap_mode="r")
    if vectors.ndim != 2 or len(vectors) != len(frame):
        raise ValueError(f"Dataset/embedding mismatch: {len(frame)} rows vs {vectors.shape}")
    if not np.isfinite(vectors).all(): raise ValueError("Movie embeddings contain invalid values.")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-3): raise ValueError("Movie vectors are not normalized for inner-product search.")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=index_path.parent, prefix=f".{index_path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        index = faiss.IndexFlatIP(vectors.shape[1])
        # Add in chunks so large catalogues do not require a second full-sized
        # in-memory copy of the embedding matrix.
        for start in range(0, len(vectors), 8192):
            end = min(start + 8192, len(vectors))
            index.add(np.ascontiguousarray(vectors[start:end], dtype=np.float32))
        if index.ntotal != len(frame): raise ValueError("FAISS vector count does not match the movie dataset.")
        faiss.write_index(index, str(temporary))
        os.replace(temporary, index_path)
    finally:
        if temporary.exists(): temporary.unlink()

    dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    embed_hash = hashlib.sha256(embeddings_path.read_bytes()).hexdigest()
    metadata = {"rows": len(frame), "dimension": int(vectors.shape[1]), "metric": "inner_product",
                "normalized": True, "dataset_sha256": dataset_hash, "embeddings_sha256": embed_hash}
    metadata_path = index_path.with_suffix(".meta.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    verified = faiss.read_index(str(index_path))
    if verified.ntotal != len(frame) or verified.d != vectors.shape[1]:
        raise ValueError("Saved FAISS index failed validation.")
    print(json.dumps({"rows": verified.ntotal, "dimension": verified.d, "metric": metadata["metric"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    build(args.dataset, args.embeddings, args.index)


if __name__ == "__main__": main()
