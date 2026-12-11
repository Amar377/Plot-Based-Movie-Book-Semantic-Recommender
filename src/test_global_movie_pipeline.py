"""Temporary-file tests for the isolated global movie build pipeline."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import build_global_movie_index, generate_global_movie_embeddings, prepare_global_movies


class FakeSentenceTransformer:
    instances = []

    def __init__(self, _name):
        self.calls = []
        self.instances.append(self)

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **_kwargs):
        self.calls.append(list(texts))
        return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))


class GlobalMoviePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        FakeSentenceTransformer.instances.clear()

    def test_cleaning_deduplicates_by_identity_and_keeps_remakes(self):
        source = self.root / "raw.csv"
        output = self.root / "cleaned.csv"
        report = self.root / "quality.json"
        rows = [
            {"tmdb_id": "1", "imdb_id": "tt1", "title": "Film", "original_title": "Pelicula",
             "description": "A plot.", "original_language": "es", "release_date": "2000-01-01",
             "release_year": 2000, "genres": '["Drama"]'},
            {"tmdb_id": "1", "imdb_id": "tt1", "title": "Film", "description": "Duplicate.",
             "original_language": "es", "release_date": "2000-01-01", "release_year": 2000},
            {"tmdb_id": "2", "imdb_id": "tt1", "title": "Different title", "description": "Same IMDb.",
             "original_language": "es", "release_date": "2001-01-01", "release_year": 2001},
            {"tmdb_id": "3", "imdb_id": "", "title": "Film!", "description": "Fallback duplicate.",
             "original_language": "es", "release_date": "2000-02-01", "release_year": 2000},
            {"tmdb_id": "4", "imdb_id": "tt4", "title": "Film", "description": "Remake plot.",
             "original_language": "es", "release_date": "2020-01-01", "release_year": 2020},
            {"tmdb_id": "5", "imdb_id": "tt5", "title": "Film", "description": "Adaptation plot.",
             "original_language": "hi", "release_date": "2000-01-01", "release_year": 2000},
            {"tmdb_id": "6", "imdb_id": "tt6", "title": "No overview", "description": "",
             "original_language": "en", "release_date": "2020-01-01", "release_year": 2020},
        ]
        pd.DataFrame(rows).to_csv(source, index=False)
        cleaned = prepare_global_movies.prepare(source, output, report)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(set(cleaned["tmdb_id"].astype(str)), {"1", "4", "5"})
        self.assertEqual(cleaned.loc[cleaned.tmdb_id.astype(str) == "1", "original_language"].iloc[0], "es")
        self.assertTrue((cleaned["description"].str.len() > 0).all())
        self.assertEqual(json.loads(report.read_text())['excluded_missing_title_or_description'], 1)

    def test_embeddings_resume_and_skip_when_source_is_unchanged(self):
        source = self.root / "cleaned.csv"
        output = self.root / "movie_vectors.npy"
        pd.DataFrame([{"title": f"Film {i}", "original_title": f"Original {i}",
                       "description": f"Story {i}", "genres": "['Drama']"} for i in range(3)]).to_csv(source, index=False)
        with patch.object(generate_global_movie_embeddings, "SentenceTransformer", FakeSentenceTransformer):
            generate_global_movie_embeddings.generate(source, output, batch_size=2)
            model = FakeSentenceTransformer.instances[-1]
            self.assertEqual([len(batch) for batch in model.calls], [2, 1])
            vectors = np.load(output)
            self.assertEqual(vectors.shape, (3, 3))
            self.assertTrue(np.isfinite(vectors).all())
            generate_global_movie_embeddings.generate(source, output, batch_size=2)
            self.assertEqual(len(FakeSentenceTransformer.instances), 1)

    def test_faiss_index_rows_match_movie_dataset(self):
        dataset = self.root / "cleaned.csv"
        vector_file = self.root / "movie_vectors.npy"
        index_file = self.root / "movie_index.faiss"
        pd.DataFrame({"movie_id": [1, 2, 3], "title": ["A", "B", "C"]}).to_csv(dataset, index=False)
        np.save(vector_file, np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32))
        build_global_movie_index.build(dataset, vector_file, index_file)
        index = build_global_movie_index.faiss.read_index(str(index_file))
        self.assertEqual((index.ntotal, index.d), (3, 3))


if __name__ == "__main__":
    unittest.main()
