"""Small mocked regression tests for collector resume and partition state."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_collection import tmdb_collector as module


PARTITION = ("2024-01", "2024-01-01", "2024-01-31")


class CollectorResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.session_patch = patch.object(module, "make_session", return_value=object())
        self.session_patch.start()
        self.addCleanup(self.session_patch.stop)
        self.real_month_ranges = module.month_ranges
        self.month_patch = patch.object(module, "month_ranges", return_value=[PARTITION])
        self.month_patch.start()
        self.addCleanup(self.month_patch.stop)
        self.collectors = []
        self.addCleanup(self.close_loggers)

    def close_loggers(self):
        for collector in self.collectors:
            for handler in collector.logger.handlers[:]:
                handler.close()
                collector.logger.removeHandler(handler)

    def collector(self):
        result = module.Collector(self.root / "movies.csv", self.root / "state", delay=0)
        self.collectors.append(result)
        result.languages = lambda: ["en"]
        return result

    @staticmethod
    def movie(movie_id, title="Sample", overview="An English plot.", lang="en", release="2024-01-02"):
        return {"id": movie_id, "title": title, "original_title": title,
                "overview": overview, "original_language": lang, "release_date": release}

    def test_existing_ids_skip_detail_and_new_ids_enter_skip_set(self):
        collector = self.collector()
        old = self.movie(1)
        collector.write({"tmdb_id": "1", "imdb_id": "", "title": "Sample", "release_year": 2024,
                         "original_language": "en", **{key: "" for key in module.FIELDS if key not in
                         {"tmdb_id", "imdb_id", "title", "release_year", "original_language"}}})
        collector.discover = lambda *_args: [old, self.movie(2, "New")]
        details = []
        collector.details = lambda item: (details.append(item["id"]) or {
            "tmdb_id": str(item["id"]), "imdb_id": "", "title": item["title"],
            "release_year": 2024, "original_language": "en"})
        collector.run(2024, 2024, limit=1)
        self.assertEqual(details, [2])
        self.assertIn("2", collector.ids)

    def test_truncated_partition_is_reported_truncated_and_retried(self):
        collector = self.collector()
        calls = []
        def truncated(*_args):
            calls.append(True)
            collector.report["truncated_partitions"].append(
                {"start": "2024-01-01", "end": "2024-01-31", "language": "en", "pages": 501})
            return []
        collector.discover = truncated
        report = collector.run(2024, 2024)
        self.assertEqual(report["partitions"]["2024-01"], "truncated")
        saved = json.loads(collector.checkpoint.read_text(encoding="utf-8"))
        self.assertEqual(saved["report"], json.loads(collector.report_file.read_text(encoding="utf-8")))
        self.assertTrue(saved["report"]["truncated_partitions"])

        resumed = self.collector()
        resumed.discover = lambda *_args: (calls.append(True) or [])
        resumed.run(2024, 2024, resume=True)
        self.assertEqual(len(calls), 2)

    def test_completed_partition_is_skipped_when_resuming(self):
        collector = self.collector()
        collector.discover = lambda *_args: []
        collector.run(2024, 2024)
        resumed = self.collector()
        resumed.discover = lambda *_args: self.fail("completed partition was recollected")
        resumed.run(2024, 2024, resume=True)

    def test_failed_partition_is_retryable(self):
        collector = self.collector()
        collector.discover = lambda *_args: (_ for _ in ()).throw(RuntimeError("simulated processing error"))
        with self.assertRaises(RuntimeError):
            collector.run(2024, 2024)
        self.assertEqual(collector.report["partitions"]["2024-01"], "failed")
        resumed = self.collector()
        resumed.discover = lambda *_args: []
        resumed.run(2024, 2024, resume=True)
        self.assertEqual(resumed.report["partitions"]["2024-01"], "complete")

    def test_deduplication_and_distinct_remakes(self):
        collector = self.collector()
        def row(tmdb, imdb="", title="A Film", year=2000, language="te"):
            return {"tmdb_id": str(tmdb), "imdb_id": imdb, "movie_id": str(tmdb), "title": title,
                    "release_year": year, "original_language": language}
        self.assertTrue(collector.write(row(10)))
        self.assertFalse(collector.write(row(10)))                 # TMDB ID
        self.assertTrue(collector.write(row(11, "tt123", "Another")))
        self.assertFalse(collector.write(row(12, "tt123", "Different")))  # IMDb ID
        self.assertFalse(collector.write(row(13, title="A-Film")))  # normalized fallback
        self.assertTrue(collector.write(row(14, title="A Film", year=2001)))  # remake
        self.assertTrue(collector.write(row(15, title="A Film", language="ta")))  # adaptation
        with (self.root / "movies.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)

    def test_output_rows_tracks_csv_and_movies_written_is_run_scoped(self):
        collector = self.collector()
        collector.discover = lambda *_args: [self.movie(20, "First")]
        collector.details = lambda item: {"tmdb_id": str(item["id"]), "imdb_id": "", "title": item["title"],
                                          "release_year": 2024, "original_language": "en"}
        first = collector.run(2024, 2024, limit=1)
        self.assertEqual((first["movies_written"], first["output_rows"]), (1, 1))
        saved = json.loads(collector.checkpoint.read_text(encoding="utf-8"))["report"]
        self.assertEqual(saved["output_rows"], 1)

        resumed = self.collector()
        resumed.discover = lambda *_args: [self.movie(21, "Second")]
        resumed.details = lambda item: {"tmdb_id": str(item["id"]), "imdb_id": "", "title": item["title"],
                                        "release_year": 2024, "original_language": "en"}
        report = resumed.run(2024, 2024, resume=True)
        self.assertEqual(report["movies_written"], 1)  # This execution only.
        self.assertEqual(report["output_rows"], 2)     # Whole output CSV.

    def test_resume_reconciles_csv_after_append_checkpoint_gap(self):
        collector = self.collector()
        row = {"tmdb_id": "30", "imdb_id": "", "title": "Durable", "release_year": 2024,
               "original_language": "xx"}
        collector.report["partitions"]["2024-01"] = "partial"
        self.assertTrue(collector.write(row))
        # Simulate the process appending the row, then dying before its counters
        # reach durable checkpoint state.
        collector.report["output_rows"] = 0
        collector.report["movies_written"] = 0
        collector.save_state("2024-01")

        resumed = self.collector()
        self.assertEqual(resumed.report["output_rows"], 1)
        resumed.discover = lambda *_args: [self.movie(30, "Durable", lang="xx")]
        resumed.details = lambda *_args: self.fail("saved TMDB ID should not request details")
        report = resumed.run(2024, 2024, resume=True)
        self.assertEqual(report["output_rows"], 1)
        with (self.root / "movies.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_unknown_language_partition_is_preserved_and_overlaps_deduplicated(self):
        collector = self.collector()
        self.month_patch.stop()
        self.month_patch = patch.object(module, "month_ranges", return_value=[("2024-01", "2024-01-01", "2024-01-01")])
        self.month_patch.start()
        # Force the dense single-day branch. The API's language config only
        # lists en; xx must still be queried explicitly.
        collector._date_halves = lambda *_args: []
        calls = []
        def fake_get(path, params):
            calls.append((path, params.copy()))
            if path.startswith("/movie/"):
                return {"imdb_id": "", "genres": []}
            code = params.get("with_original_language")
            if not code:
                return {"total_pages": 501, "results": []}
            if code == "en":
                return {"total_pages": 1, "results": [self.movie(40, "Shared", lang="en")]}
            if code == "xx":
                return {"total_pages": 1, "results": [self.movie(40, "Shared", lang="en"),
                                                        self.movie(41, "Unknown", lang="xx")]}
            self.fail(f"unexpected language partition: {code}")
        collector.get = fake_get
        collector.lang_codes = ["en"]
        report = collector.run(2024, 2024)
        self.assertIn(("/discover/movie", "xx"), [(path, params.get("with_original_language")) for path, params in calls])
        with (self.root / "movies.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["tmdb_id"] for row in rows], ["40", "41"])
        self.assertEqual(rows[1]["original_language"], "xx")
        self.assertEqual(report["output_rows"], 2)

    def test_no_duplicate_records_when_language_partitions_overlap(self):
        collector = self.collector()
        self.month_patch.stop()
        self.month_patch = patch.object(module, "month_ranges", return_value=[("2024-01", "2024-01-01", "2024-01-01")])
        self.month_patch.start()
        collector._date_halves = lambda *_args: []
        def fake_get(path, params):
            code = params.get("with_original_language")
            if not code:
                return {"total_pages": 501, "results": []}
            shared = self.movie(50, "Shared", lang="en")
            if code == "en": return {"total_pages": 1, "results": [shared]}
            if code == "xx": return {"total_pages": 1, "results": [shared]}
            return {"total_pages": 0, "results": []}
        collector.get = fake_get
        collector.details = lambda item: {"tmdb_id": str(item["id"]), "imdb_id": "", "title": item["title"],
                                          "release_year": 2024, "original_language": item["original_language"]}
        report = collector.run(2024, 2024)
        self.assertEqual(report["movies_written"], 1)
        with (self.root / "movies.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def use_real_month_ranges(self):
        self.month_patch.stop()
        self.month_patch = patch.object(module, "month_ranges", self.real_month_ranges)
        self.month_patch.start()

    def test_later_stage_does_not_hide_earlier_failed_partition(self):
        self.use_real_month_ranges()
        first = self.collector()
        def fail_january(_start, _end, *_args):
            if _start == "2024-01-01":
                raise RuntimeError("simulated earlier-stage failure")
            return []
        first.discover = fail_january
        with self.assertRaises(RuntimeError):
            first.run(2024, 2024)
        self.assertEqual(first.report["status"], "failed")

        later = self.collector()
        later.discover = lambda *_args: []
        report = later.run(2025, 2025, resume=True)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["incomplete_partitions"]["2024-01"], "failed")

    def test_later_stage_does_not_hide_earlier_truncated_partition(self):
        self.use_real_month_ranges()
        first = self.collector()
        def truncate_january(start, end, *_args):
            if start == "2024-01-01":
                first.report["truncated_partitions"].append(
                    {"start": start, "end": end, "language": "xx", "pages": 501})
            return []
        first.discover = truncate_january
        first_report = first.run(2024, 2024)
        self.assertEqual(first_report["status"], "complete_with_truncation")

        later = self.collector()
        later.discover = lambda *_args: []
        report = later.run(2025, 2025, resume=True)
        self.assertEqual(report["status"], "complete_with_truncation")
        self.assertEqual(report["incomplete_partitions"]["2024-01"], "truncated")
        self.assertEqual(len(report["truncated_partitions"]), 1)

    def test_atomic_state_replacement_failure_preserves_existing_files(self):
        for name, old_text in (("checkpoint.json", "old checkpoint"),
                               ("collection_report.json", "old report")):
            with self.subTest(name=name):
                target = self.root / name
                target.write_text(old_text, encoding="utf-8")
                with patch.object(module.os, "replace", side_effect=OSError("simulated replace failure")):
                    with self.assertRaises(OSError):
                        module.Collector._write_json_atomic(target, {"new": "state"})
                self.assertEqual(target.read_text(encoding="utf-8"), old_text)
                self.assertEqual(list(self.root.glob(f".{name}.*.tmp")), [])

    def test_atomic_state_replacement_retries_transient_permission_lock(self):
        target = self.root / "checkpoint.json"
        target.write_text("old", encoding="utf-8")
        replace = module.os.replace
        attempts = []
        def transient(source, destination):
            attempts.append(True)
            if len(attempts) < 3:
                raise PermissionError("simulated transient file lock")
            replace(source, destination)
        with patch.object(module.os, "replace", side_effect=transient):
            module.Collector._write_json_atomic(target, {"saved": True})
        self.assertEqual(len(attempts), 3)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"saved": True})

    def test_partial_partition_is_retried_and_completed_months_are_skipped(self):
        collector = self.collector()
        collector.discover = lambda *_args: [self.movie(80, "Limited")]
        collector.details = lambda item: {"tmdb_id": str(item["id"]), "imdb_id": "", "title": item["title"],
                                          "release_year": 2024, "original_language": "en"}
        collector.run(2024, 2024, limit=1)
        self.assertEqual(collector.report["partitions"]["2024-01"], "partial")

        resumed = self.collector()
        calls = []
        resumed.discover = lambda *_args: (calls.append(True) or [self.movie(80, "Limited")])
        resumed.run(2024, 2024, resume=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(resumed.report["partitions"]["2024-01"], "complete")

        complete_resume = self.collector()
        complete_resume.discover = lambda *_args: self.fail("completed month was recollected")
        complete_resume.run(2024, 2024, resume=True)


if __name__ == "__main__":
    unittest.main()
