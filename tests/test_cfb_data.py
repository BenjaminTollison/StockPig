import ast
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cfb_data  # noqa: E402

DURING_2026 = datetime(2026, 11, 1, tzinfo=timezone.utc)
AFTER_2026 = datetime(2027, 3, 1, tzinfo=timezone.utc)
READERS = (
    "stat_processing.py",
    "predictor_core.py",
    "predictor_core_gpu.py",
    "pages/predictor_model.py",
    "pages/score_predictor_gpu.py",
    "pages/sec_ranking.py",
)


class ColumnTests(unittest.TestCase):
    def test_every_published_column_the_code_names_is_loaded(self):
        published = set(
            (ROOT / "tests/data/pbp_columns_2026.txt").read_text().splitlines()
        )
        for name in READERS:
            tree = ast.parse((ROOT / name).read_text())
            named = {
                node.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
            }
            # "status" is read from the schedule only.
            used = (named & published) - {"status"}
            self.assertEqual(used - set(cfb_data.PBP_COLUMNS), set(), name)


class CacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "cache"
        self.version = {"etag": "one", "last_modified": "Mon"}
        self.remote = mock.Mock(side_effect=lambda url: (url, dict(self.version)))
        self.fetch = mock.Mock(
            side_effect=lambda address, wanted: pl.DataFrame({"tag": [self.version["etag"]]})
        )
        for patch in (
            mock.patch.object(cfb_data, "CACHE_DIR", self.folder),
            mock.patch.object(cfb_data, "_remote_file", self.remote),
            mock.patch.object(cfb_data, "_fetch", self.fetch),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def get(self, season, now):
        path = cfb_data._season_file("pbp", season, now)
        return None if path is None else pl.read_parquet(path)["tag"][0]

    def test_finished_season_is_never_checked_again(self):
        self.get(2025, DURING_2026)
        self.version["etag"] = "two"
        self.assertEqual(self.get(2025, DURING_2026), "one")
        self.assertEqual(self.remote.call_count, 1)
        self.assertEqual(self.fetch.call_count, 1)

    def test_current_season_is_fetched_only_when_it_changes(self):
        self.get(2026, DURING_2026)
        self.get(2026, DURING_2026)
        self.assertEqual((self.remote.call_count, self.fetch.call_count), (2, 1))
        self.version["etag"] = "two"
        self.assertEqual(self.get(2026, DURING_2026), "two")
        self.assertEqual(self.fetch.call_count, 2)

    def test_copy_saved_mid_season_is_checked_once_after_the_season(self):
        self.get(2026, DURING_2026)
        self.version["etag"] = "final"
        self.assertEqual(self.get(2026, AFTER_2026), "final")
        self.get(2026, AFTER_2026)
        self.assertEqual((self.remote.call_count, self.fetch.call_count), (2, 2))

    def test_offline_uses_the_saved_copy_but_never_hides_a_first_failure(self):
        self.get(2026, DURING_2026)
        self.remote.side_effect = OSError("offline")
        with self.assertLogs(cfb_data.log, logging.WARNING):
            self.assertEqual(self.get(2026, DURING_2026), "one")
        with self.assertRaises(OSError):
            self.get(2024, DURING_2026)

    def test_failed_download_keeps_the_saved_copy_and_retries(self):
        self.get(2026, DURING_2026)
        self.version["etag"] = "two"
        good = self.fetch.side_effect
        self.fetch.side_effect = OSError("dropped")
        with self.assertLogs(cfb_data.log, logging.WARNING):
            self.assertEqual(self.get(2026, DURING_2026), "one")
        self.fetch.side_effect = good
        self.assertEqual(self.get(2026, DURING_2026), "two")
        self.assertEqual(list(self.folder.glob("*.tmp")), [])

    def test_new_column_list_replaces_even_a_finished_season(self):
        self.get(2025, DURING_2026)
        with mock.patch.object(cfb_data, "PBP_COLUMNS", ("game_id", "new")):
            self.get(2025, DURING_2026)
        self.assertEqual(self.fetch.call_count, 2)

    def test_missing_version_headers_mean_fetch_again(self):
        self.version = {"etag": None, "last_modified": None}
        self.fetch.side_effect = lambda address, wanted: pl.DataFrame({"tag": ["x"]})
        self.get(2026, DURING_2026)
        self.get(2026, DURING_2026)
        self.assertEqual(self.fetch.call_count, 2)

    def test_unpublished_season_is_skipped(self):
        self.remote.side_effect = lambda url: None if "2027" in url else (url, self.version)
        with self.assertLogs(cfb_data.log, logging.WARNING):
            frame = cfb_data.load_pbp([2026, 2027], lambda raw: raw)
        self.assertEqual(len(frame), 1)

    def test_withdrawn_file_keeps_the_saved_copy_and_says_so(self):
        self.get(2026, DURING_2026)
        self.remote.side_effect = lambda url: None
        with self.assertLogs(cfb_data.log, logging.WARNING):
            self.assertEqual(self.get(2026, DURING_2026), "one")


class MixedSeasonTests(unittest.TestCase):
    """A season with older column names must survive beside a current one."""

    CURRENT = {
        "game_id": [1, 1], "season": [2025, 2025], "week": [3, 3],
        "start.pos_team.id": [333, 8], "start.def_pos_team.id": [8, 333],
        "EPA": [0.5, -0.25], "pass": [True, False], "rush": [False, True],
        "sack": [False, False], "turnover_vec": [False, True],
    }
    # Ids only as names, EPA in lower case, game id under "id".
    OLDER = {
        "id": [2, 2], "year": [2024, 2024], "wk": [4, 4],
        "homeTeamAbbrev": ["UGA", "UGA"], "awayTeamAbbrev": ["TEX", "TEX"],
        "posteam": ["UGA", "TEX"], "defteam": ["TEX", "UGA"],
        "epa": [1.5, 2.5], "pass": [False, True], "rush": [True, False],
        "sack_vec": [False, True], "turnover": [True, False],
    }
    SCHEDULES = {
        2025: {"game_id": [1], "season": [2025], "week": [3], "home_id": [333],
               "away_id": [8], "home_points": [30], "away_points": [10]},
        2024: {"id": [2], "year": [2024], "wk": [4], "home_team_id": [61],
               "away_team_id": [251], "home_score": [21], "away_score": [20]},
    }

    def test_each_reader_keeps_every_season(self):
        import predictor_core
        import predictor_core_gpu

        with tempfile.TemporaryDirectory() as folder:
            def season_file(kind, season, now):
                path = Path(folder) / f"{kind}{season}.parquet"
                plays = self.CURRENT if season == 2025 else self.OLDER
                pl.DataFrame(plays if kind == "pbp" else self.SCHEDULES[season]).write_parquet(path)
                return path

            for core in (predictor_core, predictor_core_gpu):
                with mock.patch.object(cfb_data, "_season_file", season_file):
                    pbp, schedule = core.load_model_data.__wrapped__(2025, 2025)
                self.assertEqual(schedule.home_score.tolist(), [21, 30])
                self.assertEqual(pbp.game_id.tolist(), [2, 2, 1, 1])
                self.assertEqual(pbp.season.tolist(), [2024, 2024, 2025, 2025])
                self.assertEqual(pbp.EPA.tolist(), [1.5, 2.5, 0.5, -0.25])
                self.assertEqual(pbp.pos_team.tolist(), [61, 251, 333, 8])
                self.assertEqual(pbp.def_pos_team.tolist(), [251, 61, 8, 333])
                self.assertEqual(pbp.sack.tolist(), [False, True, False, False])
                self.assertEqual(pbp.turnover_vec.tolist(), [True, False, False, True])
                self.assertEqual(pbp.homeScore.tolist(), [21, 21, 30, 30])


if __name__ == "__main__":
    unittest.main()
