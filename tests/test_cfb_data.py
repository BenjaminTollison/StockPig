from concurrent.futures import ThreadPoolExecutor
import ast
from datetime import datetime, timezone
import email.message
import email.utils
import logging
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cfb_data  # noqa: E402
import release_files  # noqa: E402

DURING_2026 = datetime(2026, 11, 1, tzinfo=timezone.utc)
AFTER_2026 = datetime(2027, 3, 1, tzinfo=timezone.utc)
READERS = (
    "stat_processing.py",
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
            # These are read from the schedule only.
            used = (named & published) - {"status", "season_type"}
            self.assertEqual(used - set(cfb_data.PBP_COLUMNS), set(), name)


class CacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "cache"
        self.clock = 1_800_000_000.0
        self.version = {"etag": "one", "last_modified": "Mon"}
        self.remote = mock.Mock(side_effect=lambda url: (url, dict(self.version)))
        self.fetch = mock.Mock(
            side_effect=lambda address, wanted: pl.DataFrame({"tag": [self.version["etag"]]})
        )
        for patch in (
            mock.patch.object(cfb_data, "CACHE_DIR", self.folder),
            mock.patch.object(release_files, "_remote_file", self.remote),
            mock.patch.object(release_files, "_fetch", self.fetch),
            mock.patch.object(release_files, "_now", lambda: self.clock),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def get(self, season, now, later=release_files.CHECK_SECONDS):
        """Ask for a season, by default just late enough for its server to be asked again."""
        self.clock += later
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
        with self.assertLogs(release_files.log, logging.WARNING):
            self.assertEqual(self.get(2026, DURING_2026), "one")
        with self.assertRaises(OSError):
            self.get(2024, DURING_2026)

    def test_failed_download_keeps_the_saved_copy_and_retries(self):
        self.get(2026, DURING_2026)
        self.version["etag"] = "two"
        good = self.fetch.side_effect
        self.fetch.side_effect = OSError("dropped")
        with self.assertLogs(release_files.log, logging.WARNING):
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
            [frame] = cfb_data.load_pbp(
                [2026, 2027],
                pd.DataFrame({"game_id": [], "week": []}),
                lambda raw, schedule: raw,
            )
        self.assertEqual(len(frame), 1)

    def test_withdrawn_file_keeps_the_saved_copy_and_says_so(self):
        self.get(2026, DURING_2026)
        self.remote.side_effect = lambda url: None
        with self.assertLogs(release_files.log, logging.WARNING):
            self.assertEqual(self.get(2026, DURING_2026), "one")


    def test_many_page_loads_make_one_check(self):
        self.get(2026, DURING_2026)
        self.version["etag"] = "two"
        with ThreadPoolExecutor(8) as pool:
            tags = list(pool.map(lambda _: self.get(2026, DURING_2026, later=0), range(40)))
        self.assertEqual((set(tags), self.remote.call_count), ({"one"}, 1))
        self.assertEqual(self.get(2026, DURING_2026), "two")
        self.assertEqual((self.remote.call_count, self.fetch.call_count), (2, 2))

    def test_threads_that_are_due_together_check_once(self):
        self.get(2026, DURING_2026)
        self.clock += release_files.CHECK_SECONDS
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda _: self.get(2026, DURING_2026, later=0), range(40)))
        self.assertEqual((self.remote.call_count, self.fetch.call_count), (2, 1))

    def test_pages_do_not_ask_the_server_when_there_is_a_copy(self):
        self.get(2026, DURING_2026)
        self.clock += 10 * release_files.CHECK_SECONDS
        cfb_data._season_file("pbp", 2026, DURING_2026, check=False)
        self.assertEqual(self.remote.call_count, 1)
        cfb_data._season_file("pbp", 2025, DURING_2026, check=False)
        self.assertEqual(self.remote.call_count, 2)

    def refuse(self, code, **headers):
        message = email.message.Message()
        for name, value in headers.items():
            message[name.replace("_", "-")] = value
        self.remote.side_effect = urllib.error.HTTPError("https://example.invalid", code, "no", message, None)

    def checks_after(self, seconds):
        before = self.remote.call_count
        logging.disable(logging.WARNING)
        try:
            self.get(2026, DURING_2026, later=seconds)
        finally:
            logging.disable(logging.NOTSET)
        return self.remote.call_count - before

    def test_a_failed_check_is_not_retried_early(self):
        self.get(2026, DURING_2026)
        self.remote.side_effect = urllib.error.URLError("offline")
        self.assertEqual([self.checks_after(s) for s in (300, 1, 298, 1, 299, 1)], [1, 0, 0, 1, 0, 1])

    def test_refusals_wait_longer_each_time_and_success_resets_it(self):
        self.get(2026, DURING_2026)
        good = self.remote.side_effect
        for code in (403, 429, 503):
            self.refuse(code)
            self.assertEqual([self.checks_after(s) for s in (300, 299, 1, 599, 1, 1199, 1)], [1, 0, 1, 0, 1, 0, 1])
            self.remote.side_effect = good
            self.assertEqual([self.checks_after(s) for s in (2399, 1)], [0, 1])

    def test_retry_after_is_honoured(self):
        self.get(2026, DURING_2026)
        self.refuse(429, Retry_After="5000")
        self.assertEqual([self.checks_after(s) for s in (300, 4999, 1)], [1, 0, 1])
        when = datetime.fromtimestamp(self.clock + 9000, timezone.utc)
        self.refuse(503, Retry_After=email.utils.format_datetime(when, usegmt=True))
        self.assertEqual([self.checks_after(s) for s in (5000, 3998, 3)], [1, 0, 1])

    def test_a_first_download_that_failed_says_when_it_will_try_again(self):
        self.remote.side_effect = urllib.error.URLError("offline")
        for later in (0, 1):
            with self.assertRaisesRegex(OSError, "offline"):
                self.get(2026, DURING_2026, later)
        self.assertEqual(self.remote.call_count, 1)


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
        import predictor_core_gpu

        with tempfile.TemporaryDirectory() as folder:
            def season_file(kind, season, now, check=True):
                path = Path(folder) / f"{kind}{season}.parquet"
                plays = self.CURRENT if season == 2025 else self.OLDER
                pl.DataFrame(plays if kind == "pbp" else self.SCHEDULES[season]).write_parquet(path)
                return path

            with mock.patch.object(cfb_data, "_season_file", season_file):
                core = predictor_core_gpu
                schedule = cfb_data.load_schedule([2024, 2025], core.normalize_schedule)
                pbp = pd.concat(cfb_data.load_pbp([2024, 2025], schedule, core.normalize_pbp_for_stats))
                self.assertEqual(schedule.home_score.tolist(), [21, 30])
                self.assertEqual(pbp.game_id.tolist(), [2, 2, 1, 1])
                self.assertEqual(pbp.season.tolist(), [2024, 2024, 2025, 2025])
                self.assertEqual(pbp.EPA.tolist(), [1.5, 2.5, 0.5, -0.25])
                self.assertEqual(pbp.pos_team.tolist(), [61, 251, 333, 8])
                self.assertEqual(pbp.def_pos_team.tolist(), [251, 61, 8, 333])
                self.assertEqual(pbp.sack.tolist(), [False, True, False, False])
                self.assertEqual(pbp.turnover_vec.tolist(), [True, False, False, True])
                self.assertEqual(pbp.homeScore.tolist(), [21, 21, 30, 30])


class PostseasonTests(unittest.TestCase):
    # A 15-week season; the division III playoff game is already in its real week.
    RAW = {
        "game_id": [1, 2, 3, 4, 5, 6],
        "season": [2025] * 6,
        "week": [1, 13, 15, 13, 1, 1],
        "season_type": ["regular", "regular", "regular", "postseason", "postseason", "postseason"],
        "start_date": [
            "2025-08-30T16:00Z", "2025-11-22T17:00Z", "2025-12-06T17:00Z",
            "2025-11-22T18:00Z", "2025-12-13T17:00Z", "2026-01-01T17:00Z",
        ],
    }

    def test_bowls_follow_the_regular_season(self):
        placed = cfb_data.place_postseason(pd.DataFrame(self.RAW))
        self.assertEqual(placed.week.tolist(), [1, 13, 15, 13, 16, 18])

    def test_numeric_season_type_and_older_names(self):
        raw = pd.DataFrame(self.RAW).rename(columns={"week": "wk", "start_date": "date"})
        raw["season_type_id"] = raw.pop("season_type").map({"regular": 2, "postseason": 3})
        self.assertEqual(cfb_data.place_postseason(raw).wk.tolist(), [1, 13, 15, 13, 16, 18])

    def test_missing_season_type_id_does_not_hide_the_others(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "schedule.parquet"
            pl.DataFrame({
                "week": [1, 15, 1, 1, 1],
                "date": ["2026-08-01", "2026-12-01", "2026-12-12", "2026-12-19", "2026-12-20"],
                "season_type_id": [2, 2, 3, 3, None],
            }).write_parquet(path)
            with mock.patch.object(cfb_data, "_season_file", lambda *_: path):
                placed = cfb_data.load_schedule([2026], lambda raw: raw)
        self.assertEqual(placed.week.tolist(), [1, 15, 16, 17, 1])

    def test_schedule_without_season_type_is_left_alone(self):
        raw = pd.DataFrame(self.RAW).drop(columns="season_type")
        self.assertEqual(cfb_data.place_postseason(raw).week.tolist(), self.RAW["week"])

    def test_plays_take_the_corrected_week(self):
        schedule = pd.DataFrame({"game_id": [2, 5], "week": [13, 16]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plays.parquet"
            pl.DataFrame({"id": [2, 5, 9], "wk": [13, 1, 4]}).write_parquet(path)
            with mock.patch.object(cfb_data, "_season_file", lambda *_: path):
                [plays] = cfb_data.load_pbp([2025], schedule, lambda raw, _: raw)
        self.assertEqual(plays.wk.tolist(), [13, 16, 4])


if __name__ == "__main__":
    unittest.main()
