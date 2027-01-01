"""Training happens only on request, and a saved model is only used where it is honest to."""

import io
import gc
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import cfb_data  # noqa: E402
import college_report  # noqa: E402
import espn_polls  # noqa: E402
import held_out  # noqa: E402
import nfl_data  # noqa: E402
import nfl_model  # noqa: E402
import nfl_report  # noqa: E402
import pickem  # noqa: E402
import predictor_core_gpu  # noqa: E402
import rating_data  # noqa: E402
import rankings  # noqa: E402
import release_files  # noqa: E402
import training  # noqa: E402
from training import CollegeTraining, NflTraining  # noqa: E402


class Folders(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for module, name in ((training, "SETTINGS_DIR"), (training, "MODELS_DIR"), (pickem, "SETTINGS_DIR")):
            self.patch(module, name, self.folder / name.lower())
        # Nothing here may ask ESPN.
        self.patch(espn_polls, "FOLDER", self.folder / "espn")
        self.patch(espn_polls, "refresh", mock.Mock())
        # A small forest: these tests are about when training happens, not how well it predicts.
        self.patch(nfl_model, "TREES", 4)
        self.patch(predictor_core_gpu, "TREES", 4)

    def patch(self, target, name, value):
        patch = mock.patch.object(target, name, value)
        patch.start()
        self.addCleanup(patch.stop)
        return value


class SavedModelTests(Folders):
    RESULTS = {"g1": "2025 20-10", "g2": "2026 14-17"}

    def save(self, season, week, settings=NflTraining(), model="model", **facts):
        return training.save_model(
            "nfl", season, week, settings, model,
            **{"seconds": 0.1, "rows": 2, "through": "x", "accuracy": {}, "results": self.RESULTS, **facts},
        )

    def find(self, season, week, settings=NflTraining(), ahead=frozenset()):
        return training.find_model("nfl", season, week, settings, ahead)

    def test_a_model_that_has_seen_a_weeks_results_is_refused(self):
        self.save(2026, 10)
        self.assertIsNone(self.find(2026, 9))
        self.assertIsNone(self.find(2025, 18))
        for season, week in ((2026, 10), (2026, 11), (2027, 1)):
            self.assertIsNotNone(self.find(season, week))

    def test_a_model_that_learned_a_game_since_moved_to_a_later_week_is_refused(self):
        safe = self.save(2026, 4, results={"g1": "2025 20-10"})
        self.save(2026, 10)
        moved = training.games_from(
            pd.DataFrame({"game_id": ["g1", "g2", "g3"], "season": [2025, 2026, 2026], "week": [3, 10, 12]}), 2026, 10
        )
        self.assertEqual(moved, {"g2", "g3"})
        self.assertEqual(self.find(2026, 10, ahead=moved), safe)

    def test_the_latest_trained_week_wins_then_todays_settings_then_the_newest(self):
        early = self.save(2026, 5)
        plain = self.save(2026, 9)
        other = self.save(2026, 9, NflTraining(history_games=10))
        self.save(2026, 7)
        self.assertEqual(self.find(2026, 6), early)
        self.assertEqual(self.find(2026, 12), plain)
        self.assertEqual(self.find(2026, 12, NflTraining(history_games=10)), other)
        self.assertEqual(self.find(2026, 12, NflTraining(history_games=30)), other)
        self.assertEqual(self.find(2026, 12), plain)
        self.assertEqual(self.save(2026, 9), self.find(2026, 12))

    def test_models_survive_a_restart_and_unusable_files_are_ignored(self):
        record = self.save(2026, 5, model={"weights": [1, 2]})
        self.assertEqual(training.load_model("nfl", self.find(2026, 5)), {"weights": [1, 2]})
        folder = training.MODELS_DIR / "nfl"
        (folder / "broken.json").write_text("{")
        with mock.patch.dict(training.MODEL_VERSION, {"college": 99}):
            self.assertEqual(self.find(2026, 5), record)
        with mock.patch.dict(training.MODEL_VERSION, {"nfl": 99}):
            self.assertIsNone(self.find(2026, 5))
        with self.assertLogs(training.log):
            self.assertEqual(self.find(2026, 5), record)
        (folder / f"{record.name}.joblib").unlink()
        with self.assertLogs(training.log):
            self.assertIsNone(self.find(2026, 5))

    def test_only_the_newest_models_are_kept(self):
        records = [self.save(2026, 1 + i % 18) for i in range(training.KEEP + 3)]
        self.assertEqual(training._records("nfl"), records[:2:-1])
        self.assertEqual(len(list((training.MODELS_DIR / "nfl").iterdir())), 2 * training.KEEP)

    def test_says_what_changed_since_training(self):
        record = self.save(2026, 5)
        self.assertEqual(training.out_of_date("nfl", record, NflTraining(), self.RESULTS), [])
        said = " ".join(training.out_of_date(
            "nfl", record, NflTraining(history_games=9), {"g1": "2025 20-13", "g2": "2026 14-17", "g3": "2026 3-0", "old": "2019 1-0"}
        ))
        self.assertIn("New results since you trained: 1 game.", said)
        self.assertIn("Corrected scores since you trained: 1 game.", said)
        self.assertIn("Settings changed since you trained: this report still uses 24 games back", said)
        self.assertEqual(
            training.out_of_date("nfl", record, NflTraining(), {"g1": "2025 20-10"}),
            ["Results withdrawn since you trained: 1 game the model learned from."],
        )
        # A season this report didn't load isn't withdrawn.
        self.assertEqual(training.out_of_date("nfl", record, NflTraining(), {"g2": "2026 14-17"}), [])

    def test_settings_are_per_league_and_damaged_ones_fall_back(self):
        training.save_settings("nfl", NflTraining(12, 4.5, 2))
        self.assertEqual(training.load_settings("nfl"), NflTraining(12, 4.5, 2))
        self.assertEqual(training.load_settings("college"), CollegeTraining(8, 2024))
        (training.SETTINGS_DIR / "training_nfl.json").write_text('{"history_games": 999}')
        with self.assertLogs(training.log):
            self.assertEqual(training.load_settings("nfl"), NflTraining(24, 6.0, 3))


def saved_data(module, seasons) -> bool:
    return all(path.exists() for path in module.files(seasons))


@unittest.skipUnless(
    saved_data(nfl_data, range(2020, 2027)) and saved_data(cfb_data, range(2023, 2027)),
    "uses the published files already on this computer",
)
class PageTests(Folders):
    """The real pages on the real data, with every server out of reach."""

    def setUp(self):
        super().setUp()
        # Links to the real files, so notes about checks don't land beside them.
        for module in (cfb_data, nfl_data):
            links = self.folder / module.__name__
            links.mkdir()
            for path in module.CACHE_DIR.glob("*.[jp][sa]*"):
                (links / path.name).symlink_to(path)
            self.patch(module, "CACHE_DIR", links)
        self.patch(release_files, "_remote_file", mock.Mock(side_effect=ConnectionError("offline in tests")))
        self.patch(cfb_data, "refresh", mock.Mock())
        self.patch(nfl_data, "refresh", mock.Mock())
        self.trained = {
            league: self.patch(report, "train", mock.Mock(side_effect=report.train))
            for league, report in (("nfl", nfl_report), ("college", college_report))
        }

    def tearDown(self):
        # Each page keeps whole seasons in its caches.
        import streamlit as st
        st.cache_data.clear()
        gc.collect()

    def open(self, page):
        import streamlit as st
        st.cache_data.clear()
        return self.ok(AppTest.from_file(str(ROOT / "pages" / f"{page}.py"), default_timeout=60).run())

    def ok(self, app):
        self.assertEqual([e.value for e in app.exception], [])
        self.assertEqual([e.value for e in app.error], [])
        return app

    def press(self, app, label):
        next(b for b in app.button if b.label == label).click()
        return self.ok(app.run())

    def fill(self, app, label, value):
        boxes = [*app.selectbox, *app.multiselect, *app.slider, *app.number_input, *app.checkbox]
        next(b for b in boxes if b.label == label).set_value(value)

    def choose(self, app, label, value):
        self.fill(app, label, value)
        return self.ok(app.run())

    def save_setting(self, app, label, value, button="Save training settings"):
        """A form sends its values only together with its button."""
        self.fill(app, label, value)
        self.press(app, button)

    def text(self, app):
        return " ".join(x.value for x in (*app.markdown, *app.warning, *app.info, *app.caption))

    def tables(self, app):
        """The ruled tables on a page, in order."""
        found = [x.proto.body for x in app.get("html") if "<table>" in x.proto.body]
        return [pd.read_html(io.StringIO(body))[0] for body in found]

    def test_nfl_trains_only_on_the_button(self):
        calls = self.trained["nfl"]
        page = self.open("nfl_scores")
        self.choose(page, "Season", 2025)
        self.choose(page, "Week", 10)
        self.assertIn("No model has been trained for Week 10, 2025", self.text(page))
        self.assertEqual(len(self.tables(page)[0]), 14)
        self.assertEqual(calls.call_count, 0)
        self.press(page, "Train")
        self.assertEqual(calls.call_count, 1)
        self.assertIn("Predicted score", self.tables(page)[0].columns)

        # Another week, both directions.
        self.choose(page, "Week", 12)
        self.assertIn("New results since you trained", self.text(page))
        self.assertIn("Team stats run through 2025 Week 11; the model learned from games through 2025 Week 9", self.text(page))
        self.choose(page, "Week", 9)
        self.assertIn("No model has been trained for Week 9", self.text(page))
        self.choose(page, "Week", 10)
        self.assertNotIn("since you trained", self.text(page))

        # Saved settings only mark it; the planner shares the model; so does a restart.
        self.save_setting(page, "Games to look back", 10)
        self.assertIn("Settings changed since you trained", self.text(page))
        planner = self.open("nfl_pickem")
        self.choose(planner, "Season", 2025)
        self.choose(planner, "Plan from", 10)
        self.choose(planner, "Goal week", 15)
        self.choose(planner, "Teams already used", ["KC", "BUF"])
        self.save_setting(planner, "Each team can be used only once all season", False, "Save settings")
        self.assertFalse(pickem.load_rules("nfl").once_only)
        self.assertEqual(calls.call_count, 1)

        self.press(page, "Train")
        self.assertEqual(calls.call_count, 2)
        self.assertNotIn("since you trained", self.text(page))
        before = next(d.value for d in page.dataframe if "Model" in d.value.columns)
        self.assertEqual(before["Model"].tolist(), ["Before", "Now"])
        self.assertTrue(before["Settings"][1].startswith("10 games back"))

    def test_new_and_corrected_nfl_results_are_labelled_not_trained_on(self):
        games = nfl_data.load_games(check=False)
        hidden = games.copy()
        week = (hidden["season"] == 2025) & (hidden["week"] == 9)
        hidden.loc[week, ["home_score", "away_score"]] = float("nan")
        shown = {"games": hidden}
        self.patch(nfl_data, "load_games", lambda check=True: shown["games"])
        page = self.open("nfl_scores")
        self.choose(page, "Season", 2025)
        self.choose(page, "Week", 10)
        self.press(page, "Train")
        self.assertNotIn("since you trained", self.text(page))
        shown["games"] = games
        page = self.open("nfl_scores")
        self.choose(page, "Season", 2025)
        self.choose(page, "Week", 10)
        self.assertIn(f"New results since you trained: {week.sum()} games.", self.text(page))
        corrected = hidden.copy()
        corrected.loc[(corrected["season"] == 2025) & (corrected["week"] == 8), "home_score"] += 1
        shown["games"] = corrected
        page = self.open("nfl_scores")
        self.choose(page, "Season", 2025)
        self.choose(page, "Week", 10)
        self.assertRegex(self.text(page), r"Corrected scores since you trained: \d+ games\.")
        self.assertEqual(self.trained["nfl"].call_count, 1)

    def test_college_trains_only_on_the_button(self):
        calls = self.trained["college"]
        page = self.open("survival_planner")
        self.choose(page, "Plan beginning with", 7)
        self.assertIn("No model has been trained for Week 7", self.text(page))
        self.assertEqual(len(self.tables(page)), 1)
        self.assertEqual(calls.call_count, 0)
        found, plan_season = [], pickem.optimize_plan
        with mock.patch.object(pickem, "optimize_plan", lambda *a, **k: found.append(plan_season(*a, **k)) or found[-1]):
            self.press(page, "Train")
        self.assertEqual(calls.call_count, 1)
        shown = f"{found[0][0]:.1%}"
        plan = next(t for t in self.tables(page) if "Cumulative Survival" in t.columns)
        self.assertEqual(plan["Cumulative Survival"].iloc[-1], shown)
        self.assertNotIn("100.0%", " ".join(plan["Win Probability"]))
        self.assertTrue(any(f"survives through Week 13 with probability {shown}" in x.proto.body for x in page.get("html")))

        self.choose(page, "Goal survival week", 12)
        self.choose(page, "SEC teams used before replay Week 7", ["Georgia"])
        self.save_setting(page, "Games to look back", 6)
        self.assertIn("Settings changed since you trained", self.text(page))
        self.choose(page, "Plan beginning with", 6)
        self.assertIn("No model has been trained for Week 6", self.text(page))
        page = self.open("pickem_optimizer")
        self.assertRegex(self.text(page), "New results since you trained|Press \\*\\*Train")
        self.open("predictor_model")
        self.open("sec_ranking")
        self.assertEqual(calls.call_count, 1)


    def test_a_moved_game_stops_the_model_everywhere(self):
        """A game's score was learned, then the schedule put the game into the week being predicted."""
        games = nfl_data.load_games(check=False)
        settings = NflTraining()
        plays = nfl_report.load_plays(2026, settings)
        safe = nfl_report.train(games, plays, 2026, 5, settings)
        seen = nfl_report.train(games, plays, 2026, 7, settings)
        moved = games.copy()
        moved.loc[moved.index[(moved["season"] == 2026) & (moved["week"] == 6)][0], "week"] = 7
        with self.assertRaisesRegex(ValueError, "already seen"):
            nfl_report.make(moved, plays, 2026, 7, settings, seen)
        self.patch(nfl_data, "load_games", lambda check=True: moved)
        found = training.find_model("nfl", 2026, 7, settings, training.games_from(moved, 2026, 7))
        self.assertEqual(found.trained_at, safe.trained_at)
        with self.assertRaisesRegex(ValueError, "already seen"):
            nfl_report.rank(moved, plays, 2026, 7, seen)
        page = self.open("nfl_scores")
        self.choose(page, "Week", 7)
        self.assertIn("through 2026 Week 4", self.text(page))

        college = CollegeTraining()
        data = predictor_core_gpu.load_college_data(2024, 2026, check=False)
        record = college_report.train(data, 2026, 7, college)
        load = predictor_core_gpu.load_schedule

        def with_move(seasons, normalize, check=True):
            schedule = load(seasons, normalize, check)
            schedule.loc[schedule["game_id"] == 401856716, "week"] = 7
            return schedule

        data.schedule.loc[data.schedule["game_id"] == 401856716, "week"] = 7
        with self.assertRaisesRegex(ValueError, "already seen"):
            college_report.make(data, 2026, 7, college, record)
        self.patch(predictor_core_gpu, "load_schedule", with_move)
        with self.assertRaisesRegex(ValueError, "already seen"):
            college_report.rank(data, 2026, 7, record)

    def test_rankings_use_the_trained_model_and_never_train(self):
        nfl, college = self.open("nfl_ranking"), self.open("sec_ranking")
        self.choose(college, "Entering", 7)
        for page in (nfl, college):
            self.assertIn("No model has been trained for", self.text(page))
            self.assertEqual(self.tables(page), [])
        self.assertEqual([mocked.call_count for mocked in self.trained.values()], [0, 0])

        settings = NflTraining(history_games=12)
        nfl_report.train(nfl_data.load_games(check=False), nfl_report.load_plays(2026, settings), 2026, 6, settings)
        data = predictor_core_gpu.load_college_data(2024, 2026, check=False)
        college_report.train(data, 2026, 7, CollegeTraining())
        self.choose(nfl, "Entering", 7)
        self.assertIn("The training settings have changed", self.text(nfl))
        # The model has seen Week 5's results, so it can't rank the teams entering Week 5.
        self.assertEqual(len(self.tables(nfl)[0]), 32)
        self.choose(nfl, "Sort by", "Biggest disagreement")
        moved = self.tables(nfl)[0]["Difference"].str.extract(r"(\d+)")[0].fillna(0).astype(int)
        self.assertTrue(moved.is_monotonic_decreasing)
        self.choose(nfl, "Entering", 5)
        self.assertIn("No model has been trained for Week 5", self.text(nfl))

        self.choose(college, "Entering", 8)
        self.choose(college, "Entering", 7)
        table = self.tables(college)[0]
        self.assertEqual((len(table), sorted(table["Model rank"])[0]), (16, 1))
        self.assertNotIn("training settings have changed", self.text(college))
        self.assertIn("There is no AP poll on file", self.text(college))
        # Any conference, and everyone. The choice stays for the next visit, and nothing is trained.
        self.choose(college, "Teams", "Big Ten")
        ten = self.tables(college)
        self.assertEqual(len(ten[0]), 18)
        self.assertIn("Big Ten record", ten[0].columns)
        self.assertRegex(self.text(college), r"In \d+ tested games of Big Ten teams, a team's score was off by \d+\.\d points")
        self.choose(college, "Teams", rankings.ALL)
        everyone = self.tables(college)[0]
        self.assertEqual((len(everyone), sorted(everyone["Model rank"])[0]), (138, 1))
        self.assertTrue(set(table["Team"]) < set(everyone["Team"]))
        college.text_input[0].set_value("big ten")
        found = self.tables(self.ok(college.run()))[0]
        self.assertEqual(sorted(found["Team"]), sorted(ten[0]["Team"]))
        # A poll from before the SEC's first game of the week, but after another conference's, and from before both.
        ours = sorted(data.schedule.query("season == 2026 and week == 7 and (home_fbs or away_fbs)")["start_date"])[0].to_pydatetime()
        late, early = (espn_polls.Poll("AP Top 25", ours + pd.Timedelta(minutes=minutes), {333: 1, 194: 3, 2: 4}) for minutes in (1, -1))
        self.patch(espn_polls, "refresh", mock.Mock())
        self.patch(espn_polls, "load", lambda season, week, kickoff: {"ap": poll for poll in [self.poll] if poll.date < kickoff})
        self.poll = late
        college = self.ok(college.run())
        self.assertIn("There is no AP poll on file", self.text(college))
        self.poll = early
        college.text_input[0].set_value("")
        college = self.ok(college.run())
        shown = self.tables(college)[0].set_index("Team")
        self.assertEqual([str(shown.loc[team, "AP poll"]) for team in ("Alabama", "Ohio State", "Auburn")], ["1", "3", "4"])
        # Its own places, not the order among the teams it ranks.
        model = shown.loc["Ohio State", "Model rank"]
        self.assertEqual(shown.loc["Ohio State", "Difference"], "same" if model == 3 else f"{'▲' if model < 3 else '▼'} {abs(3 - model)}")
        # The survival report shows the same order.
        planner = self.open("survival_planner")
        self.choose(planner, "Plan beginning with", 7)
        shown = self.tables(planner)[0]
        self.assertEqual(shown["Team"].tolist(), table.sort_values(["Model rank", "Team"])["Team"].tolist())
        self.assertEqual([mocked.call_count for mocked in self.trained.values()], [1, 1])

    def test_stopping_nfl_training_saves_no_model_but_keeps_finished_weeks(self):
        def stop(done, total):
            if done == 2:
                raise KeyboardInterrupt

        settings = NflTraining()
        games, plays = nfl_data.load_games(check=False), nfl_report.load_plays(2026, settings)
        with self.assertRaises(KeyboardInterrupt):
            nfl_report.train(games, plays, 2026, 5, settings, progress=stop)
        self.assertEqual(training._records("nfl"), [])
        with held_out.Kept("nfl") as known:
            self.assertEqual(len(known), 2)
        (training.MODELS_DIR / "nfl" / "held_out.weeks").write_bytes(b"damaged")
        with self.assertLogs(level="WARNING"), held_out.Kept("nfl") as known:
            self.assertEqual(known, {})

    def test_the_simulator_uses_the_kept_files_for_every_week(self):
        remote = release_files._remote_file
        self.patch(release_files, "_fetch", mock.Mock(side_effect=AssertionError("downloaded")))
        page = self.open("monte_carlo_app")
        rated = self.patch(rating_data, "cfb_ratings", mock.Mock(side_effect=rating_data.cfb_ratings))
        for week in (12, 13, 12):
            page.selectbox[0].set_value(week)
            self.ok(page.run())
            self.assertGreater(len(self.tables(page)[0]), 0)
            for place in range(3):
                page.selectbox[1].select_index(place)
                self.ok(page.run())
                shares = re.findall(r"([\d.]+)% ", next(c.value for c in page.caption if "simulated games" in c.value))
                self.assertAlmostEqual(float(shares[0]), float(shares[1]), delta=2.5)
        self.assertEqual((rated.call_count, remote.call_count), (2, 0))


class RefuseTests(unittest.TestCase):
    def test_reports_check_the_week_themselves(self):
        record = mock.Mock(season=2026, week=10, results={})
        games = pd.DataFrame({"game_id": [], "season": [], "week": []})
        with self.assertRaisesRegex(ValueError, "already seen"):
            nfl_report.make(games, None, 2026, 9, None, record)
        with self.assertRaisesRegex(ValueError, "already seen"):
            college_report.make(mock.Mock(schedule=games), 2026, 9, None, record)


if __name__ == "__main__":
    unittest.main()
