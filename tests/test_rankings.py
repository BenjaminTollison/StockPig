"""The model's order, the actual orders and the polls that stood entering a week."""

from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import espn_polls  # noqa: E402
import nfl_data  # noqa: E402
import nfl_model  # noqa: E402
import predictor_core_gpu  # noqa: E402
import rankings  # noqa: E402
import release_files  # noqa: E402
import training  # noqa: E402
from training import NflTraining  # noqa: E402


class OrderTests(unittest.TestCase):
    def test_percentiles_turn_round_where_lower_is_better(self):
        values = pd.DataFrame({"gain": [3.0, 2.0, 1.0], "loss": [9.0, 5.0, 7.0]}, index=list("abc"))
        described = rankings.describe(values, {"gain": "higher"}, {"loss": "lower"})
        self.assertEqual(described["loss_rank"].tolist(), [3, 1, 2])
        self.assertEqual(described["gain_rank"].tolist(), [1, 2, 3])
        self.assertEqual(described["loss_percentile"].round(1).tolist(), [33.3, 100.0, 66.7])

    def test_the_order_comes_from_predicted_scores(self):
        # Rows score, columns allow. a beats b 24-20 and loses to c 10-13; b and c draw 17-17.
        points = pd.DataFrame([[99, 24, 10], [20, 99, 17], [13, 17, 99]], index=list("abc"), columns=list("abc"), dtype=float)
        table = rankings.order_teams(points)
        self.assertEqual(table["scored"].tolist(), [17.0, 18.5, 15.0])
        self.assertEqual(table["allowed"].tolist(), [16.5, 20.5, 13.5])
        self.assertEqual(table["beats"].tolist(), [1, 0, 1])
        self.assertEqual(table["rank"].tolist(), [2, 3, 1])
        self.assertEqual(table["offence_rank"].tolist(), [2, 1, 3])
        self.assertEqual(table["defence_rank"].tolist(), [2, 3, 1])

    @unittest.skipUnless(all(path.exists() for path in nfl_data.files(range(2019, 2027))), "uses the published files already on this computer")
    def test_an_nfl_pairing_is_predicted_like_the_real_game(self):
        games, plays = nfl_data.load_games(check=False), nfl_data.load_plays(nfl_model.seasons_needed(2026), check=False)
        prepared = nfl_model.prepare(games, plays, 2026, 17)
        learn = ~pd.isna(prepared.rows["points"]).to_numpy() & ~np.isnan(prepared.x).any(axis=1)
        forest = nfl_model.grow_forest(prepared.x[learn], prepared.rows["points"][learn], 5)
        # Only the real games' venue differs from a pairing's two, so ask for each venue on its own.
        ranked = rankings.nfl_ranked(games, plays, 2026, 17, NflTraining(), forest)
        rows = prepared.rows[(prepared.rows["order"] == prepared.target).to_numpy()]
        at_home = pd.Series(forest.predict(prepared.x[rows.index]), rows.index)
        turned = games[games["season"].eq(2026) & games["week"].eq(17)]
        turned = pd.concat([games.drop(turned.index), turned.rename(columns={"home_team": "away_team", "away_team": "home_team"})])
        other = nfl_model.prepare(turned, plays, 2026, 17)
        away = other.rows[(other.rows["order"] == other.target).to_numpy()]
        away = pd.Series(forest.predict(other.x[away.index]), pd.MultiIndex.from_frame(away[["team", "opponent"]]))
        self.assertEqual(ranked.points.shape, (32, 32))
        for row in rows.itertuples():
            self.assertAlmostEqual(
                ranked.points.loc[row.team, row.opponent], (at_home[row.Index] + away[(row.team, row.opponent)]) / 2, places=9
            )

    def test_without_a_model_the_page_says_so_and_never_trains(self):
        schedule = pd.DataFrame({"season": [2026], "week": [17], "game_id": ["x"]})

        def page(schedule):
            import streamlit as st

            import ranking_page

            ranking_page.trained_model("nfl", 2026, 17, "Week 17", schedule, "NFL scores")
            st.markdown("went on")

        with mock.patch.object(training, "find_model", return_value=None), mock.patch.object(training, "save_model") as saved:
            shown = AppTest.from_function(page, args=(schedule,), default_timeout=30).run()
        self.assertFalse(shown.exception)
        self.assertIn("No model has been trained for Week 17, 2026", shown.info[0].value)
        self.assertNotIn("went on", [text.value for text in shown.markdown])
        saved.assert_not_called()

    def test_the_page_shows_each_sides_own_place(self):
        def page():
            import pandas as pd
            import paper
            import ranking_page
            import rankings

            paper.start("Rankings")
            values = pd.DataFrame({"points": [1.0, 2.0], "defence": [5.0, 4.0]}, index=["a", "b"])
            offence, defence = {"points": "higher"}, {"defence": "higher"}
            names, labels = {"a": "Ants", "b": "Bees"}, {name: name for name in values}
            points = pd.DataFrame([[0.0, 14.0], [21.0, 0.0]], index=["a", "b"], columns=["a", "b"])
            ranked = rankings.Ranked(rankings.order_teams(points), points, rankings.describe(values, offence, defence))
            places = pd.Series({"a": 1.0, "b": 2.0})
            yardsticks = {"Standings": ranking_page.Yardstick("standings", places, places.astype(str), "")}
            ranking_page.show(ranked, names, yardsticks, pd.DataFrame(index=values.index), "Order")
            ranking_page.show_team(ranked, names, labels, offence, defence)
            ranking_page.show_method(2, "teams", "")

        shown = AppTest.from_function(page, default_timeout=30).run()
        self.assertFalse(shown.exception)
        self.assertEqual([metric.value for metric in shown.metric], ["1 of 2"] * 3)
        shown.selectbox[-1].select("a").run()
        self.assertEqual([metric.value for metric in shown.metric], ["2 of 2"] * 3)

    def test_every_model_input_counts_or_is_named_as_left_out(self):
        nfl = set(nfl_model.FEATURES) - {"home", "rating", "off_pass_rate", "off_plays"}
        self.assertEqual(set(rankings.NFL_OFFENCE) | set(rankings.NFL_DEFENCE), nfl | {"attack", "defence"})
        college = set(predictor_core_gpu.FEATURE_COLUMNS) - {"is_home", *predictor_core_gpu.RATING_COLUMNS, "off_pass_rate", "off_plays_per_game"}
        self.assertEqual(set(rankings.SEC_OFFENCE) | set(rankings.SEC_DEFENCE), college)

    def test_standings_count_a_tie_as_half_a_win_and_share_places(self):
        results = pd.DataFrame(
            [("a", "b", 20, 10), ("c", "d", 7, 7), ("a", "c", 3, 6), ("b", "d", 30, 0)],
            columns=["home", "away", "home_score", "away_score"],
        )
        table = rankings.standings(results, list("abcde"))
        self.assertEqual(table["record"].tolist(), ["1-1", "1-1", "1-0-1", "0-1-1", "0-0"])
        self.assertEqual(table["place"].tolist()[:4], [2, 2, 1, 4])
        self.assertTrue(pd.isna(table.loc["e", "place"]))

    def test_nfl_standings_stop_before_the_week_and_the_playoffs(self):
        games = pd.DataFrame([
            {"season": 2025, "week": week, "home_team": "KC", "away_team": "BUF", "home_score": 10.0, "away_score": 3.0}
            for week in (1, 2, 3, 19)
        ])
        self.assertEqual(rankings.nfl_standings(games, 2025, 3).loc["KC", "record"], "2-0")
        self.assertEqual(rankings.nfl_standings(games, 2025, 20).loc["KC", "record"], "3-0")

    def test_college_groups_come_from_the_seasons_schedule(self):
        def games(season, conference, first, count, division=True):
            return [{"season": season, "home_id": first + i, "away_id": first + (i + 1) % count, "home_team": f"T{first + i}", "away_team": "x",
                     "home_conference": conference, "away_conference": conference, "home_fbs": division, "away_fbs": division} for i in range(count)]
        schedule = pd.DataFrame([*games(2026, "North", 1, 6), *games(2026, "Small", 11, 5), *games(2026, "FBS Independents", 21, 7), *games(2026, "Lower", 31, 8, False), *games(2025, "South", 1, 9)])
        teams = rankings.college_teams(schedule, 2026)
        self.assertEqual((len(teams), teams.loc[1, "conference"]), (18, "North"))
        # Too few teams, or no conference at all: only among everyone.
        self.assertEqual({name: len(found) for name, found in rankings.college_groups(teams).items()}, {rankings.ALL: 18, "North": 6})
        self.assertEqual(list(rankings.college_groups(rankings.college_teams(schedule, 2025))), [rankings.ALL, "South"])

    def test_errors_by_group(self):
        tested = pd.DataFrame({"game_id": [1, 1, 2, 2], "team_id": [1, 2, 3, 1], "opponent_id": [2, 1, 1, 3], "actual_points": [10, 20, 30, 40], "predicted_points": [12.0, 24.0, 30.0, 46.0]})
        found = rankings.group_errors(tested, {"a": [1], "b": [3], "c": [9]})
        self.assertEqual(found["games"].tolist(), [2, 1, 0])
        self.assertEqual(found["error"].tolist()[:2], [3.0, 3.0])

    def test_agreement_by_hand(self):
        order = pd.Series([1, 2, 3, 4])
        self.assertAlmostEqual(rankings.agreement(order, order), 1)
        self.assertAlmostEqual(rankings.agreement(order, order[::-1].reset_index(drop=True)), -1)
        self.assertAlmostEqual(rankings.agreement(order, pd.Series([1, 2, 4, 3])), 0.8)
        self.assertIsNone(rankings.agreement(order, pd.Series([1.0, 1.0, 1.0, None])))

    def test_unranked_teams_get_no_place(self):
        places = rankings.order_of({1: 12, 2: 3}, [1, 2, 3])
        self.assertEqual(places.tolist()[:2], [2, 1])
        self.assertTrue(pd.isna(places[3]))

    def test_a_season_runs_into_january(self):
        season_of = predictor_core_gpu.season_of
        self.assertEqual([season_of(datetime(2027, month, 1)) for month in (1, 6, 7, 12)], [2026, 2026, 2027, 2027])


def answer(week: int, date: str, *kinds: str, weeks: int = 15) -> dict:
    return {
        "weekCounts": [{"type": "2", "weekCount": weeks}],
        "rankings": [
            {"type": kind, "season": {"year": 2026}, "occurrence": {"number": week}, "date": date,
             "ranks": [{"current": 1, "team": {"id": "61"}}, {"current": 2, "team": {"id": "251"}}]}
            for kind in kinds
        ],
    }


class PollTests(unittest.TestCase):
    KICKOFF = datetime(2026, 11, 14, 17, tzinfo=timezone.utc)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.now = datetime(2026, 11, 12, tzinfo=timezone.utc).timestamp()
        self.ask = mock.Mock(return_value=answer(11, "2026-11-10T08:00Z", "cfp", "ap", "usa"))
        for target, name, value in (
            (espn_polls, "FOLDER", Path(folder.name)), (espn_polls, "_ask", self.ask),
            (release_files, "_now", lambda: self.now),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def get(self, week=11, kickoff=KICKOFF):
        espn_polls.refresh(2026, week, kickoff)
        return espn_polls.load(2026, week, kickoff)

    def test_asks_at_most_hourly_and_keeps_a_past_week_for_good(self):
        found = self.get()
        self.assertEqual((sorted(found), found["cfp"].ranks), (["ap", "cfp"], {61: 1, 251: 2}))
        self.now += 3500
        self.get()
        self.assertEqual(self.ask.call_count, 1)
        self.now += 200
        self.get()
        self.assertEqual(self.ask.call_count, 2)
        self.now += 20 * 86400
        self.get()
        self.assertEqual(self.ask.call_count, 3)
        self.now += 300 * 86400
        self.get()
        self.assertEqual(self.ask.call_count, 3)

    def test_a_refusal_keeps_the_last_copy_and_waits_longer(self):
        self.get()
        self.now += 4000
        self.ask.side_effect = urllib.error.HTTPError("", 429, "", {"Retry-After": "9000"}, None)
        with self.assertLogs(espn_polls.log):
            self.assertIn("ap", self.get())
        self.now += 8000
        self.assertIn("ap", self.get())
        self.assertEqual(self.ask.call_count, 2)

    def test_a_poll_from_after_kickoff_is_never_shown(self):
        self.ask.return_value = answer(11, "2026-11-15T08:00Z", "ap")
        self.assertEqual(self.get(), {})

    def test_an_answer_about_another_week_is_not_used(self):
        self.ask.return_value = answer(15, "2026-11-10T08:00Z", "ap")
        self.assertEqual(self.get(), {})

    def test_bowl_weeks_share_the_last_numbered_weeks_copy(self):
        last = answer(15, "2026-12-06T08:00Z", "cfp")
        self.ask.side_effect = lambda address: last if "weeks=15" in address else answer(0, "")
        for week in (16, 17, 18, 18, 16):
            self.assertEqual(list(self.get(week, datetime(2026, 12, 19, tzinfo=timezone.utc))), ["cfp"])
        asked = [call.args[0].split("weeks=")[1] for call in self.ask.call_args_list]
        self.assertEqual(asked, ["16", "15", "17", "18"])

    def test_waits_double_after_each_refusal(self):
        self.ask.side_effect = urllib.error.HTTPError("", 429, "", {}, None)
        waits = []
        with self.assertLogs(espn_polls.log):
            for _ in range(4):
                self.get()
                note = release_files._read_meta(espn_polls._path(2026, 11).with_suffix(".check"))
                waits.append((note["next"] - self.now) / 3600)
                self.now = note["next"]
        self.assertEqual(waits, [1, 2, 4, 6])

    def test_a_damaged_answer_or_copy_never_stops_the_page(self):
        self.get()
        for date in ("bad", "2026-11-10T08:00", None):
            self.now += 90000
            self.ask.return_value = answer(11, date, "ap")
            with self.assertLogs(espn_polls.log):
                self.assertEqual(sorted(self.get()), ["ap", "cfp"])
        espn_polls._path(2026, 11).write_text('{"polls": {"ap": {"date": "bad", "ranks": {}}}, "settled": true}')
        self.assertEqual(self.get(), {})

    def test_week_1_uses_the_preseason_poll(self):
        self.ask.return_value = {
            "type": "ap", "date": "2026-08-17T07:00Z",
            "ranks": [{"current": 4, "team": {"$ref": "http://x/seasons/2026/teams/61?lang=en"}}],
        }
        self.assertEqual(self.get(1, datetime(2026, 8, 29, tzinfo=timezone.utc))["ap"].ranks, {61: 4})


if __name__ == "__main__":
    unittest.main()
