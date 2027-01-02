"""Who is assumed to start at quarterback and what he adds: only what was known before kickoff, and the same on the phone."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import nfl_model  # noqa: E402
import quarterbacks  # noqa: E402
from training import NflTraining  # noqa: E402

NAN = float("nan")
ORDER = nfl_model._order


def schedule() -> pd.DataFrame:
    """AAA meets BBB every week of 2025 and 2026. AAA's A1 always started, until A2 did in Week 3. Weeks 4 and 5 are still to be played."""
    rows = []
    for season, weeks in ((2025, 18), (2026, 5)):
        for week in range(1, weeks + 1):
            played = season == 2025 or week < 4
            day = pd.Timestamp(f"{season}-09-07") + pd.Timedelta(days=7 * (week - 1))
            rows.append({
                "game_id": f"{season}_{week:02}", "season": season, "week": week, "game_type": "REG", "gameday": f"{day:%Y-%m-%d}", "gametime": "13:00",
                "home_team": "AAA", "away_team": "BBB", "location": "Home", "home_score": 24.0 if played else NAN, "away_score": 17.0 if played else NAN,
                "home_qb_id": ("A2" if (season, week) == (2026, 3) else "A1") if played else None, "away_qb_id": "B1" if played else None,
            })
    return pd.DataFrame(rows)


def passing() -> pd.DataFrame:
    """A1 is good, A2 is poor, and B1 is in between."""
    return pd.DataFrame([
        {"player_id": who, "player_display_name": f"Mr {who}", "position": "QB", "season": game.season, "week": game.week, "attempts": 33, "sacks_suffered": 2, "passing_epa": 35 * per}
        for game in schedule().itertuples() if game.home_score == game.home_score
        for who, per in ((game.home_qb_id, 0.2 if game.home_qb_id == "A1" else -0.3), ("B1", 0.05))
    ])


def chart(entries) -> pd.DataFrame:
    return pd.DataFrame([
        {"dt": when, "team": team, "player_name": f"Mr {who}", "gsis_id": who, "pos_abb": "QB", "pos_rank": rank + 1}
        for when, team, order in entries for rank, who in enumerate(order)
    ])


CHARTS = {2026: chart([
    ("2026-09-01T07:00:00Z", "AAA", ["A1", "A2"]), ("2026-09-01T07:00:00Z", "BBB", ["B1", "B2"]),
    # Week 4 kicks off on the 28th at 13:00 in New York, 17:00 UTC.
    ("2026-09-28T13:59:00Z", "AAA", ["A2", "A1"]), ("2026-09-28T14:01:00Z", "AAA", ["A3", "A1"]),
])}
INJURIES = pd.DataFrame(columns=["season", "week", "team", "gsis_id", "position", "report_status"])


def report(*rows) -> pd.DataFrame:
    return pd.DataFrame([dict(zip(INJURIES.columns, row)) for row in rows], columns=INJURIES.columns)


def sides(games: pd.DataFrame, week: int) -> pd.DataFrame:
    """Two rows per game, home then away, with results blank from a week of 2026 on, as nfl_model.team_games makes them."""
    return pd.DataFrame([
        {
            "game_id": g.game_id, "season": g.season, "week": g.week, "order": ORDER(g.season, g.week), "is_home": side == "home",
            "team": getattr(g, side + "_team"), "points": getattr(g, side + "_score") if ORDER(g.season, g.week) < ORDER(2026, week) else NAN,
        }
        for g in games.itertuples() for side in ("home", "away")
    ])


class QuarterbackTests(unittest.TestCase):
    def ask(self, week=4, injuries=INJURIES, charts=None, games=None, passers=None, usual=frozenset()):
        games = schedule() if games is None else games
        self.known = quarterbacks.read(passing() if passers is None else passers, CHARTS if charts is None else charts, injuries, {})
        rows = sides(games, week)
        found = quarterbacks.add_points(self.known, rows, games, ORDER(2026, week), NflTraining(), ORDER(2025, 1), {}, usual)
        return rows.drop(columns="points").join(found).set_index(["game_id", "team"])

    def test_a_rating_uses_only_earlier_games_and_is_pulled_towards_a_replacement(self):
        known = quarterbacks.read(passing(), {}, INJURIES, {})
        rating = lambda who, week: quarterbacks.rating(known, who, ORDER(2026, week))
        self.assertAlmostEqual(rating("nobody", 4), -0.08)
        self.assertAlmostEqual(rating(None, 4), -0.08)
        # His only game is Week 3's.
        self.assertAlmostEqual(rating("A2", 3), -0.08)
        self.assertAlmostEqual(rating("A2", 4), (35 * -0.3 + 150 * -0.08) / (35 + 150))
        self.assertTrue(0 < rating("A1", 4) < 0.2)

    def test_the_depth_chart_counts_as_it_was_three_hours_before_kickoff(self):
        found = self.ask()
        self.assertEqual(found.loc[("2026_04", "AAA"), "passer"], "A2")
        self.assertEqual(found.loc[("2026_01", "AAA"), "passer"], "A1")
        self.assertEqual(found.loc[("2026_04", "BBB"), "passer"], "B1")
        # The next week is seen from this one, so its later chart isn't used either.
        self.assertEqual(found.loc[("2026_05", "AAA"), "passer"], "A2")
        self.assertEqual(self.ask(5).loc[("2026_05", "AAA"), "passer"], "A3")

    def test_a_passer_who_is_ruled_out_is_passed_over_that_week_only(self):
        found = self.ask(injuries=report((2026, 4, "AAA", "A2", "QB", "Out"), (2026, 4, "BBB", "B1", "QB", "Questionable")))
        self.assertEqual(found.loc[("2026_04", "AAA"), "passer"], "A1")
        self.assertEqual(found.loc[("2026_05", "AAA"), "passer"], "A2")
        self.assertEqual(found.loc[("2026_04", "BBB"), "passer"], "B1")
        both = self.ask(injuries=report((2026, 4, "AAA", "A2", "QB", "Out"), (2026, 4, "AAA", "A1", "QB", "Doubtful")))
        self.assertIsNone(both.loc[("2026_04", "AAA"), "passer"])

    def test_without_a_chart_the_last_starter_plays(self):
        self.assertEqual(self.ask(charts={}).loc[("2026_04", "AAA"), "passer"], "A2")
        self.assertIsNone(self.ask(charts={}, injuries=report((2026, 4, "AAA", "A2", "QB", "Out"))).loc[("2026_04", "AAA"), "passer"])
        # The real starter of a past week isn't what the app would have assumed.
        self.assertEqual(self.ask(charts={}).loc[("2026_03", "AAA"), "passer"], "A1")

    def test_older_charts_count_by_week(self):
        old = pd.DataFrame([
            {"week": week, "club_code": "AAA", "full_name": "x", "gsis_id": who, "position": "QB", "formation": "Offense", "depth_team": str(rank)}
            for week, order in ((1, ["A1", "A2"]), (3, ["A2", "A1"])) for rank, who in enumerate(order, 1)
        ])
        found = self.ask(charts={2026: old})
        self.assertEqual([found.loc[(f"2026_{w:02}", "AAA"), "passer"] for w in (1, 2, 3, 4)], ["A1", "A1", "A2", "A2"])

    def test_points_follow_the_difference_from_the_recent_starters(self):
        found = self.ask()
        here, rate = found.loc[("2026_04", "AAA")], lambda who: quarterbacks.rating(self.known, who, ORDER(2026, 4))
        weights = 0.5 ** (np.arange(21) / 6)
        mix = (weights[0] * rate("A2") + weights[1:].sum() * rate("A1")) / weights.sum()
        self.assertAlmostEqual(here["points"], 0.52 * 35 * (rate("A2") - mix))
        self.assertLess(here["points"], -1)
        # The same man as always changes nothing.
        self.assertAlmostEqual(found.loc[("2026_04", "BBB"), "points"], 0)

    def test_rankings_use_the_seasons_usual_starter(self):
        found = self.ask(usual=frozenset(["2026_04"]))
        self.assertEqual(found.loc[("2026_04", "AAA"), "passer"], "A1")
        self.assertGreater(found.loc[("2026_04", "AAA"), "points"], 0)

    def test_the_last_super_bowl_is_not_this_seasons_start(self):
        games = schedule()
        bowl = games[(games["season"] == 2025) & (games["week"] == 18)].assign(game_id="2025_22", week=22, home_qb_id="A1")
        games = pd.concat([games, bowl], ignore_index=True)
        games.loc[games["game_id"] == "2026_02", "home_qb_id"] = "A2"
        # One start each this season: the later one counts.
        games = games[games["game_id"] != "2026_03"].sort_values(["season", "week"])
        self.assertEqual(self.ask(games=games, usual=frozenset(["2026_04"])).loc[("2026_04", "AAA"), "passer"], "A2")

    def test_a_choice_can_still_be_shown_when_the_chart_drops_him(self):
        games, rows = schedule(), sides(schedule(), 4)
        for charts, wish, others in ((CHARTS, "A9", ("A2", "A1", "A9")), ({}, "", ("A2",)), ({}, "A1", ("A2", "A1"))):
            known = quarterbacks.read(passing(), charts, INJURIES, {})
            found = quarterbacks.add_points(known, rows, games, ORDER(2026, 4), NflTraining(), ORDER(2025, 1), {}, chosen={"2026_04": (wish, None)})
            here = found[(rows["game_id"] == "2026_04") & rows["is_home"]].iloc[0]
            self.assertEqual((here["passer"], here["assumed"], here["others"]), (wish or None, "A2", others))

    def test_nothing_from_the_week_itself_or_later_is_used(self):
        games, passers = schedule(), passing()
        before = self.ask()
        late = games["week"].ge(4) & games["season"].eq(2026)
        games.loc[late, ["home_score", "away_score"]] = 50.0, 0.0
        games.loc[late, ["home_qb_id", "away_qb_id"]] = "A9", "B9"
        extra = passers.tail(1).assign(player_id="A2", week=4, passing_epa=90.0)
        after = self.ask(games=games, passers=pd.concat([passers, extra]))
        pd.testing.assert_frame_equal(before.loc[["2026_04"], ["passer", "points"]], after.loc[["2026_04"], ["passer", "points"]])

    def test_without_files_nothing_is_added(self):
        games = schedule().drop(columns=["home_qb_id", "away_qb_id"])
        found = self.ask(games=games, charts={}, passers=passing().head(0))
        self.assertEqual(found["points"].abs().max(), 0)

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_the_phone_says_the_same_and_takes_a_choice(self):
        injuries, games = report((2026, 4, "AAA", "A2", "QB", "Out")), schedule()
        for usual in (frozenset(), frozenset(["2026_04"])):
            desktop = self.ask(injuries=injuries, usual=usual)
            listed = [{
                "game_id": g.game_id, "season": g.season, "week": g.week, "order": ORDER(g.season, g.week), "home": g.home_team, "away": g.away_team,
                "at": int(at.value // 10**6), "known": g.home_score == g.home_score, "starters": [who if isinstance(who, str) else None for who in (g.home_qb_id, g.away_qb_id)], "usual": g.game_id in usual,
            } for g, at in zip(games.itertuples(), quarterbacks.kickoffs(games))]
            columns = lambda frame: {name: frame[name].tolist() for name in frame}
            request = {
                "files": {"nfl-passing-2026": columns(passing()), "nfl-charts-2026": columns(CHARTS[2026]), "nfl-injuries-2026": columns(injuries)},
                "games": listed, "target": ORDER(2026, 4), "settings": vars(NflTraining()), "from": ORDER(2025, 1),
                "chosen": [{}, {"2026_04": ["A3", None]}, {"2026_04": ["", "B2"]}],
            }
            run = subprocess.run(["node", ROOT / "tests" / "quarterbacks_runner.mjs"], input=json.dumps(request), capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            plain, third, others = json.loads(run.stdout)
            order = [(g["game_id"], team) for g in listed for team in (g["home"], g["away"])]
            self.assertEqual([each["passer"] for each in plain], desktop.loc[order, "passer"].tolist())
            np.testing.assert_allclose([each["points"] for each in plain], desktop.loc[order, "points"], atol=1e-12)
            if usual:
                continue
            at = order.index(("2026_04", "AAA"))
            self.assertEqual([third[at]["passer"], third[at]["assumed"], others[at]["passer"], others[at]["assumed"], others[at + 1]["passer"]], ["A3", "A1", None, "A1", "B2"])
            # Somebody without a game is rated like an unnamed backup.
            self.assertAlmostEqual(third[at]["points"], others[at]["points"])
            self.assertLess(third[at]["points"], plain[at]["points"])
            self.assertEqual([third[at]["others"], others[at + 1]["others"]], [["A2", "A1", "A3"], ["B1", "B2"]])
            # Only that side of that game changes.
            self.assertEqual([each for i, each in enumerate(third) if i != at], [each for i, each in enumerate(plain) if i != at])


if __name__ == "__main__":
    unittest.main()
