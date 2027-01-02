"""The phone trains and predicts with its own code. It must give the desktop's numbers."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cfb_data  # noqa: E402
import college_report  # noqa: E402
import nfl_data  # noqa: E402
import nfl_model  # noqa: E402
import predictor_core_gpu as predictor  # noqa: E402
import rankings  # noqa: E402
import survival_plan  # noqa: E402
import training  # noqa: E402

# Enough to use every rule of the forest. A full-size run gives the same agreement but takes minutes.
TREES = 25


def phone(league, season, week, settings, schedules, plays, trees=TREES, quarterbacks=None, chosen=None) -> dict:
    request = {
        "league": league, "season": season, "week": week, "settings": vars(settings), "trees": trees,
        "groups": ["all", "Big Ten"], "schedules": [str(path) for path in schedules], "plays": [str(path) for path in plays],
        "quarterbacks": quarterbacks or {}, "chosen": chosen or {},
    }
    run = subprocess.run(
        ["node", ROOT / "tests" / "phone_model.mjs"], input=json.dumps(request), capture_output=True, text=True, timeout=600
    )
    if run.returncode:
        raise AssertionError(run.stderr)
    return json.loads(run.stdout)


def have(module, seasons) -> bool:
    return shutil.which("node") is not None and all(path.exists() for path in module.files(seasons))


class PhoneModelTests(unittest.TestCase):
    def close(self, ours, theirs, tolerance=1e-9):
        np.testing.assert_allclose(np.asarray(ours, float), np.asarray(theirs, float), atol=tolerance, rtol=0)

    def same_ranking(self, found, ranked, offence, defence):
        rows = {row["team"]: row for row in found["ranking"]}
        self.assertEqual(set(rows), {str(team) for team in ranked.table.index})
        for team, row in ranked.table.iterrows():
            mine = rows[str(team)]
            for name in ("rank", "offence_rank", "defence_rank", "beats"):
                self.assertEqual(mine[name], row[name])
            self.close([mine["scored"], mine["allowed"]], [row["scored"], row["allowed"]])
            for other, score in mine["against"].items():
                other = type(team)(other)
                self.close(score, [ranked.points.loc[team, other], ranked.points.loc[other, team]])
            for name in (*offence, *defence):
                self.close(
                    [found["described"][str(team)][name][part] for part in ("value", "rank", "percentile")],
                    [ranked.inputs.loc[team, name + ending] for ending in ("", "_rank", "_percentile")],
                )

    @unittest.skipUnless(have(nfl_data, range(2019, 2027)), "uses the published files already on this computer")
    def test_nfl(self):
        for season, week, settings in ((2026, 17, training.NflTraining()), (2025, 22, training.NflTraining(10, 3.5, 2))):
            with self.subTest(season=season, week=week):
                seasons = nfl_model.seasons_needed(season, settings)
                games, plays = nfl_data.load_games(check=False), nfl_data.load_plays(seasons, check=False)
                known = nfl_data.load_quarterbacks(season, check=False)
                prepared = nfl_model.prepare(games, plays, season, week, settings, known)
                with mock.patch.object(nfl_model, "TREES", TREES):
                    trained = nfl_model.train(prepared)
                made = nfl_model.predict(prepared, trained)
                files = nfl_data.files(seasons)
                passers = {f"nfl-{path.stem.replace('_', '-')}": str(path) for path, *_ in nfl_data.quarterback_files(season)}
                found = phone("nfl", season, week, settings, files[:1], files[1:1 + len(seasons)], quarterbacks=passers)

                learn = nfl_model._learn_from(
                    prepared.rows, ~np.isnan(prepared.x).any(axis=1) & prepared.rows["points"].notna().to_numpy(),
                    season, prepared.target, settings.train_seasons,
                )
                self.close(found["y"], prepared.rows["points"][learn])
                self.close(found["x"], prepared.x[learn].ravel())
                self.close(found["errors"], trained.tested[["home_residual", "away_residual"]])
                self.assertEqual(found["nodes"], sum(tree.tree_.node_count for tree in trained.model.estimators_))
                self.close([row["share"] for row in found["importance"]], trained.effects["Importance"])
                self.close([row["points"] for row in found["importance"]], trained.effects["Points per typical change"])
                for mine, desktop in (
                    (found["accuracy"], trained.accuracy), (found["by_season"], nfl_model.accuracy_by_season(trained.tested)),
                    (found["calibration"], trained.calibration),
                ):
                    for row, theirs in zip(mine, desktop.to_dict("records"), strict=True):
                        self.assertEqual(set(row), set(theirs))
                        for name, value in theirs.items():
                            self.assertEqual(row[name], value) if isinstance(value, str) else self.close(row[name], value)
                self.close(found["range_held"], trained.range_held)
                self.assertEqual([game["game_id"] for game in found["games"]], made.games.sort_values(
                    ["week", "gameday", "gametime", "game_id"])["game_id"].tolist())
                expected = made.games.set_index("game_id")
                for game in found["games"]:
                    row = expected.loc[game["game_id"]]
                    self.close(game["expected"], row[["expected_home", "expected_away"]])
                    self.close([side["points"] for side in game["passers"]], row[["passer_points_home", "passer_points_away"]])
                    self.assertEqual([side["passer"] for side in game["passers"]], [row["passer_home"], row["passer_away"]])
                if week == 17:  # Some usual starters were out.
                    self.assertGreater(made.games[["passer_points_home", "passer_points_away"]].abs().to_numpy().max(), 1)
                self.assertEqual(found["results"], training.known_results(prepared.results()))
                self.assertEqual(found["default_week"], nfl_model.default_week(games, season))
                ranked = rankings.nfl_ranked(games, plays, season, week, settings, trained.model, known)
                self.same_ranking(found, ranked, rankings.NFL_OFFENCE, rankings.NFL_DEFENCE)

    @unittest.skipUnless(have(nfl_data, [2025]), "uses the published files already on this computer")
    def test_the_playoffs_of_2025_follow_by_themselves(self):
        run = subprocess.run(["node", ROOT / "tests" / "playoff_replay.mjs", nfl_data.files([2025])[0]], capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        found = json.loads(run.stdout)
        # A round listed only in part isn't over.
        self.assertEqual(found.pop(), [19, None, False, [5, 4, 2, 1]])
        # Games still without teams, by round.
        self.assertEqual([each.pop() for each in found], [
            [6, 4, 2, 1], [0, 4, 2, 1], [0, 4, 2, 1], [0, 0, 2, 1], [0, 0, 2, 1], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0],
        ])
        self.assertEqual(found, [
            # After the round, before the next is listed, and once it is.
            [18, "Wild Card", False], [19, None, False], [19, "Divisional", False], [20, None, False], [20, "Conference", False],
            [21, None, False], [21, "Super Bowl", False], [22, None, False], [22, None, True],
        ])

    @unittest.skipUnless(have(cfb_data, range(2023, 2027)), "uses the published files already on this computer")
    def test_college(self):
        for season, week, settings in ((2026, 16, training.CollegeTraining()), (2025, 9, training.CollegeTraining(5, 2024))):
            with self.subTest(season=season, week=week):
                first = college_report.first_season(settings, season)
                data = predictor.load_college_data(first, season, check=False)
                rows = college_report._rows(data, season, week, settings)
                with mock.patch.object(predictor, "TREES", TREES):
                    bundle = predictor.train_and_validate_model(rows)
                seasons = predictor.college_seasons(first, season)
                found = phone(
                    "college", season, week, settings, [cfb_data.CACHE_DIR / f"schedule_{s}.parquet" for s in seasons],
                    [cfb_data.CACHE_DIR / f"pbp_{s}.parquet" for s in seasons],
                )
                self.close(found["y"], rows["actual_points"])
                self.close(found["x"], rows[predictor.FEATURE_COLUMNS].to_numpy(float).ravel())
                self.assertEqual(found["nodes"], sum(tree.tree_.node_count for tree in bundle.model.estimators_))
                # What a backtest compares: every tested game, as the desktop predicted it.
                tested = bundle.validation_results.pivot(index="game_id", columns="home_side", values="predicted_points").dropna()
                self.assertEqual([game["id"] for game in found["tested_games"]], sorted(
                    tested.index, key=[game["id"] for game in found["tested_games"]].index))
                self.close([game["expected"] for game in found["tested_games"]], tested.loc[[game["id"] for game in found["tested_games"]]].to_numpy()[:, ::-1])
                self.assertEqual({game["id"] for game in found["tested_games"] if game["shown"]},
                                 set(bundle.validation_results.loc[bundle.validation_results["shown"], "game_id"]))
                self.close(sorted(found["errors"]), sorted(bundle.paired_residuals[["home_residual", "away_residual"]].to_numpy().tolist()))
                self.close([found["accuracy"][0][name] for name in ("MAE", "RMSE", "R²")], [bundle.mae, bundle.rmse, bundle.r2])
                shares = dict(zip(predictor.FEATURE_LABELS.values(), bundle.model.feature_importances_))
                self.close([row["share"] for row in found["importance"]], [shares[row["input"]] for row in found["importance"]])
                ratings = predictor.Ratings(data.schedule, season, week)
                last = int(data.schedule.loc[data.schedule["season"] == season, "week"].max())
                games = survival_plan.predict_remaining_games(
                    data.context, ratings, data.schedule, bundle.model, season, week, last, settings.lookback_games
                ).set_index("game_id")
                self.assertEqual({int(game["game_id"]) for game in found["games"]}, set(games.index))
                self.assertEqual({int(game["game_id"]) for game in found["games"] if game["neutral"]}, set(games.index[games["neutral"]]))
                # Playoff games without an SEC team are predicted too.
                sec = {str(team) for team in survival_plan.SEC_TEAMS}
                self.assertTrue(any(sec.isdisjoint((game["home"], game["away"])) for game in found["games"]))
                for game in found["games"]:
                    self.close(game["expected"], games.loc[int(game["game_id"]), ["expected_home", "expected_away"]])
                    self.assertEqual(game["week"], games.loc[int(game["game_id"]), "week"])
                self.assertEqual(found["results"], college_report._results(data, rows))
                ranked = survival_plan.teams_ranked(data.context, ratings, season, week, settings.lookback_games, bundle.model)
                self.same_ranking(found, ranked, rankings.SEC_OFFENCE, rankings.SEC_DEFENCE)
                # Every top-division team and the other conferences, from the schedule.
                teams, theirs = rankings.college_teams(data.schedule, season), found["groups"]
                groups = {"all" if name == rankings.ALL else name: members for name, members in rankings.college_groups(teams).items()}
                self.assertEqual([[name, sorted(map(int, members))] for name, members in theirs["listed"]], [[name, members] for name, members in groups.items()])
                self.assertEqual(groups["SEC"], sorted(survival_plan.SEC_TEAMS))
                self.assertEqual({int(team): each["conference"] for team, each in theirs["teams"].items()}, teams["conference"].to_dict())
                for name in ("all", "Big Ten"):
                    ranked = survival_plan.teams_ranked(data.context, ratings, season, week, settings.lookback_games, bundle.model, groups[name])
                    self.same_ranking(theirs[name], ranked, rankings.SEC_OFFENCE, rankings.SEC_DEFENCE)
                errors = rankings.group_errors(bundle.validation_results, groups)
                self.assertEqual([[name, games] for name, games, _ in theirs["errors"]], [[name, games] for name, games in errors["games"].items()])
                self.close([error for *_, error in theirs["errors"]], errors["error"])
                done = data.schedule[(data.schedule["season"] == season) & (data.schedule["week"] < week)].dropna(subset=["home_score", "away_score"])
                done = done.rename(columns={"home_id": "home", "away_id": "away"})
                for name, mine in theirs["standings"].items():
                    actual = rankings.standings(done[done["game_id"].isin(cfb_data.conference_games(season, name))], groups[name])
                    self.assertEqual({int(team): row["record"] for team, row in mine.items()}, actual["record"].to_dict())


if __name__ == "__main__":
    unittest.main()
