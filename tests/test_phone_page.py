"""The phone app's pages: what each shows, that only the button trains, and that a started game can't be picked."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def league(name: str) -> dict:
    """A small league with four teams playing Weeks 17 and 18, as model/brain.js reports it."""
    rng = np.random.default_rng(1)
    teams = [f"{name[0].upper()}{n}" for n in range(4)]
    nfl = name == "nfl"
    settings = {"history_games": 24, "half_life_games": 6, "train_seasons": 3} if nfl else {"lookback_games": 8, "first_season": 2024}
    accuracy = [
        {"Prediction": label, "MAE": 7.0 + i, "RMSE": 9.0 + i, "R²": 0.1, "Games": 30}
        for i, label in enumerate(("This model", "Betting line", "League average") if nfl else ("This model", "League average"))
    ]
    rows = [
        {
            "team": team, "rank": n + 1, "scored": 24.0 - n, "allowed": 20.0 + n, "margin": 4.0 - 2 * n, "beats": 3 - n,
            "offence_rank": n + 1, "defence_rank": n + 1, "against": {other: [24.0, 20.0] for other in teams if other != team},
            "inputs": {"off": {"value": 0.1, "rank": 1, "percentile": 100}, "def": {"value": 0.1, "rank": 1, "percentile": 100}},
        }
        for n, team in enumerate(teams)
    ]
    made = {
        "league": name, "season": 2026, "week": 17, "week_names": {"17": "Week 17", "18": "Week 18"}, "last_plan_week": 18,
        "settings": settings, "used": settings, "defaults": settings, "stats_through": "2026 Week 16",
        "rules": {"first_week": 1, "last_week": 18, "once_only": True, "double_weeks": []},
        "teams": [{"id": team, "name": f"Team {team}", "short": team} for team in teams], "others": {},
        "used_text": "8 games back", "past_weeks": [[2025, 22, "Super Bowl"], [2026, 16, "Week 16"]],
        # The last one is from before the tests, so nothing was predicted.
        "past": [
            {
                "season": season, "week": week, "game_id": f"past-{week}-{i}", "home": teams[0], "away": teams[1 + i], "neutral": season == 2025, "regular": season == 2026,
                "kickoff": f"{season}-12-20T18:00Z", "expected": expected, "seen": 25, "line": None, "final": final,
            }
            for season, week, i, expected, final in ((2025, 22, 0, [24.0, 20.0], [50, 3]), (2026, 16, 0, [24.0, 20.0], [30, 10]), (2026, 16, 1, [24.0, 20.0], [10, 14]), (2026, 16, 2, None, [7, 6]))
        ],
        "schedule": [{"away": teams[1], "home": teams[0], "neutral": False, "kickoff": "2027-01-03T18:00Z"}],
        "games": [
            {
                "week": week, "game_id": f"{week}-{i}", "home": teams[home], "away": teams[away], "neutral": False, "regular": True,
                "kickoff": f"2027-01-{week - 14:02}T18:00Z", "expected": [24.0 + home, 20.0 + away], "line": [3.0, 44.5] if nfl else None,
                "final": None,
                # The home team's usual man is out, and somebody chose another one for the visitors.
                **({"passers": [
                    {"passer": "a2", "name": "Bo Backup", "points": -2.04, "others": [["a1", "Al First"], ["a2", "Bo Backup"]]},
                    {"passer": None, "name": None, "points": 0.02, "others": [["b1", "Cy Starter"]], "assumed": "b1"},
                ]} if nfl else {}),
            }
            for week, pairs in ((17, ((0, 1), (2, 3))), (18, ((1, 2), (3, 0)))) for i, (home, away) in enumerate(pairs)
        ],
        "errors": rng.normal(0, 9, (30, 2)).round(2).tolist(), "all_errors": [], "accuracy": accuracy, "changes": [],
        "input_names": ["Offence: per rush"], "inputs": {team: [0.1] for team in teams},
        "labels": {"off": "Offence: per rush", "def": "Defence: per rush"},
        "importance": [{"input": "Offence: per rush", "points": 0.5, "share": 1.0}],
        "record": {
            "trained_at": 1798700000000, "line": "60 rows", "through": "2026 Week 16", "seconds": 2.0, "settings": settings,
            "accuracy": accuracy[0], "previous": None,
        },
        "model": {"scores": 60, "from": "2025 Week 1", "to": "2026 Week 16", "average_points": 22.0, "trees": 700, "minLeaf": 4, "looksAt": 3, **settings},
        "rankings": {
            "rows": rows, "counts": {"offence": {"off": 1}, "defence": {"def": -1}}, "notes": [],
            "columns": {"Record": dict.fromkeys(teams, "8-8")},
            "yardsticks": [{
                "name": "Standings", "where": "standings", "note": "By win percentage.", "agreement": 0.4,
                "places": dict(zip(teams, (4, 2, None, 1))), "shown": dict(zip(teams, ("4", "2", "unranked", "1"))),
            }],
        },
    }
    if nfl:
        # Six, four, two and one games to come; of last season only the Super Bowl is listed.
        names = ("Wild Card", "Divisional", "Conference Championships", "Super Bowl")
        made["rounds"] = {season: [[19 + i, name, games] for i, (name, games) in enumerate(zip(names, sizes))] for season, sizes in (("2025", (0, 0, 0, 0)), ("2026", (6, 4, 2, 1)))}
        made["range_held"] = 0.8
        made["by_season"] = [{"Season": "2026", "This model": 7.0, "Betting line": 6.9, "League average": 8.0, "Games": 30}]
        made["calibration"] = [{"Average chance": 0.4, "Actually won": 0.5, "Games": 30}]
    return made


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class PhonePageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(
            ["node", str(ROOT / "tests" / "page_runner.mjs")], input=json.dumps({"nfl": league("nfl"), "college": league("college")}),
            capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr
        cls.results = json.loads(done.stdout)

    def test_a_game_under_way_is_shown_beside_its_prediction(self):
        page, lines, final, final_lines, ranking, survival, slept, failed, put_off = self.results["live"]
        for text in ("Live : 3rd quarter, 6:59 left 21.0 24.0 35% 65% 14 21", "Final , from ESPN, after overtime 23.0 26.0 35% 65% 23 20", "N1 14, N0 21, 3rd quarter, 6:59 left",
                     "are from before kickoff and don't follow the score", "Team N0, 21 so far", "Dotted lines: the live score", "waits for nflverse's results"):
            self.assertIn(text, page)
        # Both teams' points and the margin, dotted while live and solid once over.
        self.assertEqual((lines, final_lines), ([[2, 0], [1, 0]], [[0, 2], [0, 1]]))
        self.assertIn("Final score, from ESPN: N3 23, N2 20 (after overtime). It counts once nflverse has it.", final)
        # Neither counts as a result anywhere.
        for text in (page, final):
            self.assertNotIn("How it did", text)
            self.assertNotIn("finished", text.split("Abstract")[1].split("Season")[0])
        for text in (ranking, survival):
            self.assertNotIn("ESPN", text)
        self.assertIn("Live", slept)
        self.assertNotIn("3rd quarter", failed)
        self.assertIn("Final , from ESPN", failed)
        self.assertIn("Live scores aren't available right now.", self.results["live_news"][0])
        self.assertNotIn("Live scores aren't available", self.results["live_news"][1])
        self.assertIn("ESPN : postponed", put_off)
        self.assertNotIn("Score Team", put_off)
        # Only the league on screen is asked about.
        self.assertEqual({name for _, name, *_ in self.results["live_questions"]}, {"nfl"})
        self.assertRegex(self.results["live_bowls"], "Under way .* Gator Bowl.* Live : 3rd quarter.* Games to come")
        self.assertNotIn("Gator Bowl", self.results["live_bowls"].split("Games to come")[1].split("Finished this week")[0])

    def test_live_scores_only_where_they_belong(self):
        self.assertIn("No later games are scheduled.", self.results["final_bowl"])
        self.assertNotIn("The season is over.", self.results["final_bowl"])
        self.assertNotIn("3rd quarter", self.results["swapped"])
        # Pressed for the NFL, so its live scores are asked for too, and nothing else is.
        self.assertEqual(self.results["left"], [[["liveScores", "nfl", True]]] * 2)

    def test_college_teams_can_be_ranked_by_group(self):
        found = self.results["groups"]
        self.assertIn("SEC Team Rankings entering Week 17, 2026", found["sec"])
        self.assertIn("All top-division teams (60) Big Ten (4) SEC (4)", found["sec"])
        # The other groups aren't worked out before they are chosen, and then once.
        self.assertEqual((found["before"], found["asked"]), (0, ["all"]))
        self.assertIn("College Team Rankings entering Week 17, 2026", found["waiting"])
        self.assertIn("Predicting every pairing", found["waiting"])
        for text in ("We rank the 60 top-division teams", "The top team is School 0.", "AP poll, over the 25 teams in both, is 0.40", "1 to 25", "26 to 50", "51 to 60",
                     "The record is in all games.", "In 1,800 tested games of top-division teams, a team's score was off by 10.3 points on average. That is 1.3 points more than in the 420 games of SEC teams.",
                     "All top-division teams 1,800 10.3 SEC 420 9.0 Big Ten 400 11.0"):
            self.assertIn(text, found["all"])
        self.assertEqual(found["found"], [60, [1, True], [30, True], [0, False], [60, True]])
        during, after = found["updating"]
        self.assertIn("Updating this ranking with the newest results", during)
        self.assertIn("School 0", during)
        self.assertNotIn("Updating", after)
        self.assertIn("1 new result.", found["news"])
        self.assertIn("These teams couldn't be ranked: the phone is out of memory. Try again", found["failed"])
        self.assertIn("Big Ten Team Rankings entering Week 17, 2026", found["again"])
        self.assertIn("We rank the 4 Big Ten teams", found["again"])

    def test_the_refresh_button_says_what_it_brought(self):
        said = [said for said, _, _ in self.results["pressed"]]
        ends = ("2 new results.", "No new results, but other game data was updated.", "Nothing new.", "That was less than a minute ago. Try again in a minute.",
                "no connection, so this is the last good copy.", ", so this is the last good copy.")
        for (pressed, other), end in zip(said, ends, strict=True):
            self.assertTrue(pressed.endswith(end + " Source: nflverse . Refresh"), pressed)
            # The other league's line doesn't take it over.
            self.assertRegex(other, r"^Results checked [^.]*\. Source: \w+ \. Refresh$")
        self.assertIn("the server asked for a pause until", said[5][0])
        # It asked nothing else of the model: no training.
        self.assertEqual([others for _, _, others in self.results["pressed"]], [0] * 6)
        # The pages say when, and have no button. A failed check links to Settings.
        for i, (_, texts, _) in enumerate(self.results["pressed"]):
            for text in texts:
                self.assertIn("Results checked ", text)
                self.assertNotRegex(text, r"Refresh|new result")
                self.assertEqual("Try again in Settings" in text, i > 3)
        self.assertRegex(self.results["cut_off"], r"^Tried at .*: no connection, so this is the last good copy\. Source: nflverse \. Refresh$")
        # While it asks, it can't be pressed again.
        self.assertEqual(self.results["pressing"], [True, False, True, True])

    def test_each_league_has_three_pages_and_opens_on_the_scores(self):
        self.assertEqual(self.results["order"], ["Score Predictor", "Team rankings", "Survival report"])
        self.assertIn("NFL Score Predictor, Week 17, 2026", self.results["nfl"])
        self.assertIn("SEC Football Score Predictor, Week 17, 2026", self.results["college"])
        self.assertIn("NFL Survival Report for Week 17, 2026", self.results["nfl_report"])
        self.assertIn("SEC Football Survival Report for Week 17, 2026", self.results["sec_report"])
        for page in ("nfl", "college"):
            for part in ("This week's games", "Point distributions", "How good is it?", "Method"):
                self.assertIn(part, self.results[page])
            self.assertNotIn("Pick'em plan", self.results[page])
        for page in ("nfl_report", "sec_report"):
            for part in ("Pick'em plan", "pick'em settings", "Recommended picks in detail", "Method"):
                self.assertIn(part, self.results[page])
        for page in ("nfl", "college", "nfl_report", "sec_report", "nfl_ranking", "sec_ranking"):
            self.assertIn("Uses the model trained", self.results[page])
            for part in ("Training settings", " Train ", "in Settings"):
                self.assertNotIn(part, self.results[page])
        self.assertNotRegex(" ".join(str(text) for text in self.results.values()), "(?i)simulat")
        self.assertIn("SEC Team Rankings entering Week 17, 2026", self.results["sec_ranking"])
        self.assertIn("NFL Team Rankings entering Week 17, 2026", self.results["nfl_ranking"])
        self.assertIn("The biggest disagreement is Team N0, 3 places higher in the model.", self.results["nfl_ranking"])
        self.assertEqual(self.results["back"], [True, True, False])

    def test_the_quarterbacks_are_shown_and_can_be_changed(self):
        found = self.results["starters"]
        for text in ("N0 quarterback Al First Bo Backup Another backup", "Assumed: \u22122.0 points", "N1 quarterback Cy Starter (assumed) Another backup", "Your choice: no points",
                     "uses your choice until the game is over"):
            self.assertIn(text, found["text"])
        # Another one, and back to the one assumed. Each is followed by new predictions, never by training.
        self.assertEqual(found["asked"], [["chooseStarter", "17-0", 0, "a1"], ["report", "nfl"], ["chooseStarter", "17-0", 1, None], ["report", "nfl"]])
        # Nothing to choose once it has kicked off, in an earlier version's model, or in college.
        self.assertIn("N0 quarterback: Bo Backup", found["started"])
        self.assertNotIn("Al First", found["started"])
        for page in (found["old"], self.results["college"]):
            self.assertNotIn("quarterback:", page)
        self.assertIn("Predictions can now count who starts at quarterback", found["old"])
        self.assertIn("until then it predicts as before", found["old_settings"])
        # How the design was picked is said where the errors are, for the models that use it.
        said = "picked after an earlier design had failed on the 2024 to 2026 seasons"
        self.assertEqual([said in page for page in (found["text"], found["old"], self.results["college"])], [True, False, False])

    def test_only_the_button_trains(self):
        self.assertEqual(self.results["asked"].count("refresh"), 4)
        self.assertFalse({"train", "estimate"} & set(self.results["asked"]))
        self.assertIn("Games in Week 17", self.results["untrained"])
        for page in ("untrained", "untrained_ranking", "untrained_report"):
            self.assertIn("There is no model for Week 17 yet", self.results[page])
            self.assertIn("Train it in Settings", self.results[page])

    def test_the_pages_say_when_training_matters(self):
        nfl, college = self.results["stale"]
        self.assertIn("The training settings have changed since the model was trained. Train it in Settings", nfl.replace("  ", " "))
        self.assertIn("Results have changed since the model was trained. Train it in Settings", college.replace("  ", " "))

    def test_the_chosen_game_stays_chosen(self):
        first, figures, *after = self.results["graphs"]
        self.assertEqual(first, "Team N1 at Team N0.")
        self.assertEqual([name.split(",")[0] for name in figures], [
            "Chance of each score", "Chance of each winning margin"])
        self.assertIn("Team N1 above the axis and Team N0 below it", figures[0])
        self.assertEqual(after, ["Team N3 at Team N2."] * 3 + ["Team N1 at Team N0."])

    def test_the_graphs_agree_with_the_win_chance(self):
        points, margin = self.results["heights"]
        # Both teams' bars add up to the same height, so they share one scale.
        self.assertEqual(points[1], 0)
        self.assertGreater(points[0], 0)
        self.assertAlmostEqual(points[0], points[2])
        for said, team in zip(self.results["taps"], ("N1", "N0")):
            self.assertRegex(said or "", rf"{team} scores \d+ to \d+: [\d.]+%")
        shown = (margin[2] + margin[1] / 2) / sum(margin)
        self.assertIn(f"add up to its {100 * shown:.0f}% win chance", self.results["game"])
        self.assertIn("These chances rest on 30 past games", self.results["game"])

    def test_finished_games_and_empty_weeks(self):
        self.assertRegex(self.results["over"], "1 is finished, and the likelier team won [01]")
        self.assertRegex(self.results["over"], r"Points Wins Final .*? 10 31 ")
        self.assertIn("SEC Football Score Predictor, Week 18, 2026", self.results["gap"])
        self.assertIn("There are no SEC games in Week 17", self.results["gap"])
        self.assertIn("No more games are listed this season.", self.results["none"])

    def test_past_weeks_show_what_was_predicted_beside_the_result(self):
        week, summary, super_bowl, graphs, now, reset = self.results["weeks"]
        self.assertIn("NFL Score Predictor, Week 16, 2026", week)
        self.assertIn("We test the model on 2 NFL games from Week 16", week)
        self.assertIn("the likelier team won 1.", week)
        self.assertIn("settings the model was trained with: 8 games back", week)
        self.assertIn("A dash means there is no stored prediction", week)
        # Off by 6, 10, 14 and 6 points; the game without a prediction doesn't count.
        self.assertRegex(summary, r"Games 2 2 .* 9\.0 9\.0 .* 1 \(50%\) 1 \(50%\)")
        self.assertIn("NFL Score Predictor, Playoffs, 2025", super_bowl)
        self.assertIn("The likelier team won.", super_bowl)
        self.assertIn("the 25 games tested before this one", super_bowl)
        # The actual result is marked for both teams and the margin, even beyond any past error.
        self.assertEqual(graphs, [2, 1])
        self.assertEqual(now, reset)

    def test_opponents_of_earlier_seasons_have_names(self):
        self.assertEqual(self.results["names"], {"700": "New name", "2628": "TCU", "901": "Other"})

    def test_no_home_edge_in_the_bowls(self):
        home, away = self.results["even"]
        self.assertAlmostEqual(home, 0.5)
        self.assertAlmostEqual(away, 0.5)

    def test_an_earlier_versions_model_is_not_described_as_this_ones(self):
        self.assertIn("trained by an earlier version of the app", self.results["aged"])
        self.assertNotIn("decision trees", self.results["aged"])
        self.assertIn("decision trees", self.results["weeks"][0])

    def test_the_playoffs_are_in_the_selector(self):
        options = self.results["playoff_options"]
        at = options.index("Playoffs")
        self.assertEqual(options[at - 1:at + 5], ["Week 18", "Playoffs", "Wild Card", "Divisional", "Conference Championships", "Super Bowl"])
        before, final, last, middle, after = self.results["playoffs"]
        self.assertIn("NFL Score Predictor, Playoffs, 2026", before)
        self.assertRegex(before, r"Wild Card 6 games, teams to be decided Divisional 4 games, teams to be decided Conference Championships 2 games, teams to be decided Super Bowl 1 game, teams to be decided")
        self.assertIn("On 1 playoff game from the 2025 season", before)
        self.assertIn("NFL Score Predictor, Super Bowl, 2026", final)
        self.assertNotIn("4 games, teams to be decided", final)
        # Last season's: played, so nothing is left to be decided.
        self.assertIn("NFL Score Predictor, Playoffs, 2025", last)
        self.assertIn("We test the model on 1 NFL playoff game from the 2025 season", last)
        self.assertRegex(last, r"Final Super Bowl Team N1 vs Team N0 .*50")
        self.assertNotIn("to be decided", last)
        # It opens on the playoffs, with the games known so far beside those that aren't.
        self.assertIn("NFL Score Predictor, Playoffs, 2026", middle)
        self.assertRegex(middle, r"Wild Card Team .* Divisional Team .* 3 games, teams to be decided Conference Championships 2 games")
        self.assertIn("We predict 3 NFL playoff games.", middle)
        self.assertIn("The season is over.", after)
        self.assertNotIn("to be decided", after)

    def test_one_failing_game_or_part_leaves_the_rest(self):
        one, every = self.results["broken"]
        scores, rankings, survival, settings = one
        self.assertIn("The win chances couldn't be worked out.", scores)
        self.assertIn("We predict 1 NFL game in Week 17.", scores)
        self.assertRegex(scores, r"How good is it\?.*Method")
        self.assertIn("The model beside the actual ranking", rankings)
        # The plan needs every game, so it can't be made, and says why.
        self.assertIn("The pick'em plan couldn't be shown: Scores and errors must be ordinary point values.", survival)
        self.assertIn("Each team only once a season", survival)
        self.assertIn("NFL model and training", settings)
        scores, rankings, survival, settings = every
        self.assertEqual(scores.count("The win chances couldn't be worked out."), 2)
        self.assertRegex(scores, r"Season .* Week .*How good is it\?.*Method")
        self.assertIn("The model beside the actual ranking", rankings)
        self.assertIn("couldn't be shown", survival)
        self.assertIn("NFL model and training", settings)
        for text in (*one, *every):
            self.assertNotIn("This page couldn't", text)

    def test_between_two_playoff_rounds(self):
        self.assertIn("Week 17 is over, and the Wild Card matchups aren't out yet.", self.results["between"][0])
        self.assertIn("The season is over.", self.results["between"][1])

    def test_the_bowls_and_playoffs(self):
        page, survival, again = self.results["bowls"]
        self.assertIn("College Football Score Predictor, Bowls and Playoffs, 2026", page)
        self.assertIn("We predict 4 bowl and playoff games", page)
        ahead, over = page.split("1 Games to come")[1].split("How it did")[0].split("Awaiting results")
        for name in ("Gator Bowl", "Playoff semifinal, Rose Bowl", "Liberty Bowl", "Teams to be decided"):
            self.assertIn(name, ahead)
        self.assertNotIn("Citrus Bowl", ahead)
        awaiting, over = over.split("Finished this week")
        self.assertIn("Sun Bowl", awaiting)
        self.assertIn("Citrus Bowl", over)
        self.assertNotIn("Sun Bowl", over)
        for name in ("Gator Bowl", "Citrus Bowl"):
            self.assertEqual([name in page.split("Point distributions")[0] for page in self.results["shown"]], [name == "Gator Bowl", name == "Citrus Bowl"])
        self.assertIn("Your pick'em season ended with Week 13.", survival)
        self.assertEqual(again, page)

    def test_which_college_games_are_predicted(self):
        predicted, regular, bowls, names = self.results["postseason"]
        self.assertEqual(predicted, [True, True, True, False, True, False])
        self.assertIsNone(regular)
        self.assertEqual([(game["bowl"], game["final"], game.get("seen"), game["expected"]) for game in self.results["looked_back"]],
                         [(None, None, None, None), ("Playoff first round", [7, 3], 30, [20, 10])])
        self.assertEqual([(row["round"], row["games"], row["kickoff"] is None) for row in bowls["undecided"]],
                         [("Playoff quarterfinal", 3, True), ("Playoff semifinal", 2, False), ("Playoff final", 1, True)])
        self.assertEqual(names, ["Playoff quarterfinal, Rose Bowl", "Playoff final", "Playoff first round", "Las Vegas Bowl"])

    def test_a_damaged_saved_piece_does_not_hide_the_rest(self):
        self.assertEqual(self.results["unreadable"], [["first", "third"], True, None])

    def test_a_failed_read_is_not_an_empty_one(self):
        saved = {"history_games": 12, "half_life_games": 10, "train_seasons": 5}
        once, longer, after = self.results["moment"]
        self.assertEqual([once, after], [{"settings": saved, "lost": False}] * 2)
        self.assertTrue(longer["lost"])
        self.assertEqual(self.results["rows"], [None, [1, 2]])
        self.assertIn("Saving would replace yours", self.results["lost"])
        self.assertEqual(self.results["recovered"], [None, True, True, None, [[7]], False])
        self.assertEqual(self.results["confirmed"], [[[8]], True, False, [[8]], {"etag": "same", "rows": [[8]], "version": 1}])

    def test_the_app_has_its_own_settings(self):
        page, before, chosen, *rest = self.results["settings"]
        for name in ("Settings", "Match phone", "Light", "Dark", "NFL model and training", "College model and training", "Results checked"):
            self.assertIn(name, page)
        self.assertEqual(page.count("Training settings"), 2)
        self.assertEqual([before, chosen, *rest], ["phone", "dark"] + [True] * 8)
        # The gear leaves the league as it is.
        self.assertEqual(self.results["bars"], [["page", "false", "false"], ["page", "false", "true"], ["false", "page", "true"]])

    def test_one_training_at_a_time(self):
        self.assertEqual(self.results["waiting"], [True, True, True, True, False])

    def test_trying_out_settings(self):
        offer, found, filled, cleared = self.results["trials"]
        self.assertIn("This will take about 80 seconds on this phone: one forest for each of 120 past weeks.", offer)
        self.assertIn("Points off per team on the 400 games that every trial predicted.", found)
        self.assertRegex(found, r"20 games back 7\.30 7\.70 10 games back 7\.49 7\.50 24 games back \(current\) 7\.50 7\.60 Betting line 7\.20 League average 7\.90 7\.80")
        self.assertIn("2026 is held back as a check", found)
        self.assertIn("Better in the earlier seasons, but not in 2026", found)
        self.assertIn("No clear difference: chance alone can explain it, so there is no reason to change your settings.", found)
        self.assertIn("widened for the 7 other settings tried", found)
        self.assertIn("1 kept trial came before a past result or the model changed, so it isn't compared.", found)
        self.assertIn("\u22120.20 \u00b1 0.10", found)
        self.assertIn("Save them, then press Train", filled)
        self.assertNotIn("20 games back", cleared)
        # Nothing was trained or saved.
        wanted = {"history_games": 24, "half_life_games": 6, "train_seasons": 3}
        self.assertEqual(self.results["trial_questions"], [
            ["estimate", "nfl", wanted], ["estimate", "nfl", wanted], ["backtest", "nfl", wanted], ["forgetTrials", "nfl", None],
        ])

    def test_searching_for_the_best_settings(self):
        unfinished, offer, found = self.results["search"]
        self.assertIn("Best so far, from an unfinished search.", unfinished)
        self.assertIn("press Optimize again to finish", unfinished)
        self.assertIn("about 80 seconds on this phone: 20 trials", offer)
        self.assertIn("Best settings found. 16 games back, for 2026 Week 1 to 2026 Week 16, after 3 trials.", found)
        self.assertIn("within what chance alone can do, so there is no reason to change your settings", found)
        self.assertRegex(found, r"Best found 7\.52 7\.50 Current, the defaults: 24 games back 7\.60 7\.49")
        self.assertIn("\u22120.08 \u00b1 0.10", found)
        self.assertIn("flatters the best settings", found)
        self.assertIn("Trial 4 of 20. Best so far: 7.51 points off with 16 games back. About 42 seconds left.", self.results["search_progress"])
        self.assertNotIn("is being trained", self.results["search_page"])
        # Nothing was trained or saved.
        names = [name for name, *_ in self.results["search_questions"]]
        self.assertEqual(names, ["estimateSearch", "estimateSearch", "optimize"])
        wanted = self.results["search_questions"][-1][2]
        self.assertEqual((wanted["budget"], wanted["earlier"], wanted["from"][0]), (20, False, wanted["to"][0]))

    def test_january_bowls_have_their_own_year_and_name_the_season(self):
        december, across, january, now = self.results["new_year"]
        self.assertIn("Predictor, Bowls, Dec 20, 2025 StockPig", december)
        self.assertIn("from Dec 20, 2025, predicted", december)
        self.assertIn("Predictor, Bowls, Dec 30 to Jan 2, 2026 (2025 season) StockPig", across)
        self.assertIn("from Dec 30 to Jan 2, 2026, in the 2025 season, each predicted", across)
        self.assertIn("Predictor, Bowls, Jan 19, 2026 (2025 season) StockPig", january)
        self.assertIn("from Jan 19, 2026, in the 2025 season, predicted", january)
        # In the selector too, where the season stands beside it.
        self.assertRegex(january, r"Season 2026 2025 Week .*Bowls, Dec 20 Bowls, Dec 30 to Jan 2, 2026 Bowls, Jan 19, 2026")
        self.assertIn("Predictor, Bowls, Jan 2, 2027 (2026 season) StockPig", now)
        self.assertIn("from Jan 2, 2027, predicted", now)

    def test_the_licences_can_be_read_in_the_settings(self):
        before, opened, closed, again = self.results["licences"]
        self.assertIn("CC BY 4.0", before)
        self.assertNotIn("SIL OPEN FONT LICENSE", before)
        self.assertIn("SIL OPEN FONT LICENSE Version 1.1", opened)
        self.assertEqual(again, opened)

    def test_winners_are_shown_beside_the_error_but_not_used(self):
        by_trial, tapped, by_setting, text, old = self.results["graphs_of_search"]
        error, winners = by_trial
        self.assertEqual([error[0], winners[0]], [
            "Points off per team for each of 3 trials, from 7.51 to 7.70", "Share of winners picked for each of 3 trials, from 64.0% to 70.0%"])
        # The same trials line up; the lowest error is marked in both, not the most winners. Only the error has a best so far.
        self.assertEqual(error[1:4], winners[1:4])
        self.assertEqual([len(dots) for dots in error[1:]], [1, 1, 1, 1])
        self.assertEqual(winners[4], [])
        trial, current, found = (dots[0] for dots in winners[1:4])
        self.assertLess(current, trial)
        self.assertLess(trial, found)
        self.assertIn("Trial 1: 24 games back. 7.60 points off per team, 66.0% of winners picked.", tapped)
        self.assertNotIn("doesn't show the effect of this setting alone", tapped)
        # By games back: 16, 24 and 30.
        trial, current, found = (dots[0] for dots in by_setting[1][1:4])
        self.assertLess(found, current)
        self.assertLess(current, trial)
        self.assertEqual(by_setting[0][4], [])
        self.assertIn("doesn't show the effect of this setting alone", text)
        self.assertIn("One game is 0.5 percentage points of winners, so a small gap between dots is only a few games. The table above compares", text)
        self.assertRegex(text, r"Winners picked: .* Best found 65\.0% 64\.0% Current, the defaults 66\.0% 63\.0% Best against current, in percentage points \u22121\.0 \u00b1 3\.1 \+1\.0 \u00b1 n/a Games 240 530")
        # Missing, not zero.
        self.assertIn("This search is from before the app counted the winners picked.", old)
        self.assertNotIn("of winners picked for", old)
        self.assertNotIn(" 0.0%", old)
        self.assertRegex(old, r"All trials .* 24 games back 7\.60 \u2013")

    def test_a_long_run_says_how_long_and_waits_for_a_yes(self):
        text, runs = self.results["offer"]
        self.assertIn("This will take about 80 seconds on this phone", text)
        self.assertEqual(runs, 0)
        settings, page = self.results["progress"]
        self.assertIn("5 of 61 forests grown", settings)
        self.assertIn("Stop", settings)
        self.assertIn("The first model is being trained.", page)
        settings, page, busy = self.results["after"]
        self.assertIn("Trained in", settings)
        self.assertIn("Pick'em plan", page)
        # The screen may sleep again.
        self.assertEqual(busy[-2:], [True, False])

    def test_a_stopped_run_or_failed_check_keeps_the_last_good_report(self):
        stopped, failed, busy, page = self.results["stopped"]
        self.assertIn("Training stopped. The model in use hasn't changed", stopped)
        self.assertIn("enough free memory for this. The model in use hasn't changed", failed)
        self.assertIn("Point distributions", page)
        # The screen may sleep again.
        self.assertEqual(busy[-2:], [True, False])
        self.assertIn("The last check didn't work (no connection), so this is the last good copy", self.results["offline"][1])
        self.assertIn("Point distributions", self.results["offline"][0])
        self.assertIn("There is no schedule yet", self.results["damaged"])

    def test_stop_works_before_the_time_is_known(self):
        self.assertEqual(self.results["early"], [[False, False, False, True, True]] * 2)

    def test_the_change_in_error_agrees_with_the_figures_shown(self):
        self.assertEqual(self.results["compared"], [
            "The last training left the average error at 7.48 points.",
            "The last training made the average error 0.01 points lower (better): 7.49 before, 7.48 now.",
            "The last training made the average error 0.30 points higher (worse): 7.20 before, 7.50 now.",
        ])

    def test_a_game_cannot_be_picked_after_kickoff(self):
        # Two seconds before, one second before, just after.
        self.assertEqual(self.results["kickoff"], ["Week 17", "Week 17", "Week 18"])

    def test_nothing_is_called_certain(self):
        text = self.results["sure"]
        self.assertIn("probability over 99.9%", text)
        self.assertNotRegex(text, r"\b100(\.0)?%[^\d]*(Alive|Wins)|probability 100|\b100\.0%")


if __name__ == "__main__":
    unittest.main()
