# StockPig

<p align="center">
  <img src="assets/StockPig-logo.png" alt="StockPig logo" width="160">
</p>

**StockPig** predicts NFL and college football scores, ranks the teams and plans survival-pool
picks. It comes as an Android app, and as a desktop app in the browser, made with Streamlit.

The name is a combination of **Stockfish**, the chess engine, and **pigskin**.

## What it does

- **Score Predictor**: each game's predicted score, win chances and score ranges, for the NFL
  and for SEC games, and after the regular season for every college bowl and playoff game
- **Live scores** of games under way beside their predictions, in the Android app
- **Team rankings** from the predicted scores against every other team: the NFL, all of top-division
  college football, or one conference
- **Survival report**: the best pick for every week of the season, with your pool's rules
- **Past weeks**: what would have been predicted from earlier games only, beside the real scores
- **Your own settings**: how far back the model learns from, with a backtest and a search for
  the settings that would have been closest

A prediction for a week only uses games played before it. The figures are estimates, not
sportsbook odds or a promise of any result.

## Install the Android app

1. Uninstall any test build of StockPig first: Android refuses the release over it, because
   the two are signed with different keys. This also removes its trained models and settings.
2. Download the `.apk` file from the [releases page](https://github.com/BenjaminTollison/StockPig/releases)
   on your phone and open it. Android asks the first time whether your browser or file manager
   may install apps.
3. Open StockPig, tap the gear and press **Train** for each league you want.

It needs Android 7 or newer, with Android System WebView or Chrome up to date. The phone does all the work itself: there is no account and no
server of ours, and models and settings stay on the phone. While open it downloads new results
from GitHub, and college polls and live scores from ESPN, who can see the phone's IP address as with
any download. Refresh, in Settings, checks at once. It also works offline with what it has. [`android/README.md`](android/README.md) has more, and how to build it.

## Run the desktop app

### Requirements

- Python **3.12 to 3.14**
- [`uv`](https://docs.astral.sh/uv/) recommended for environment management

Clone the repository:

```bash
git clone https://github.com/BenjaminTollison/StockPig.git
cd StockPig
```

Create and synchronize the environment:

```bash
uv sync
```

Run the app:

```bash
uv run streamlit run app.py
```

PyTorch is optional. Only the Monte-Carlo Cross-Check page and the fantasy-football models use it:
`uv sync --extra torch`, or `uv sync --extra amd-gfx1201` for an AMD `gfx1201` card with ROCm.

## Main Tools

### NFL Scores

Predicted scores, win chances and score ranges for every game of an NFL week, regular
season and playoffs, back to 2010. Pick a past week to see what would have been predicted
at the time beside the real result. The phone app also lists the playoffs of the season under
way before the teams are known, all rounds together or one by one.

Each past week is predicted from only the weeks before it, and those errors are the source
of the win chances. The page shows them beside the betting line and the league average. In the
2024 to 2026 seasons up to Week 16 (810 games) it was off by 7.4 points a team, against 7.9
for the league average and 7.2 for the betting line. That may flatter it a little: the way
quarterbacks count was picked after an earlier design had failed on those same seasons.

The page also assumes who starts at quarterback: the first healthy passer on the depth chart. When he
isn't the one behind the team's recent games, the difference between their ratings is added to the
prediction. Pick another quarterback in an opened game and the prediction changes at once.
`quarterbacks.py` has the rules.

Schedules, results, betting lines, plays, depth charts and injury reports come from
[nflverse](https://github.com/nflverse/nflverse-data) and are kept in `data/nflverse/`.
`nfl_model.py` has the calculations and `nfl_data.py` the downloads.

### College Scores

The college model learns from the games of every top-division team, including those against
lower divisions, and predicts SEC games and every bowl. Beside each team's recent play it reads
how many points each side would be expected to score, from past scores adjusted for the
opponents. In the 473 tested SEC and bowl games of the 2024 to 2026 seasons it was off by 9.0
points a team, against 11.8 for the league average.

### Pick'em Planners and Settings

The NFL and College menus each have their own pick'em planner, and each planner page has a
**Pick'em settings** box for that league: first and last week, which weeks need two picks,
and whether a team can be used only once. Settings are saved on this computer in
`data/settings/`. The defaults are Weeks 1–13 with two picks in Weeks 1, 6 and 7 for college,
and Weeks 1–18 with one pick a week for the NFL. NFL plans cover the regular season only.

`pickem.py` finds the best plan exactly, for either league.

### Blood

The Blood (0.0.28) code in `blood/` has two jobs. Python stays the reference for both,
and the tests compare the two.

- `blood/stockpig.wasm` plans pick'em seasons and works out win chances and score distributions for
  either league, and grows the random forests. It is made for the phone app, which has no Python. `python blood/build.py` rebuilds it.
- `python blood/build.py --native` builds an optional library for this computer that runs the NFL
  model's team form, ratings and win chances. Without it, the same steps run in Python.

Median times on one laptop, with the same answers from both. They cover the calculation only, not
loading data or, for Blood, starting the engine. "Plan and win chances" means both plans (whole season
and goal week), every team's win chance, and for Blood also the first week's score ranges:

| Step | Python | Blood |
|---|---|---|
| NFL plan and win chances from Week 1 (272 games) | 40 ms | 3.8 ms |
| NFL plan and win chances from Week 10 | 24 ms | 2.3 ms |
| College plan and win chances from Week 7 | 17 ms | 0.6 ms |
| NFL team form and ratings | 20 ms | 12-13 ms |
| Checking past NFL win chances | 6.3 ms | 2.8 ms |
| Whole NFL forecast | 103 ms | 92-99 ms |

Adding up plays stays in Python: preparing the data for Blood takes as long as the work itself.

### Survival Report

The best plan for the season, and one for getting through to a week you choose, each from the
current week on. It keeps to the teams already used and the weeks that need two picks, shows
the score distributions of the recommended games, and can replay an earlier week. The desktop
version can be printed.

### Team Rankings

Each team's average predicted result against every other team, played at both homes: the NFL, every
top-division college team, or any one conference, with the SEC shown first. The page also says how far off
the model has been in each conference's past games.

## Project Layout

| Where | What |
|---|---|
| `app.py`, `pages/` | the desktop app |
| `nfl_data.py`, `nfl_model.py`, `nfl_report.py` | the NFL's data, model and report |
| `cfb_data.py`, `predictor_core_gpu.py`, `college_report.py` | the same for college (no GPU needed, despite the name) |
| `score_outcomes.py`, `pickem.py`, `rankings.py` | win chances, plans and rankings for both |
| `training.py`, `held_out.py`, `backtest.py`, `optimize.py` | training, testing on past weeks and searching for settings |
| `android/` | the phone app |
| `blood/` | the calculations shared with the phone |
| `fantasy_football/`, `fantasy_transformer.py` | an unfinished fantasy-football model |
| `tests/` | the tests |

## Training

Each league has its own training settings, in a box on every page of its tab. College: how
many games to look back and the first season to learn from. NFL: how many games to look
back, how fast old games fade and how many earlier seasons to learn from. Settings are kept
in `data/settings/`.

**Nothing trains until you press Train.** The trained model, its held-out errors and its
accuracy are saved in `data/models/` (the last 12 per league) and used by every page, also
after a restart. A page says when its model was trained and what has changed since: new
results, corrected scores or different settings. A model is never used for a week whose
results it has already seen, so an earlier week needs its own.

The phone app's Settings can also backtest other settings: it predicts the same past games with
them and compares the errors, without touching the model. `backtest.py` is the reference for
those figures. Optimize searches for the settings with the smallest error in a chosen time frame,
with a Gaussian process and expected improvement; `optimize.py` is its reference.
It also shows how often each trial's likelier team won, which has no part in the search.

## Tests

```bash
uv run python -m unittest discover tests
```

## Data

College football data comes from **SportsDataverse** and NFL data from **nflverse**. Only
the columns StockPig needs are kept, under `data/sportsdataverse/` and `data/nflverse/`.

While a page is open, new data loads by itself. Each file's server is asked at most once
every five minutes whether the file has changed, however many pages are open, and less often
after it refuses. A file is downloaded only when it has changed, and finished seasons aren't
checked again. Offline, the copies on disk are used.

If a finished season is corrected, stop the app, delete that league's data folder and start
it again. The page then says how many scores were corrected since you trained.

## License

StockPig is under the [MIT License](LICENSE). The parts it includes have their own:

- **Football data**: [nflverse](https://github.com/nflverse/nflverse-data) and
  [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data), both
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). StockPig keeps only the columns it
  needs and adds plays up by team and game.
- **KaTeX**: MIT. Its fonts: SIL Open Font License 1.1.
- **hyparquet** and **fzstd**, in the phone app: MIT.
- **Blood**, the language of the calculation engine: MIT, with its own third-party notices.

All the texts are in [`licenses.txt`](android/app/src/main/assets/licenses.txt), which the phone
app shows under Licences in Settings.
