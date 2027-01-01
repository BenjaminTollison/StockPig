# StockPig

<p align="center">
  <img src="assets/StockPig-logo.png" alt="StockPig logo" width="160">
</p>

**StockPig** is a Streamlit app that predicts NFL and college football scores. The college side covers SEC score prediction, weekly team rankings, and pick'em survival planning.

The name is a combination of **Stockfish**, the chess engine, and **pigskin**.

## What StockPig Does

StockPig brings these tools into one app:

- **NFL scores**, win chances and score ranges for every week

- **Score prediction** for SEC matchups
- **Win probabilities** from the model's errors on held-out games
- **Weekly SEC rankings**
- **Pick'em optimization**
- **Season survival planning**
- **Historical week replay** to see what the model would have recommended at an earlier point in the season
- **Printable survival reports** with rankings, recommended picks, score predictions, and score distributions

The project is designed so predictions for a selected week only use information that would have been available before that week.

## Quick Start

### Requirements

- Python **3.12+**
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

## GPU Acceleration

PyTorch is optional. The survival planner, score predictor, pick'em and ranking tools
don't use it. The Monte-Carlo Predictor page uses it when installed, and the
fantasy-football models need it.

For the AMD Radeon `gfx1201` / ROCm environment used during development:

```bash
uv sync --extra amd-gfx1201
```

For a standard PyTorch environment:

```bash
uv sync --extra torch
```

## Main Tools

### NFL Scores

Predicted scores, win chances and score ranges for every game of an NFL week, regular
season and playoffs, back to 2010. Pick a past week to see what would have been predicted
at the time beside the real result. The phone app also lists the playoffs of the season under
way before the teams are known, all rounds together or one by one.

Each past week is predicted from only the weeks before it, and those errors are the source
of the win chances. The page shows them beside the betting line and the league average. In the
2024 to 2026 seasons up to Week 16 (810 games) it was off by 7.5 points a team, against 7.9
for the league average and 7.2 for the betting line.

Schedules, results, betting lines and plays come from
[nflverse](https://github.com/nflverse/nflverse-data) and are kept in `data/nflverse/`.
`nfl_model.py` has the calculations and `nfl_data.py` the downloads.

### College Scores

The college model learns from the games of every top-division team, including those against
lower divisions, and predicts SEC games and every bowl. Beside each team's recent play it reads
how many points each side would be expected to score, from past scores adjusted for the
opponents. On the SEC games of 2026, which played no part in choosing it, it was off by 9.0
points a team, against 10.4 for the earlier model that had learned from SEC games only.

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
  either league. It is made for the phone app, which has no Python. `python blood/build.py` rebuilds it.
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

### SEC Survival Planner

The primary planning workflow combines rankings, score predictions, win probabilities, and pick'em optimization into one report.

It can:

- Plan from the current week through the end of the season
- Optimize for a shorter target survival week
- Respect previously used teams and double-pick weeks
- Replay earlier weeks using only information available at that point
- Show score distributions for recommended matchups
- Export a print-friendly report

### Score Predictor

Estimates matchup scores and converts those predictions into score distributions and win probabilities.

### SEC Weekly Rankings

Ranks SEC teams using recent offensive and defensive performance.

### Pick'em Optimizer

Finds a season-long sequence of SEC picks while accounting for team reuse restrictions and required double-pick weeks.

## Project Layout

```text
StockPig/
├── app.py
├── pages/
│   ├── home.py
│   ├── survival_planner.py
│   ├── score_predictor_gpu.py
│   ├── pickem_optimizer_gpu.py
│   └── sec_ranking.py
├── cfb_data.py          # downloads and keeps the season data
├── predictor_core_gpu.py
├── score_outcomes.py    # exact score and win probabilities
├── stat_processing.py
├── tests/
├── assets/
├── fantasy_football/
├── pyproject.toml
└── uv.lock
```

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

Model outputs are analytical estimates, not sportsbook odds or guarantees of game outcomes.

## Development Status

StockPig is an actively developed personal analytics project. Features, model behavior, and interfaces may change as the project evolves.

## License

See [`LICENSE`](LICENSE) for license information.