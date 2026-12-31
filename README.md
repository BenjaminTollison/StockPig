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
at the time beside the real result.

Each past week is predicted from only the weeks before it, and those errors are the source
of the win chances. The page shows them beside the betting line and the league average. In the
2024 to 2026 seasons up to Week 16 (810 games) it was off by 7.5 points a team, against 7.9
for the league average and 7.2 for the betting line.

Schedules, results, betting lines and plays come from
[nflverse](https://github.com/nflverse/nflverse-data) and are kept in `data/nflverse/`.
`nfl_model.py` has the calculations and `nfl_data.py` the downloads.

### Pick'em Planners and Settings

The NFL and College menus each have their own pick'em planner, and each planner page has a
**Pick'em settings** box for that league: first and last week, which weeks need two picks,
and whether a team can be used only once. Settings are saved on this computer in
`data/settings/`. The defaults are Weeks 1–13 with two picks in Weeks 1, 6 and 7 for college,
and Weeks 1–18 with one pick a week for the NFL. NFL plans cover the regular season only.

`pickem.py` finds the best plan exactly, for either league.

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

Generated historical feature data is stored locally under:

```text
data/feature_store/
```

This allows later runs to reuse previously built features instead of recalculating the full historical dataset.

## Tests

```bash
uv run python -m unittest discover tests
```

## Data

StockPig uses college football data provided through **SportsDataverse**. Only the
columns it needs are downloaded, and each season is kept under
`data/sportsdataverse/`. Finished seasons are not downloaded again; the current season
is refreshed when the published file changes.

If SportsDataverse corrects games you have already used, stop the app, delete
`data/sportsdataverse/` and `data/feature_store/`, and start it again. Both are rebuilt
on the next report; the second holds features calculated from the old numbers.

Model outputs are analytical estimates, not sportsbook odds or guarantees of game outcomes.

## Development Status

StockPig is an actively developed personal analytics project. Features, model behavior, and interfaces may change as the project evolves.

## License

See [`LICENSE`](LICENSE) for license information.