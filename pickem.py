"""Pick'em rules and the best season plan, for any league.

A league's rules are saved in data/settings/ and edited on its own pick'em pages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from score_outcomes import percent
from scipy.optimize import linear_sum_assignment

log = logging.getLogger(__name__)

SETTINGS_DIR = Path(__file__).resolve().parent / "data" / "settings"
# Plans whose log-probabilities differ by less than this are equally good; the rest
# is floating-point noise.
TIE_TOLERANCE = 1e-9
# Floating-point noise in one total.
NOISE = 1e-12
# A 0% chance counts as this while comparing plans, so that a plan needing one is still
# listed (worst of all, and reported as 0%) and the rest of its picks stay sensible.
MIN_PROBABILITY = 1e-9


# =============================================================================
# Rules
# =============================================================================

@dataclass(frozen=True)
class Rules:
    first_week: int
    last_week: int
    double_weeks: tuple[int, ...] = ()
    # A team can be picked only once all season.
    once_only: bool = True

    def __post_init__(self):
        if not 1 <= self.first_week <= self.last_week:
            raise ValueError("The last week can't be before the first week.")
        if any(not self.first_week <= week <= self.last_week for week in self.double_weeks):
            raise ValueError("Two-pick weeks must be inside the season.")
        object.__setattr__(self, "double_weeks", tuple(sorted(set(self.double_weeks))))

    @property
    def weeks(self) -> list[int]:
        return list(range(self.first_week, self.last_week + 1))

    def picks(self, week: int) -> int:
        return 2 if int(week) in self.double_weeks else 1

    def picks_between(self, start: int, end: int) -> int:
        """Picks needed from ``start`` to ``end``, both included."""
        return sum(self.picks(week) for week in self.weeks if int(start) <= week <= int(end))

    def describe(self) -> str:
        text = f"Weeks {self.first_week} to {self.last_week}, one team per week"
        if self.double_weeks:
            text += ", two in Week" + ("s " if len(self.double_weeks) > 1 else " ")
            text += ", ".join(map(str, self.double_weeks))
        return text + (
            ". Each team can be used once all season." if self.once_only
            else ". Teams can be used again."
        )


DEFAULTS = {
    "college": Rules(1, 13, (1, 6, 7)),
    "nfl": Rules(1, 18),
}


def load_rules(league: str) -> Rules:
    path = SETTINGS_DIR / f"pickem_{league}.json"
    try:
        saved = json.loads(path.read_text())
        return Rules(
            int(saved["first_week"]), int(saved["last_week"]),
            tuple(int(week) for week in saved["double_weeks"]), bool(saved["once_only"]),
        )
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("Ignoring unreadable pick'em settings in %s (%s).", path, error)
    return DEFAULTS[league]


def save_rules(league: str, rules: Rules) -> None:
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = SETTINGS_DIR / f"pickem_{league}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(rules), indent=2) + "\n")
    temporary.replace(path)


# =============================================================================
# Best plan
# =============================================================================

class _Season:
    """Log win chances as a table: one row per pick to make, one column per team."""

    def __init__(self, probabilities: pd.DataFrame, rules: Rules, weeks: list[int], used: set):
        self.weeks = weeks
        self.rules = rules
        teams = list(dict.fromkeys(probabilities["team_id"]))
        self.column = {team: number for number, team in enumerate(teams)}
        self.slots = [week for week in weeks for _ in range(rules.picks(week))]
        self.gain = np.full((len(self.slots), len(teams)), -np.inf)
        self.game: dict[tuple[int, int], object] = {}
        # Each week's teams, likeliest first and equal ones by name.
        self.choices: dict[int, list[int]] = {}
        for week in weeks:
            rows = (
                probabilities[probabilities["week"] == week]
                .sort_values(["win_probability", "team"], ascending=[False, True])
                .drop_duplicates("team_id")
            )
            rows = rows[~rows["team_id"].isin(used)] if rules.once_only else rows
            self.choices[week] = [self.column[team] for team in rows["team_id"]]
            chances = np.log(rows["win_probability"].astype(float).clip(MIN_PROBABILITY, 1.0))
            for team, game, chance in zip(self.choices[week], rows["game_id"], chances):
                self.game[week, team] = game
                self.gain[[slot == week for slot in self.slots], team] = chance
        self.teams = teams

    def best(self, gain: np.ndarray, floor: float = -math.inf, enough: float = math.inf) -> float:
        """The best total for this table, or -inf if some pick can't be made or it is below ``floor``.

        A total of ``enough`` or more is returned as soon as one is found, best or not.
        """
        try:
            rows, columns = linear_sum_assignment(gain, maximize=True)
        except ValueError:
            return -math.inf
        if len(rows) < len(self.slots):
            return -math.inf
        bound = float(gain[rows, columns].sum())
        if bound < floor:
            return -math.inf
        # Two picks can't be the two sides of one game: try again without each side.
        for slot in range(1, len(self.slots)):
            week, one, two = self.slots[slot], columns[slot - 1], columns[slot]
            if self.slots[slot - 1] == week and self.game[week, one] == self.game[week, two]:
                # Nothing below here can beat the bound, so reaching it ends the search.
                enough = min(enough, bound - NOISE)
                total = -math.inf
                for team in (one, two):
                    without = gain.copy()
                    without[slot - 1:slot + 1, team] = -np.inf
                    total = max(total, self.best(without, max(floor, total + NOISE), enough))
                    if total >= enough:
                        break
                return total
        return bound

    def legal(self, week: int) -> list[tuple[int, ...]]:
        """Every way to fill this week, likeliest teams first and equal ones by name."""
        return [
            choice for choice in combinations(self.choices[week], self.rules.picks(week))
            if len({self.game[week, team] for team in choice}) == len(choice)
        ]

    def fix(self, gain: np.ndarray, week: int, teams: tuple[int, ...]) -> np.ndarray:
        """The same table with this week's picks decided."""
        fixed = gain.copy()
        for slot, team in zip([s for s, w in enumerate(self.slots) if w == week], teams):
            value = fixed[slot, team]
            fixed[slot, :] = -np.inf
            fixed[slot, team] = value
        return fixed


def optimize_plan(
    probabilities: pd.DataFrame,
    rules: Rules,
    start_week: int,
    end_week: int,
    used_team_ids: set,
) -> tuple[float, list[tuple[int, tuple]]]:
    """The picks most likely to survive every week from ``start_week`` to ``end_week``.

    Choosing one team per week, each at most once, is an assignment problem, so the
    answer is exact. Equally good plans are common (several teams can be at 100%):
    the first one wins, trying each week's likeliest teams first and equal ones by name.
    """
    weeks = [week for week in rules.weeks if int(start_week) <= week <= int(end_week)]
    if not weeks:
        return 1.0, []

    impossible = (
        f"No complete pick plan exists through Week {weeks[-1]}. A week may not have "
        "enough unused teams playing, or its games may already be over."
    )
    season = _Season(probabilities, rules, weeks, set(used_team_ids))
    gain = season.gain
    target = season.best(gain) if rules.once_only and gain.shape[1] else -math.inf
    if rules.once_only and not math.isfinite(target):
        raise ValueError(impossible)

    plan = []
    for week in weeks:
        choices = season.legal(week)
        if rules.once_only:
            for choice in choices:
                fixed = season.fix(gain, week, choice)
                if season.best(fixed, target - TIE_TOLERANCE, target - TIE_TOLERANCE) > -math.inf:
                    gain = fixed
                    break
        else:
            # Weeks don't affect each other when teams can be used again.
            slot = season.slots.index(week)
            totals = [sum(gain[slot, team] for team in choice) for choice in choices]
            if not totals:
                raise ValueError(impossible)
            choice = choices[next(i for i, t in enumerate(totals) if t >= max(totals) - TIE_TOLERANCE)]
        plan.append((week, tuple(sorted(season.teams[team] for team in choice))))
    chance = probabilities.sort_values("win_probability").set_index(["week", "team_id"])["win_probability"]
    chance = chance[~chance.index.duplicated(keep="last")]
    return float(math.prod(chance[week, team] for week, teams in plan for team in teams)), plan


def recommendation_table(plan: list[tuple[int, tuple]], probabilities: pd.DataFrame) -> pd.DataFrame:
    """Each week's picks and the running chance of having survived."""
    rows = []
    cumulative = 1.0
    # A team can have two games in one week: the plan means the better one.
    lookup = probabilities.sort_values(["win_probability", "team"], ascending=[False, True])
    lookup = lookup.drop_duplicates(["week", "team_id"]).set_index(["week", "team_id"], drop=False)
    for week, team_ids in plan:
        selected = [lookup.loc[(week, team_id)] for team_id in team_ids]
        chance = float(np.prod([float(row["win_probability"]) for row in selected]))
        cumulative *= chance
        rows.append({
            "Week": int(week),
            "Picks Required": len(selected),
            "Recommended Pick(s)": " + ".join(str(row["team"]) for row in selected),
            "Opponent(s)": " + ".join(
                f'{row["opponent"]} ({"@" if row["location"] == "Away" else "vs"})' for row in selected
            ),
            "Win Probability": " + ".join(percent(float(row["win_probability"]), 1) for row in selected),
            "Week Survival %": round(100 * chance, 2),
            "Cumulative Survival %": round(100 * cumulative, 2),
        })
    return pd.DataFrame(rows)
