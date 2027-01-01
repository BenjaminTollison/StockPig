"""The layout both ranking pages share: the model's order beside the actual one."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

import paper
import rankings
import training


# Longer tables get a field to find a team in.
LONG = 50


@dataclass
class Yardstick:
    """One actual order to compare the model with."""

    # As in "Texas is 5 places higher than in <where>".
    where: str
    # A team's place among these teams; missing means unranked.
    places: pd.Series
    # What the table shows for each team.
    shown: pd.Series
    note: str


def trained_model(league: str, season: int, week: int, week_name: str, schedule: pd.DataFrame, page: str) -> training.Record:
    """The model this week's predictions use. Without one the page says so and stops: it never trains."""
    saved = training.load_settings(league)
    record = training.find_model(league, season, week, saved, training.games_from(schedule, season, week))
    if record is None:
        st.info(
            f"No model has been trained for {week_name}, {season}, so there are no predicted scores to rank the teams by. "
            f"Press **Train** on the {page} page. A model that has already seen a result from this week or later isn't used."
        )
        st.stop()
    st.markdown(record.line(league) + ".")
    if record.settings_of(league) != saved:
        st.warning(
            "The training settings have changed since the model was trained, and this ranking still uses the trained "
            f"model's. Press **Train** on the {page} page to use {saved.describe()}."
        )
    return record


def _move(places: float) -> str:
    if pd.isna(places):
        return ""
    return "same" if places == 0 else f"{'▲' if places > 0 else '▼'} {abs(int(places))}"


def _plain(value: float) -> str:
    strength = (
        "almost the same order" if value >= 0.9 else "a similar order" if value >= 0.7 else
        "a loosely similar order" if value >= 0.4 else "little in common" if value > -0.4 else "close to opposite orders"
    )
    return f"{strength}. 1 would be the same order, 0 no relation and −1 the reverse"


def show(ranked: rankings.Ranked, names: dict, yardsticks: dict[str, Yardstick], extra: pd.DataFrame, title: str) -> str:
    """The comparison table with its controls. Returns the sentence for the abstract."""
    paper.section(title)
    left, right = st.columns(2)
    chosen = left.selectbox("Compare the model with", list(yardsticks))
    order = right.selectbox("Sort by", ["Model rank", "Actual rank", "Biggest disagreement", "Team"])
    yardstick, rated = yardsticks[chosen], ranked.table
    actual = yardstick.places.reindex(rated.index)
    table = pd.DataFrame({
        "team": [names[team] for team in rated.index], "model": rated["rank"], "actual": actual,
        "difference": actual - rated["rank"],
    }, index=rated.index).rename_axis(None)
    size = table["difference"].abs()
    ordered = {
        "Model rank": table.sort_values(["model", "team"]),
        "Actual rank": table.sort_values(["actual", "model"]),
        "Biggest disagreement": table.loc[size.sort_values(ascending=False, kind="stable").index],
        "Team": table.sort_values("team"),
    }[order]
    if len(ordered) > LONG:
        wanted = st.text_input("Find a team or conference").strip().lower()
        kept = ordered["team"].str.lower().str.contains(wanted, regex=False)
        if "Conference" in extra:
            kept |= extra["Conference"].reindex(ordered.index).str.lower().str.contains(wanted, regex=False)
        ordered = ordered[kept]
        if ordered.empty:
            st.markdown("No team or conference by that name.")
    at = ordered.index
    paper.table(
        pd.DataFrame({
            "Model rank": ordered["model"], "Team": ordered["team"], "Scores": rated["scored"].loc[at],
            "Allows": rated["allowed"].loc[at], "Offence": rated["offence_rank"].loc[at],
            "Defence": rated["defence_rank"].loc[at], "Would beat": rated["beats"].loc[at],
            chosen: yardstick.shown.reindex(at), "Difference": ordered["difference"].map(_move), **extra.loc[at],
        }),
        f"The model's order beside the {yardstick.where}. Scores and Allows are the average predicted points for and against "
        f"every other team, Offence and Defence their ranks, and “Would beat” how many of the {len(rated) - 1} opponents the "
        "team is predicted to outscore. ▲ means the model ranks the team higher.", Scores=".1f", Allows=".1f",
    )
    st.caption(yardstick.note)
    value = rankings.agreement(table["model"], actual)
    if value is None:
        said = (
            f"The {yardstick.where} place too few of these teams apart to compare with." if actual.notna().any() else
            f"There is nothing to compare with yet: no {yardstick.where} for this week."
        )
        st.markdown(said)
        return said
    both = int(actual.notna().sum())
    over = f", over the {both} teams in both" if both < len(rated) else ""
    st.markdown(f"**Rank correlation with the {yardstick.where}{over}: {value:.2f}**, {_plain(value)}.")
    far = table.loc[size.sort_values(ascending=False, kind="stable").index[0]]
    said = f"The rank correlation with the {yardstick.where}{over + ',' if over else ''} is {value:.2f}, {_plain(value).split('.')[0]}."
    if far["difference"]:
        said += (
            f" The biggest disagreement is {far['team']}, {abs(int(far['difference']))} places "
            f"{'higher' if far['difference'] > 0 else 'lower'} in the model."
        )
    return said


def show_team(ranked: rankings.Ranked, names: dict, labels: dict[str, str], offence: dict, defence: dict) -> None:
    paper.section("The numbers behind a team")
    rated = ranked.table
    team = st.selectbox("Team", list(rated.sort_values(["rank"]).index), format_func=names.get)
    row, inputs = rated.loc[team], ranked.inputs.loc[team]
    for column, part, place, said in zip(
        st.columns(3), ("Overall", "Offence", "Defence"), ("rank", "offence_rank", "defence_rank"),
        (f"Predicted to beat {int(row['beats'])} of {len(rated) - 1}", f"Scores {row['scored']:.1f} on average", f"Allows {row['allowed']:.1f} on average"),
    ):
        column.metric(part, f"{int(row[place])} of {len(rated)}")
        column.caption(said)
    others = rated.drop(index=team).sort_values("rank").index
    paper.table(
        pd.DataFrame({
            "Rank": rated["rank"].loc[others], "Opponent": [names[other] for other in others],
            "Scores": ranked.points.loc[team, others].to_numpy(), "Allows": ranked.points.loc[others, team].to_numpy(),
        }),
        f"{names[team]}: predicted score against each opponent, the average of a game at each team's home.",
        Scores=".1f", Allows=".1f",
    )
    paper.table(
        pd.DataFrame([
            {
                "Input": labels[name], "Value": f"{inputs[name]:.1f}" if abs(inputs[name]) >= 10 else f"{inputs[name]:.3f}",
                "Better": better, "Rank": int(inputs[name + "_rank"]), "Percentile": inputs[name + "_percentile"],
            }
            for name, better in {**offence, **defence}.items()
        ]),
        f"{names[team]}: the numbers the model reads, and their place among the {len(rated)} teams. They explain the "
        "predictions; the rank itself comes from the predicted scores.", Percentile=".0f",
    )


def show_method(teams: int, group: str, note: str) -> None:
    paper.section("Method")
    st.markdown(
        f"The trained score model predicts every pairing of the {teams} {group} twice, once at each team's home, from both "
        f"teams' numbers entering the week. That is {teams * (teams - 1)} games. With $\\hat{{s}}_{{ij}}$ the points team $i$ "
        "is predicted to score on team $j$, averaged over the two venues:"
    )
    st.latex(
        r"O_i = \frac{1}{%d}\sum_{j \ne i} \hat{s}_{ij}, \qquad D_i = \frac{1}{%d}\sum_{j \ne i} \hat{s}_{ji}, \qquad M_i = O_i - D_i"
        % (teams - 1, teams - 1)
    )
    st.markdown(
        "The offence rank orders $O_i$ from the highest, the defence rank $D_i$ from the lowest, and the model rank $M_i$ "
        "from the highest. " + note
    )
