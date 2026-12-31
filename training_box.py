"""The training settings box, the Train button and the line saying which model a page used."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

import training


def training_box(league: str):
    """Show this league's saved training settings, let them be changed, and return them."""
    settings = training.load_settings(league)
    defaults = training.SETTINGS[league]()
    saved = st.session_state.pop(f"_training_saved_{league}", False)
    with st.expander(f"Training settings: {settings.describe()}", expanded=saved):
        if saved:
            st.success("Saved. Press **Train** below to use them.")
        st.caption(
            "Shared by all of this league's pages. Saving doesn't train: predictions change when you "
            "press Train. Used teams, the goal week and the pick'em settings never need training."
        )
        # A new key after each save, so the boxes show what was saved.
        version = st.session_state.get(f"_training_version_{league}", 0)
        with st.form(f"training_settings_{league}_{version}"):
            if league == "college":
                left, right = st.columns(2)
                values = {
                    "lookback_games": left.slider(
                        "Games to look back", 3, 15, settings.lookback_games,
                        help="Completed games behind each team's recent form.",
                    ),
                    "first_season": int(right.number_input(
                        "First training season", 2018, 2100, settings.first_season, step=1,
                        help="Earlier seasons give more games to learn from, but older football.",
                    )),
                }
            else:
                left, middle, right = st.columns(3)
                values = {
                    "history_games": left.slider(
                        "Games to look back", 4, 40, settings.history_games,
                        help="The most games behind each team's recent form.",
                    ),
                    "half_life_games": float(middle.slider(
                        "Old games fade: half weight after this many games", 1.0, 40.0, settings.half_life_games, 0.5,
                        help="Lower means recent games count for more. 40 counts all games almost equally.",
                    )),
                    "train_seasons": right.slider(
                        "Earlier seasons to learn from", 1, 6, settings.train_seasons,
                        help="The season so far is always added. More seasons may need a download.",
                    ),
                }
            save, reset = st.columns(2)
            chosen = None
            if save.form_submit_button("Save training settings", type="primary", width="stretch"):
                chosen = type(settings)(**values)
            if reset.form_submit_button("Back to the defaults", width="stretch", help=defaults.describe()):
                chosen = defaults
        if chosen is not None and chosen != settings:
            training.save_settings(league, chosen)
            st.session_state[f"_training_saved_{league}"] = True
            st.session_state[f"_training_version_{league}"] = version + 1
            st.rerun()
    return settings


def week_progress(progress):
    """Turns held_out.predict()'s count of refits into the bar's text, with the time left."""
    started = None

    def tested(done: int, total: int) -> None:
        nonlocal started
        started = started or time.monotonic()
        left = "" if done < 2 else f", about {(time.monotonic() - started) / done * (total - done):.0f} seconds left"
        progress(5 + 95 * done // max(total, 1), f"Testing it on past weeks: {done} of {total}{left}")

    return tested


def model_panel(league: str, season: int, week: int, week_name: str, settings, schedule, train) -> training.Record | None:
    """The Train button and which model this week uses. None if there isn't one yet.

    ``train(previous, progress)`` trains and saves. Nothing else in the app does.
    """
    record = training.find_model(league, season, week, settings, training.games_from(schedule, season, week))
    text, button = st.columns([4, 1], vertical_alignment="center")
    if button.button("Train", type="primary", key=f"_train_{league}", width="stretch"):
        bar = st.progress(0, text="Training...")
        stop = st.empty()
        # Any click interrupts the run. The model in use stays, and finished weeks are kept.
        stop.button("Stop training", key=f"_stop_{league}")
        try:
            train(record, lambda value, message: bar.progress(min(max(int(value), 0), 100), text=message))
        except Exception as error:
            bar.empty()
            stop.empty()
            st.error(f"Training stopped: {error}")
        else:
            st.session_state[f"_trained_{league}"] = True
            st.rerun()
    st.caption(
        "The first training for a season or a new setting takes about a minute, because the forest is grown again for "
        "every past week. After that only new or corrected weeks are, which takes a few seconds."
    )
    if record is None:
        text.markdown(
            f"**No model has been trained for {week_name}, {season}.** Press Train to get predictions. "
            "A model that has already seen a result from this week or later isn't used."
        )
        return None
    text.markdown(record.line(league) + ".")
    return record


def show_changes(league: str, changes: list[str], record: training.Record, stats_through: str) -> None:
    """What is newer than the model, and how the last training changed the accuracy."""
    if stats_through != record.through:
        st.markdown(f"Team stats run through {stats_through}; the model learned from games through {record.through}.")
    if changes:
        st.warning(" ".join(changes) + " Press **Train** to update the predictions.")
    if record.previous:
        with st.expander("Accuracy before and after the last training", expanded=st.session_state.pop(f"_trained_{league}", False)):
            _compare(league, record)


def _compare(league: str, record: training.Record) -> None:
    old, new = record.previous["accuracy"], record.accuracy
    # The change between the figures as shown, so the sentence agrees with the table.
    change = round(new["MAE"], 2) - round(old["MAE"], 2)
    st.markdown(
        "The average error didn't change." if abs(change) < 0.005 else
        f"The average error is {abs(change):.2f} points {'higher (worse)' if change > 0 else 'lower (better)'}."
    )
    st.dataframe(
        pd.DataFrame([
            {"Model": name, "Settings": training.SETTINGS[league](**used).describe(), **accuracy}
            for name, used, accuracy in (
                ("Before", record.previous["settings"], old), ("Now", record.settings, new)
            )
        ]),
        hide_index=True, width="stretch",
        column_config={
            name: st.column_config.NumberColumn(format=form)
            for name, form in (("MAE", "%.2f"), ("RMSE", "%.2f"), ("R²", "%.3f"), ("Games", "%d"))
        },
    )
    st.caption(
        "MAE is the average points off per team in held-out games, so lower is better. "
        + ("With this few games, differences of several tenths are noise."
           if new["Games"] < 200 else "Differences of a few hundredths are noise.")
        + (" The two rows were tested on different numbers of games." if old["Games"] != new["Games"] else "")
    )
