"""The pick'em settings box shown on each league's own pages."""

from __future__ import annotations

import streamlit as st

import pickem


def settings_box(league: str, last_possible_week: int) -> pickem.Rules:
    """Show this league's saved rules, let them be changed, and return them."""
    rules = pickem.load_rules(league)
    saved = st.session_state.pop(f"_pickem_saved_{league}", False)
    st.markdown(f"**League rules:** {rules.describe()}")
    with st.expander("Pick'em settings", expanded=saved):
        if saved:
            st.success("Saved.")
        weeks = list(range(1, last_possible_week + 1))
        # A new key after each save, so the boxes show what was saved.
        version = st.session_state.get(f"_pickem_version_{league}", 0)
        with st.form(f"pickem_settings_{league}_{version}"):
            first_column, last_column = st.columns(2)
            first = first_column.selectbox("First week", weeks, index=weeks.index(min(rules.first_week, weeks[-1])))
            last = last_column.selectbox("Last week", weeks, index=weeks.index(min(rules.last_week, weeks[-1])))
            double = st.multiselect(
                "Weeks with two picks", weeks, default=[w for w in rules.double_weeks if w in weeks]
            )
            once = st.checkbox("Each team can be used only once all season", value=rules.once_only)
            save, reset = st.columns(2)
            chosen = None
            if save.form_submit_button("Save settings", type="primary", width="stretch"):
                try:
                    chosen = pickem.Rules(first, last, tuple(double), once)
                except ValueError as error:
                    st.error(str(error))
            if reset.form_submit_button("Back to the defaults", width="stretch"):
                chosen = pickem.DEFAULTS[league]
        if chosen is not None:
            pickem.save_rules(league, chosen)
            st.session_state[f"_pickem_saved_{league}"] = True
            st.session_state[f"_pickem_version_{league}"] = version + 1
            st.rerun()
    return rules
