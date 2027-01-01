import streamlit as st

pages = {
    "Home": [
        st.Page(
            "pages/home.py",
            title="Home",
            default=True,
        ),
    ],

    "NFL": [
        st.Page(
            "pages/nfl_scores.py",
            title="NFL Scores",
        ),
        st.Page(
            "pages/nfl_pickem.py",
            title="NFL Pick'em Planner",
        ),
        st.Page(
            "pages/nfl_ranking.py",
            title="NFL Team Rankings",
        ),
    ],

    "College": [
        st.Page(
            "pages/predictor_model.py",
            title="Score Predictor",
        ),
        st.Page(
            "pages/score_predictor_gpu.py",
            title="Score Predictor GPU",
        ),
        st.Page(
            "pages/monte_carlo_app.py",
            title="Monte-Carlo Cross-Check",
        ),
        st.Page(
            "pages/pickem_optimizer.py",
            title="How to win at Pickems",
        ),
        st.Page(
            "pages/pickem_optimizer_gpu.py",
            title="How to win at Pickems GPU",
        ),
        st.Page(
            "pages/survival_planner.py",
            title="SEC Survival Planner",
        ),
        st.Page(
            "pages/sec_ranking.py",
            title="College Team Rankings",
        ),
    ],
}

page = st.navigation(
    pages,
    position="top",
)

page.run()
