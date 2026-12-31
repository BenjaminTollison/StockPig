import streamlit as st

pages = {
    "Home": [
        st.Page(
            "pages/home.py",
            title="Home",
            icon="🏠",
            default=True,
        ),
    ],

    "NFL": [
        st.Page(
            "pages/nfl_scores.py",
            title="NFL Scores",
            icon="🏈",
        ),
        st.Page(
            "pages/nfl_pickem.py",
            title="NFL Pick'em Planner",
            icon="🛡️",
        ),
    ],

    "College": [
        st.Page(
            "pages/predictor_model.py",
            title="Score Predictor",
            icon="🎯",
        ),
        st.Page(
            "pages/score_predictor_gpu.py",
            title="Score Predictor GPU",
            icon="🎯",
        ),
        st.Page(
            "pages/monte_carlo_app.py",
            title="Monte-Carlo Predictor",
            icon="🎯",
        ),
        st.Page(
            "pages/pickem_optimizer.py",
            title="How to win at Pickems",
            icon="🎯",
        ),
        st.Page(
            "pages/pickem_optimizer_gpu.py",
            title="How to win at Pickems GPU",
            icon="🎯",
        ),
        st.Page(
            "pages/survival_planner.py",
            title="SEC Survival Planner",
            icon="🛡️",
        ),
        st.Page(
            "pages/sec_ranking.py",
            title="SEC Weekly Rankings",
            icon="🏆",
        ),
    ],
}

page = st.navigation(
    pages,
    position="top",
)

page.run()
