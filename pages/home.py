import streamlit as st

import paper

st.set_page_config(layout="wide")
_, middle, _ = st.columns([2, 1, 2])
middle.image("assets/StockPig-logo.png", width=150)
paper.start("How StockPig Works").write("How StockPig Works", (
    "StockPig predicts football scores from play-by-play data and plans pick'em seasons with them. Its name joins "
    "Stockfish, the chess engine, and the pigskin. This page sets out the mathematics behind the college pages; the "
    "NFL pages explain their own model."
))

st.markdown("""
StockPig uses college-football play-by-play data for two main jobs:

1. **Predict team scores and win probabilities**
2. **Rank SEC teams by offensive and defensive performance**

All features are calculated using games played **before the selected week** so
the model cannot use information from the game it is trying to predict.
""")

st.info(
    "Example: a Week 6 prediction may use Weeks 1–5 and previous-season games, "
    "but it cannot use Week 6 or later games."
)

paper.section("Expected Points Added (EPA)")

st.markdown("""
Expected Points estimates how many points an offense is expected to score from
a particular situation. EPA measures how much one play changes that expectation.
""")

st.latex(r"EPA_{play} = EP_{after} - EP_{before}")

st.markdown("""
Positive EPA is good for the offense. Because defensive EPA is still measured
from the offense's perspective, **lower EPA allowed is better for the defense**.
""")

paper.section("Offensive Features")

with st.expander("EPA / Play", expanded=True):
    st.latex(
        r"\text{Off EPA / Play} = "
        r"\frac{\sum EPA_{\text{offensive plays}}}{\text{Offensive plays}}"
    )

with st.expander("Pass EPA / Play"):
    st.latex(
        r"\text{Pass EPA / Play} = "
        r"\frac{\sum EPA_{\text{pass plays}}}{\text{Pass plays}}"
    )

with st.expander("Rush EPA / Play"):
    st.latex(
        r"\text{Rush EPA / Play} = "
        r"\frac{\sum EPA_{\text{rush plays}}}{\text{Rush plays}}"
    )

with st.expander("Success Rate"):
    st.latex(
        r"\text{Success Rate} = "
        r"\frac{\#(EPA > 0)}{\text{Offensive plays}}"
    )

with st.expander("Pass Rate"):
    st.latex(
        r"\text{Pass Rate} = "
        r"\frac{\text{Pass plays}}{\text{Pass plays}+\text{Rush plays}}"
    )
    st.caption("Displayed as offensive style; it is not part of the offensive composite score.")

with st.expander("Turnover Rate"):
    st.latex(
        r"\text{Turnover Rate} = "
        r"\frac{\text{Turnover plays}}{\text{Offensive plays}}"
    )
    st.caption("Lower is better.")

with st.expander("Points / Game"):
    st.latex(
        r"\text{Points / Game} = "
        r"\frac{\sum \text{Points scored}}{\text{Games}}"
    )

with st.expander("Plays / Game"):
    st.latex(
        r"\text{Plays / Game} = "
        r"\frac{\text{Offensive plays}}{\text{Games}}"
    )
    st.caption("Displayed as pace; it is not part of the offensive composite score.")

paper.section("Defensive Features")

with st.expander("EPA Allowed / Play", expanded=True):
    st.latex(
        r"\text{EPA Allowed / Play} = "
        r"\frac{\sum EPA_{\text{opponent plays}}}{\text{Opponent plays}}"
    )
    st.caption("Lower is better.")

with st.expander("Pass EPA Allowed / Play"):
    st.latex(
        r"\text{Pass EPA Allowed / Play} = "
        r"\frac{\sum EPA_{\text{opponent pass plays}}}{\text{Opponent pass plays}}"
    )

with st.expander("Rush EPA Allowed / Play"):
    st.latex(
        r"\text{Rush EPA Allowed / Play} = "
        r"\frac{\sum EPA_{\text{opponent rush plays}}}{\text{Opponent rush plays}}"
    )

with st.expander("Success Rate Allowed"):
    st.latex(
        r"\text{Success Rate Allowed} = "
        r"\frac{\#(\text{Opponent plays with } EPA > 0)}{\text{Opponent plays}}"
    )
    st.caption("Lower is better.")

with st.expander("Sack Rate"):
    st.latex(
        r"\text{Sack Rate} = "
        r"\frac{\text{Sacks}}{\text{Opponent pass plays}}"
    )
    st.caption("Higher is better.")

with st.expander("Turnovers Forced Rate"):
    st.latex(
        r"\text{Turnovers Forced Rate} = "
        r"\frac{\text{Opponent turnover plays}}{\text{Opponent plays}}"
    )
    st.caption("Higher is better.")

with st.expander("Points Allowed / Game"):
    st.latex(
        r"\text{Points Allowed / Game} = "
        r"\frac{\sum \text{Opponent points}}{\text{Games}}"
    )
    st.caption("Lower is better.")

paper.section("Building a Score Prediction")

st.markdown("""
Each team's score prediction uses **16 inputs**:

- 1 home/away indicator
- 8 offensive features for that team
- 7 defensive features for its opponent
""")

st.code("""[
    is_home,

    off_epa_per_play,
    off_pass_epa_per_play,
    off_rush_epa_per_play,
    off_success_rate,
    off_pass_rate,
    off_turnover_rate,
    off_points_per_game,
    off_plays_per_game,

    def_epa_allowed_per_play,
    def_pass_epa_allowed_per_play,
    def_rush_epa_allowed_per_play,
    def_success_rate_allowed,
    def_sack_rate,
    def_turnover_forced_rate,
    def_points_allowed_per_game,
]""", language="python")

st.latex(
    r"\widehat{\text{Points}} = "
    r"f(\text{Team Offense},\text{Opponent Defense},\text{Home/Away})"
)

paper.section("Random Forest Regression")

st.markdown("""
The function above is learned with a **Random Forest Regressor**. Each decision
tree makes its own score prediction, and the forest averages them.
""")

st.latex(
    r"\hat{y} = \frac{1}{T}\sum_{t=1}^{T}\hat{y}_t"
)

st.markdown("""
where $T$ is the number of trees and each tree contributes one score prediction.
""")

paper.section("Model Validation")

mae_tab, rmse_tab, r2_tab = st.tabs(["MAE", "RMSE", "R²"])

with mae_tab:
    st.latex(
        r"MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|"
    )
    st.write("Average absolute scoring error in points.")

with rmse_tab:
    st.latex(
        r"RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
    )
    st.write("Like MAE, but large misses receive a stronger penalty.")

with r2_tab:
    st.latex(
        r"R^2 = 1-\frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}"
    )
    st.write("Measures how much of the variation in scoring is explained by the model.")

paper.section("From Predicted Scores to Probabilities")

st.markdown("""
The model first produces one expected score. To represent uncertainty, StockPig
uses the errors from past games. The forest is grown again before every past
week, from earlier games only, so each error is one it could really have made.
""")

st.latex(
    r"\text{Residual} = \text{Actual Points} - \text{Predicted Points}"
)

st.markdown("Adding one held-out game's errors to the prediction gives one possible final score:")

st.latex(
    r"\text{Possible Score} = \text{Predicted Score} + \text{Held-out Residual}"
)

st.markdown("""
Doing this once for every held-out game creates a score distribution for both
teams. Each held-out game counts equally. How many there are, and so how fine the
probabilities can be, depends on the training settings; the pages state the number.
""")

st.latex(
    r"P(\text{Home Win}) = "
    r"\frac{\#(\text{Home Score}>\text{Away Score})}{\text{Held-out Games}}"
)

st.latex(
    r"P(\text{Score}=s) = "
    r"\frac{\#(\text{Outcomes with score }s)}{\text{Held-out Games}}"
)

paper.section("SEC Ranking Math")

st.markdown("""
The ranking uses the same trained Random Forest as the score predictor. It
predicts every pairing of the 16 teams twice, once at each team's home, from
both teams' numbers entering the week. $\\hat{s}_{ij}$ is the points team $i$ is
predicted to score on team $j$, averaged over the two venues.
""")

st.latex(
    r"O_i = \frac{1}{15}\sum_{j \ne i} \hat{s}_{ij}, \qquad "
    r"D_i = \frac{1}{15}\sum_{j \ne i} \hat{s}_{ji}, \qquad M_i = O_i - D_i"
)

st.markdown("""
The offence rank orders $O_i$ from the highest, the defence rank $D_i$ from the
lowest, and the overall rank $M_i$ from the highest. This is a **relative
conference ranking**, not an absolute football rating. It needs a trained model.

The percentiles in the "numbers behind a team" table explain a team's
predictions; they don't set its rank.
""")

paper.section("Preventing Data Leakage")

st.markdown("""
If the app is evaluating teams entering Week 6, only earlier information may be
used:
""")

st.code("""Used:
Weeks 1-5
Previous-season games

Not used:
Week 6
Weeks 7+
""", language="text")

st.markdown("""
This rule applies to both the score predictor and the SEC rankings.
""")

st.caption(
    "StockPig's outputs are probabilistic analytical estimates. A predicted "
    "score is the center of a distribution of possible outcomes, not a claim "
    "that an exact final score will occur."
)
