import streamlit as st
import pandas as pd
import joblib

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Cricket Player Run Prediction",
    page_icon="🏏",
    layout="wide"
)

# =====================================
# LOAD FILES
# =====================================

@st.cache_resource
def load_model():
    return joblib.load("cricket_pipeline.joblib")

model = load_model()

metrics = joblib.load("metrics.joblib")
importance_df = joblib.load("feature_importance.joblib")

df = pd.read_csv("newplayer.csv")

# Clean Opposition Column
df["Opposition"] = (
    df["Opposition"]
    .str.replace("v ", "", regex=False)
)

# =====================================
# TITLE
# =====================================

st.title("🏏 Cricket Player Run Prediction System")

st.markdown(
    """
    Predict the expected runs scored by a cricket player
    using a Random Forest Regression model.
    """
)

# =====================================
# TABS
# =====================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📋 Overview",
        "📊 Dataset",
        "🎯 Prediction",
        "📈 Model Performance"
    ]
)

# =====================================
# TAB 1 : OVERVIEW
# =====================================

with tab1:

    st.header("Project Overview")

    st.write(
        """
        This project predicts the expected runs scored by a cricket player.

        **Input Features**
        - Player Name
        - Opposition Team
        - Balls Faced (BF)
        - Overs

        **Model Used**
        - Random Forest Regressor

        **Output**
        - Predicted Runs
        """
    )

# =====================================
# TAB 2 : DATASET
# =====================================

with tab2:

    st.header("Dataset Preview")

    st.write(f"Rows: {df.shape[0]}")
    st.write(f"Columns: {df.shape[1]}")

    st.dataframe(df.head(20))

# =====================================
# TAB 3 : PREDICTION
# =====================================

with tab3:

    st.header("Predict Player Runs")

    col1, col2 = st.columns(2)

    players = sorted(df["Player"].dropna().unique())
    opponents = sorted(df["Opposition"].dropna().unique())

    with col1:

        player = st.selectbox(
            "Select Player",
            players
        )

        opponent = st.selectbox(
            "Select Opposition",
            opponents
        )

    with col2:

        bf = st.slider(
            "Balls Faced",
            min_value=1,
            max_value=150,
            value=50
        )

        overs = st.slider(
            "Overs",
            min_value=5,
            max_value=50,
            value=20
        )

    if st.button("Predict Runs"):

        input_df = pd.DataFrame(
            {
                "Player": [player],
                "Opposition": [opponent],
                "BF": [bf],
                "Overs": [overs]
            }
        )

        prediction = model.predict(input_df)[0]

        st.success(
            f"Predicted Runs: {round(prediction)}"
        )

        st.metric(
            label="Expected Runs",
            value=f"{round(prediction)}"
        )

# =====================================
# TAB 4 : MODEL PERFORMANCE
# =====================================

with tab4:

    st.header("Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "R² Score",
            f"{metrics['r2']:.3f}"
        )

    with col2:
        st.metric(
            "MAE",
            f"{metrics['mae']:.2f}"
        )

    with col3:
        st.metric(
            "RMSE",
            f"{metrics['rmse']:.2f}"
        )

    st.subheader("Top Feature Importance")

    chart_df = (
        importance_df
        .head(15)
        .set_index("Feature")
    )

    st.bar_chart(chart_df)