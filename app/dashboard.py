
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from simulator import simulate_strategies

st.set_page_config(
    page_title="F1 StrategyLab",
    page_icon="🏎️",
    layout="wide"
)

st.title("🏎️ F1 StrategyLab")
st.subheader("Machine Learning-Based Lap Time Prediction & Pit Stop Strategy")

st.markdown(
    "Explore predicted race strategies using a trained "
    "Random Forest regression model."
)

st.divider()

if st.button("🚀 Run Strategy Simulation", type="primary"):

    try:
        results, laps = simulate_strategies()

        st.session_state["results"] = results
        st.session_state["laps"] = laps
        st.success("Simulation completed successfully!")

    except Exception as error:
        st.error(f"Simulation failed: {error}")

if "results" in st.session_state:

    results = st.session_state["results"]
    laps = st.session_state["laps"]

    best = results.iloc[0]

    st.header("🏆 Strategy Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Best Strategy", best["Strategy"])
    col2.metric("Predicted Race Time", f'{best["Total Time"]:.2f} s')
    col3.metric("Pit Stops", int(best["Pit Stops"]))

    st.divider()

    st.header("Strategy Comparison")

    st.dataframe(
        results.round(2),
        use_container_width=True,
        hide_index=True
    )

    chart = px.bar(
        results,
        x="Strategy",
        y="Total Time",
        title="Predicted Total Race Time",
        text_auto=".2f"
    )

    st.plotly_chart(chart, use_container_width=True)

    st.header("Lap Time Analysis")

    selected_strategy = st.selectbox(
        "Choose a strategy",
        laps["Strategy"].unique()
    )

    selected_laps = laps[
        laps["Strategy"] == selected_strategy
    ]

    line_chart = px.line(
        selected_laps,
        x="Lap",
        y="Predicted Lap Time",
        color="Tyre",
        hover_data=["Tyre Age"],
        title=f"Predicted Lap Times - {selected_strategy}"
    )

    st.plotly_chart(line_chart, use_container_width=True)

    st.header("Tyre Strategy")

    tyre_chart = px.scatter(
        selected_laps,
        x="Lap",
        y="Predicted Lap Time",
        color="Tyre",
        size="Tyre Age",
        title="Tyre Usage Across the Race"
    )

    st.plotly_chart(tyre_chart, use_container_width=True)

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Strategy Results",
        data=csv,
        file_name="f1_strategy_results.csv",
        mime="text/csv"
    )

    st.success("Your strategy analysis is ready!")

else:
    st.info("Click 'Run Strategy Simulation' to start.")

st.divider()

st.caption(
    "F1 StrategyLab | Educational ML prototype | "
    "Predictions are estimates, not actual race outcomes."
)
