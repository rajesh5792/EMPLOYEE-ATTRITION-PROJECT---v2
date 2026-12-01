import streamlit as st
import pandas as pd
import plotly.express as px

from config import PRIMARY_COLOR
from utils import (
    load_data,
    get_test_results,
    format_chart
)


def render():

    # Load required data

    df = load_data()

    default, optimized = get_test_results()

    test_results = pd.DataFrame([default, optimized])

    # Page header

    st.title("Employee Attrition Prediction V2")

    st.caption(
        "An Experimental Study on Class Imbalance "
        "and Classification Threshold Optimization"
    )

    # Calculate metrics

    attrition_rate = df["Attrition"].eq("Yes").mean() * 100

    recall_change = (
        optimized["Recall"] - default["Recall"]
    ) * 100

    f1_change = (
        optimized["F1 Score"] - default["F1 Score"]
    ) * 100

    # Key performance indicators

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Employees",
        f"{len(df):,}"
    )

    col2.metric(
        "Minority Class",
        f"{attrition_rate:.2f}%"
    )

    col3.metric(
        "Optimized Recall",
        f"{optimized['Recall']:.2%}",
        f"{recall_change:+.2f} pp"
    )

    col4.metric(
        "Optimized F1-score",
        f"{optimized['F1 Score']:.2%}",
        f"{f1_change:+.2f} pp"
    )

    st.divider()

    # Problem statement

    st.subheader("Problem Statement")

    st.write("""
    Machine learning models trained on class-imbalanced
    datasets can achieve high classification accuracy
    while failing to identify minority-class instances.

    This project investigates how different machine
    learning techniques and classification threshold
    optimization affect minority-class detection in
    employee attrition prediction.
    """)

    # Experimental objective

    st.subheader("Experimental Objective")

    st.write("""
    The objective is not simply to maximize accuracy,
    but to investigate the trade-offs between accuracy,
    precision, recall and F1-score when working with
    imbalanced classification datasets.
    """)

    st.divider()

    # Experimental results

    st.subheader("Experimental Results")

    comparison = test_results.melt(
        id_vars="Model",
        value_vars=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        var_name="Metric",
        value_name="Score"
    )

    comparison["Score"] *= 100

    fig = px.bar(
        comparison,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={
            "Default Threshold": "#64748B",
            "Optimized Threshold": PRIMARY_COLOR
        }
    )

    fig.update_layout(
        yaxis_title="Score (%)",
        xaxis_title=None,
        legend_title=None,
        yaxis_range=[0, 100]
    )

    fig = format_chart(fig, height=400)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Both thresholds were evaluated using the same "
        "trained model and held-out test dataset. "
        "pp = percentage points."
    )

    st.info("""
    **Key Experimental Finding**

    Higher classification accuracy does not necessarily
    indicate better model performance when dealing with
    class-imbalanced datasets.
    """)

    st.divider()

    # Experimental methodology

    st.subheader("Experimental Methodology")

    st.markdown("""
    1. Dataset analysis and class imbalance identification
    2. Feature selection and preprocessing
    3. Stratified train-test splitting
    4. Feature scaling and class weighting
    5. Five-fold stratified cross-validation
    6. Classification threshold optimization
    7. Held-out test dataset evaluation
    8. Probability calibration assessment
    """)

    st.warning(
        "This project is an experimental machine learning "
        "study, not a production-ready HR decision system."
    )