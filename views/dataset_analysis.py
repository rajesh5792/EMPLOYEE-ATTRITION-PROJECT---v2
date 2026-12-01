import streamlit as st
import pandas as pd
import plotly.express as px

from config import PRIMARY_COLOR
from utils import load_data, format_chart


def render():

    # Load dataset

    df = load_data()

    class_colors = {
        "No": PRIMARY_COLOR,
        "Yes": "#F59E0B"
    }

    # Page header

    st.title("Dataset Analysis")

    st.caption(
        "Exploring class imbalance and feature distributions"
    )

    # Dataset summary

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Dataset Columns",
        df.shape[1]
    )

    col3.metric(
        "Missing Values",
        df.isnull().sum().sum()
    )

    st.divider()

    # Target class distribution

    st.subheader("Target Class Distribution")

    distribution = (
        df["Attrition"]
        .value_counts()
        .rename_axis("Attrition")
        .reset_index(name="Count")
    )

    col1, col2 = st.columns(2)

    # Donut chart

    with col1:

        fig = px.pie(
            distribution,
            names="Attrition",
            values="Count",
            hole=0.55,
            color="Attrition",
            color_discrete_map=class_colors
        )

        fig.update_traces(
            textinfo="label+percent"
        )

        fig = format_chart(fig, height=350)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Bar chart

    with col2:

        fig = px.bar(
            distribution,
            x="Attrition",
            y="Count",
            color="Attrition",
            text="Count",
            color_discrete_map=class_colors
        )

        fig = format_chart(fig, height=350)
        
        fig.update_layout(
        showlegend=False
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Class imbalance ratio

    majority = df["Attrition"].eq("No").sum()
    minority = df["Attrition"].eq("Yes").sum()

    ratio = majority / minority

    st.metric(
        "Class Imbalance Ratio",
        f"{ratio:.2f} : 1"
    )

    st.warning(
        f"For every employee in the minority class, "
        f"there are approximately {ratio:.2f} employees "
        f"in the majority class."
    )

    st.divider()

    # Accuracy paradox

    st.subheader("The Accuracy Paradox")

    baseline_accuracy = majority / len(df)

    col1, col2 = st.columns(2)

    col1.metric(
        "Majority-Class Baseline Accuracy",
        f"{baseline_accuracy:.2%}"
    )

    col2.metric(
        "Minority-Class Recall",
        "0%"
    )

    st.write("""
    A classifier that predicts every employee as
    non-attrition can achieve high accuracy without
    identifying a single actual attrition case.

    This demonstrates why accuracy alone is insufficient
    for evaluating imbalanced classification problems.
    """)

    st.divider()

    # Interactive feature distribution

    st.subheader("Feature Distribution Analysis")

    selected_feature = st.selectbox(
        "Select a feature to explore",
        [
            "Age",
            "MonthlyIncome",
            "YearsAtCompany",
            "JobSatisfaction",
            "WorkLifeBalance",
            "OverTime"
        ]
    )

    numerical_features = [
        "Age",
        "MonthlyIncome",
        "YearsAtCompany"
    ]

    # Numerical feature visualization

    if selected_feature in numerical_features:

        fig = px.histogram(
            df,
            x=selected_feature,
            color="Attrition",
            barmode="overlay",
            histnorm="probability",
            opacity=0.65,
            color_discrete_map=class_colors
        )

    # Categorical feature visualization

    else:

        feature_distribution = pd.crosstab(
            df[selected_feature],
            df["Attrition"],
            normalize="index"
        ) * 100

        feature_distribution = (
            feature_distribution
            .reset_index()
            .melt(
                id_vars=selected_feature,
                var_name="Attrition",
                value_name="Percentage"
            )
        )

        fig = px.bar(
            feature_distribution,
            x=selected_feature,
            y="Percentage",
            color="Attrition",
            barmode="stack",
            color_discrete_map=class_colors
        )

        fig.update_layout(
            yaxis_range=[0, 100],
            yaxis_title="Percentage (%)"
        )

    fig = format_chart(fig, height=400)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "These visualizations describe associations "
        "in the dataset, not causal relationships."
    )

    st.divider()

    # Dataset preview

    with st.expander("View Dataset"):

        st.dataframe(
            df,
            use_container_width=True
        )