import streamlit as st
import plotly.express as px

from config import PRIMARY_COLOR
from utils import load_results, format_chart


def render():

    # Load experimental results

    cv_results = load_results(
        "cross_validation_results.csv"
    )

    best_thresholds = load_results(
        "best_thresholds.csv"
    )

    # Page header

    st.title("Model Comparison")

    st.caption(
        "Evaluating classification performance "
        "on an imbalanced dataset"
    )

    # Model descriptions

    st.subheader("Experimental Models")

    with st.expander("Baseline"):

        st.write("""
        A majority-class Dummy Classifier used as a
        benchmark for evaluating whether trained
        models provide meaningful improvements.
        """)

    with st.expander("Logistic Regression"):

        st.write("""
        A standard Logistic Regression classifier
        with feature scaling using StandardScaler.
        """)

    with st.expander("Balanced Logistic Regression"):

        st.write("""
        Logistic Regression with feature scaling
        and balanced class weights to increase
        the importance of minority-class samples.
        """)

    with st.expander("Balanced Random Forest"):

        st.write("""
        A tree-based ensemble classifier with
        balanced class weights to capture nonlinear
        relationships while addressing class imbalance.
        """)

    st.divider()

    # Cross-validation results

    st.subheader("Cross-Validation Results")

    st.caption(
        "Performance evaluated using five-fold "
        "stratified cross-validation."
    )

    st.dataframe(
        cv_results.style.format(
            precision=4
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Interactive metric comparison

    st.subheader("Interactive Metric Comparison")

    metric = st.selectbox(
        "Select an evaluation metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "Average Precision"
        ],
        index=3
    )

    comparison = cv_results.sort_values(
        by=metric,
        ascending=False
    ).copy()

    comparison["Score (%)"] = (
        comparison[metric] * 100
    )

    fig = px.bar(
        comparison,
        x="Model",
        y="Score (%)",
        text="Score (%)",
        color="Model",
        color_discrete_map={
            "Baseline": "#64748B",
            "Logistic Regression": "#F59E0B",
            "Balanced Logistic Regression": "#14B8A6",
            "Balanced Random Forest": PRIMARY_COLOR
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_range=[0, 110],
        xaxis_title=None,
        yaxis_title="Score (%)"
    )

    fig = format_chart(
        fig,
        height=450,
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Dynamic metric explanation

    metric_explanations = {

        "Accuracy":
            "The proportion of correctly classified "
            "samples. Accuracy can be misleading "
            "when the dataset is imbalanced.",

        "Precision":
            "The proportion of predicted attrition "
            "cases that are actual attrition cases.",

        "Recall":
            "The proportion of actual attrition "
            "cases successfully identified by the model.",

        "F1 Score":
            "The harmonic mean of precision and recall, "
            "providing a combined measure of both.",

        "ROC-AUC":
            "Measures the model's ability to distinguish "
            "between positive and negative classes "
            "across classification thresholds.",

        "Average Precision":
            "Summarizes precision-recall performance "
            "across thresholds and is particularly useful "
            "for imbalanced classification problems."
    }

    st.info(metric_explanations[metric])

    st.divider()

    # Optimized threshold results

    st.subheader("Performance After Threshold Optimization")

    st.caption(
        "Classification thresholds selected by "
        "maximizing F1-score using validation predictions."
    )

    st.dataframe(
        best_thresholds.style.format(
            precision=4
        ),
        use_container_width=True,
        hide_index=True
    )

    optimized_comparison = best_thresholds.copy()

    optimized_comparison["F1 Score (%)"] = (
        optimized_comparison["F1 Score"] * 100
    )

    optimized_comparison = (
        optimized_comparison.sort_values(
            by="F1 Score (%)",
            ascending=False
        )
    )

    fig = px.bar(
        optimized_comparison,
        x="Model",
        y="F1 Score (%)",
        text="F1 Score (%)",
        color="Model",
        color_discrete_map={
            "Balanced Random Forest": PRIMARY_COLOR,
            "Logistic Regression": "#64748B",
            "Balanced Logistic Regression": "#64748B"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        xaxis_title=None,
        yaxis_range=[0, 100]
    )

    fig = format_chart(
        fig,
        height=400,
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Final model selection

    st.subheader("Experimental Model Selection")

    selected_model = best_thresholds.loc[
        best_thresholds["Model"]
        == "Balanced Random Forest"
    ].iloc[0]

    st.success(
        "Selected Model: Balanced Random Forest"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Optimized Threshold",
        f"{selected_model['Threshold']:.2f}"
    )

    col2.metric(
        "Validation Precision",
        f"{selected_model['Precision']:.2%}"
    )

    col3.metric(
        "Validation Recall",
        f"{selected_model['Recall']:.2%}"
    )

    col4.metric(
        "Validation F1-score",
        f"{selected_model['F1 Score']:.2%}"
    )

    st.write("""
    Balanced Random Forest achieved the highest
    validation F1-score after classification threshold
    optimization among the evaluated models.

    Therefore, it was selected for further experimental
    evaluation on the held-out test dataset.
    """)

    st.warning(
        "The performance difference between Balanced "
        "Random Forest and Logistic Regression is small. "
        "These results do not establish that Random Forest "
        "is universally superior."
    )