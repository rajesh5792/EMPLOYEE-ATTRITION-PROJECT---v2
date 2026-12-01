import streamlit as st
import plotly.graph_objects as go

from config import PRIMARY_COLOR
from utils import load_results, format_chart


def render():

    # Load experimental results

    threshold_results = load_results(
        "threshold_analysis.csv"
    )

    best_thresholds = load_results(
        "best_thresholds.csv"
    )

    # Page header

    st.title("Threshold Experimentation")

    st.caption(
        "Investigating the impact of classification "
        "thresholds on minority-class detection"
    )

    # Introduction

    st.subheader("Understanding Classification Thresholds")

    st.write("""
    Binary classification models generate prediction
    scores that are converted into class labels using
    a classification threshold.

    Although 0.50 is commonly used as the default
    threshold, it may not provide the best balance
    between precision and recall when working with
    imbalanced datasets.
    """)

    st.info(
        "Changing the classification threshold does "
        "not retrain the model or modify its underlying "
        "prediction scores."
    )

    st.divider()

    # Model selection

    st.subheader("Interactive Threshold Analysis")

    selected_model = st.selectbox(
        "Select a classification model",
        [
            "Logistic Regression",
            "Balanced Logistic Regression",
            "Balanced Random Forest"
        ],
        index=2
    )

    model_results = threshold_results.loc[
        threshold_results["Model"] == selected_model
    ].sort_values("Threshold").copy()

    optimal_result = best_thresholds.loc[
        best_thresholds["Model"] == selected_model
    ].iloc[0]

    optimal_threshold = float(
        optimal_result["Threshold"]
    )

    # Threshold performance curves

    fig = go.Figure()

    metric_colors = {
        "Precision": PRIMARY_COLOR,
        "Recall": "#F59E0B",
        "F1 Score": "#22C55E"
    }

    for metric, color in metric_colors.items():

        fig.add_trace(
            go.Scatter(
                x=model_results["Threshold"],
                y=model_results[metric] * 100,
                mode="lines",
                name=metric,
                line=dict(
                    color=color,
                    width=3 if metric == "F1 Score" else 2
                )
            )
        )

    # Default threshold indicator

    fig.add_vline(
        x=0.50,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text="Default: 0.50",
        annotation_position="top right"
    )

    # Optimized threshold indicator

    fig.add_vline(
        x=optimal_threshold,
        line_dash="dot",
        line_color="#22C55E",
        annotation_text=f"Optimal: {optimal_threshold:.2f}",
        annotation_position="top left"
    )

    fig.update_layout(
        xaxis_title="Classification Threshold",
        yaxis_title="Metric Score (%)",
        yaxis_range=[0, 105],
        xaxis_range=[0, 1]
    )

    fig = format_chart(
        fig,
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Threshold performance is calculated using "
        "validation predictions, not the held-out "
        "test dataset."
    )

    st.divider()

    # Interactive threshold experimentation

    st.subheader("Experiment with Classification Thresholds")

    st.write("""
    Adjust the classification threshold to explore
    how precision, recall, accuracy and F1-score change.
    """)

    available_thresholds = (
        model_results["Threshold"]
        .round(2)
        .tolist()
    )

    selected_threshold = st.select_slider(
        "Classification Threshold",
        options=available_thresholds,
        value=round(optimal_threshold, 2),
        format_func=lambda x: f"{x:.2f}",
        key=f"threshold_{selected_model}"
    )

    # Retrieve experimental threshold results

    selected_result = model_results.loc[
        (
            model_results["Threshold"]
            - selected_threshold
        ).abs().idxmin()
    ]

    default_result = model_results.loc[
        (
            model_results["Threshold"] - 0.50
        ).abs().idxmin()
    ]

    # Dynamic performance metrics

    columns = st.columns(4)

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    for col, metric in zip(columns, metrics):

        current = selected_result[metric]
        default = default_result[metric]

        difference = (current - default) * 100

        col.metric(
            metric,
            f"{current:.2%}",
            delta=f"{difference:+.2f} pp",
            delta_color="off"
        )

    st.caption(
        "Metric changes are measured relative to "
        "the default threshold of 0.50. "
        "pp = percentage points."
    )

    st.divider()

    # Threshold comparison chart

    st.subheader("Default vs Experimental Threshold")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Default Threshold (0.50)",
            x=metrics,
            y=[
                default_result[m] * 100
                for m in metrics
            ],
            marker_color="#64748B",
            text=[
                f"{default_result[m]:.2%}"
                for m in metrics
            ],
            textposition="outside"
        )
    )

    fig.add_trace(
        go.Bar(
            name=f"Experimental ({selected_threshold:.2f})",
            x=metrics,
            y=[
                selected_result[m] * 100
                for m in metrics
            ],
            marker_color=PRIMARY_COLOR,
            text=[
                f"{selected_result[m]:.2%}"
                for m in metrics
            ],
            textposition="outside"
        )
    )

    fig.update_layout(
        barmode="group",
        yaxis_title="Score (%)",
        yaxis_range=[0, 110]
    )

    fig = format_chart(
        fig,
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Dynamic threshold interpretation

    st.subheader("Experimental Interpretation")

    if selected_threshold < 0.50:

        st.info("""
        Lowering the classification threshold makes
        the model more likely to predict the positive
        class.

        This generally increases recall but may
        introduce additional false-positive predictions.
        """)

    elif selected_threshold > 0.50:

        st.info("""
        Increasing the classification threshold makes
        the model more conservative when predicting
        the positive class.

        This may improve precision but can result in
        additional false-negative predictions.
        """)

    else:

        st.info(
            "The selected threshold matches the "
            "default classification threshold."
        )

    if abs(
        selected_threshold - optimal_threshold
    ) < 1e-8:

        st.success(
            "The selected threshold corresponds to "
            "the F1-optimized validation threshold "
            "for this model."
        )

    # Optimal threshold summary

    st.divider()

    st.subheader("Optimized Threshold Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Optimal Threshold",
        f"{optimal_threshold:.2f}"
    )

    col2.metric(
        "Validation Precision",
        f"{optimal_result['Precision']:.2%}"
    )

    col3.metric(
        "Validation Recall",
        f"{optimal_result['Recall']:.2%}"
    )

    col4.metric(
        "Validation F1-score",
        f"{optimal_result['F1 Score']:.2%}"
    )

    st.warning(
        "The optimized threshold was selected by "
        "maximizing validation F1-score. Different "
        "objectives or misclassification costs may "
        "require a different threshold."
    )