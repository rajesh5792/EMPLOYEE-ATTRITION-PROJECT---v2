
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score
)

from utils import load_results, format_chart


def render():

    # Load experimental results
    results = load_results("test_results.csv")
    predictions = load_results("test_predictions.csv")
    calibration = load_results("calibration_results.csv")
    brier = load_results("brier_scores.csv")

    default = results.iloc[0]
    optimized = results.iloc[1]

    y_true = predictions["Actual"]
    y_score = predictions["Risk_Score"]

    st.title("Model Evaluation")

    st.caption(
        "Evaluating the selected model on the held-out test dataset"
    )

    st.info(
        "Model: Balanced Random Forest | "
        "Default Threshold: 0.50 | "
        "Optimized Threshold: 0.24"
    )

    # --------------------------------------------------
    # TEST PERFORMANCE SUMMARY
    # --------------------------------------------------

    st.subheader("Test Performance Summary")

    col1, col2, col3, col4 = st.columns(4)

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    for col, metric in zip(
        [col1, col2, col3, col4], metrics
    ):
        value = optimized[metric] * 100

        delta = (
            optimized[metric] - default[metric]
        ) * 100

        col.metric(
            metric,
            f"{value:.2f}%",
            f"{delta:+.2f} pp",
            delta_color="normal"
        )

    st.caption(
        "Metric changes are relative to the default "
        "classification threshold of 0.50."
    )

    st.divider()

    # --------------------------------------------------
    # THRESHOLD COMPARISON
    # --------------------------------------------------

    st.subheader("Default vs Optimized Performance")

    comparison = pd.DataFrame({
        "Metric": metrics,
        "Default Threshold": [
            default[m] * 100 for m in metrics
        ],
        "Optimized Threshold": [
            optimized[m] * 100 for m in metrics
        ]
    })

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=comparison["Metric"],
        y=comparison["Default Threshold"],
        name="Default (0.50)",
        marker_color="#64748b",
        text=comparison["Default Threshold"].round(2),
        textposition="outside"
    ))

    fig.add_trace(go.Bar(
        x=comparison["Metric"],
        y=comparison["Optimized Threshold"],
        name="Optimized (0.24)",
        marker_color="#3b82f6",
        text=comparison["Optimized Threshold"].round(2),
        textposition="outside"
    ))

    fig.update_layout(
        barmode="group",
        yaxis_title="Score (%)",
        yaxis_range=[0, 100]
    )

    st.plotly_chart(
        format_chart(fig),
        use_container_width=True
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # CONFUSION MATRICES
    # --------------------------------------------------

    st.subheader("Confusion Matrix Analysis")

    default_cm = confusion_matrix(
        y_true,
        predictions["Default_Prediction"],
        labels=[0, 1]
    )

    optimized_cm = confusion_matrix(
        y_true,
        predictions["Optimized_Prediction"],
        labels=[0, 1]
    )

    col1, col2 = st.columns(2)

    for col, matrix, title in [
        (col1, default_cm, "Default Threshold"),
        (col2, optimized_cm, "Optimized Threshold")
    ]:

        with col:

            st.markdown(f"**{title}**")

            fig = px.imshow(
                matrix,
                text_auto=True,
                x=["No Attrition", "Attrition"],
                y=["No Attrition", "Attrition"],
                color_continuous_scale="Blues",
                zmin=0,
                zmax=max(
                    default_cm.max(),
                    optimized_cm.max()
                ),
                aspect="auto"
            )

            fig.update_layout(
                xaxis_title="Predicted Class",
                yaxis_title="Actual Class",
                coloraxis_showscale=False
            )

            st.plotly_chart(
                format_chart(fig, height=350),
                use_container_width=True
            )

    tn_d, fp_d, fn_d, tp_d = default_cm.ravel()
    tn_o, fp_o, fn_o, tp_o = optimized_cm.ravel()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Additional Attrition Cases Detected",
        int(tp_o - tp_d)
    )

    col2.metric(
        "Additional False Positives",
        int(fp_o - fp_d)
    )

    col3.metric(
        "Missed Attrition Cases",
        int(fn_o),
        f"{fn_o - fn_d:+d}",
        delta_color="inverse"
    )

    st.info(
        "Lowering the classification threshold reduces "
        "false negatives but increases false positives."
    )

    st.divider()

    # --------------------------------------------------
    # ROC CURVE
    # --------------------------------------------------

    st.subheader("ROC Curve")

    fpr, tpr, _ = roc_curve(y_true, y_score)

    auc = roc_auc_score(y_true, y_score)

    st.metric("ROC-AUC", f"{auc:.4f}")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"Balanced Random Forest ({auc:.4f})",
        line=dict(color="#3b82f6", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color="#94a3b8", dash="dash")
    ))

    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        format_chart(fig),
        use_container_width=True
    )

    st.caption(
        "ROC-AUC measures the model's ability to rank "
        "positive instances above negative instances "
        "across classification thresholds."
    )

    st.divider()

    # --------------------------------------------------
    # PRECISION-RECALL CURVE
    # --------------------------------------------------

    st.subheader("Precision-Recall Curve")

    precision, recall, _ = precision_recall_curve(
        y_true, y_score
    )

    ap = average_precision_score(y_true, y_score)

    baseline = y_true.mean()

    st.metric("Average Precision", f"{ap:.4f}")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=recall,
        y=precision,
        mode="lines",
        name="Balanced Random Forest",
        line=dict(color="#3b82f6", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[baseline, baseline],
        mode="lines",
        name="Positive-Class Prevalence",
        line=dict(color="#f59e0b", dash="dash")
    ))

    fig.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        format_chart(fig),
        use_container_width=True
    )

    st.caption(
        "The precision-recall curve is particularly "
        "informative when evaluating minority-class "
        "detection on imbalanced datasets."
    )

    st.divider()

    # --------------------------------------------------
    # PROBABILITY CALIBRATION
    # --------------------------------------------------

    st.subheader("Probability Calibration Assessment")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Perfect Calibration",
        line=dict(color="#94a3b8", dash="dash")
    ))

    fig.add_trace(go.Scatter(
        x=calibration["Mean_Predicted_Probability"],
        y=calibration["Observed_Frequency"],
        mode="lines+markers",
        name="Balanced Random Forest",
        line=dict(color="#3b82f6", width=3),
        marker=dict(size=8)
    ))

    fig.update_layout(
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Attrition Frequency",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1]
    )

    st.plotly_chart(
        format_chart(fig),
        use_container_width=True
    )

    st.warning(
        "The model exhibits deviations from perfect "
        "calibration. Its prediction scores should not "
        "be interpreted as reliable real-world "
        "attrition probabilities."
    )

    st.divider()

    # --------------------------------------------------
    # BRIER SCORE ANALYSIS
    # --------------------------------------------------

    st.subheader("Brier Score Analysis")

    st.caption(
        "Measures the mean squared error between "
        "predicted probabilities and observed outcomes. "
        "Lower values indicate better performance."
    )

    fig = px.bar(
        brier,
        x="Model",
        y="Brier_Score",
        color="Model",
        text="Brier_Score",
        color_discrete_map={
            "Baseline": "#64748b",
            "Balanced Random Forest": "#3b82f6"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="Brier Score",
        showlegend=False,
        yaxis_rangemode="tozero"
    )

    st.plotly_chart(
        format_chart(fig, height=350, showlegend=False),
        use_container_width=True
    )

    st.info(
        "A lower Brier score than the baseline indicates "
        "improved probability prediction performance. "
        "However, it does not establish that the model "
        "is well calibrated."
    )

    st.divider()

    # --------------------------------------------------
    # EVALUATION FINDINGS
    # --------------------------------------------------

    st.subheader("Evaluation Findings")

    st.markdown("""
    - Threshold optimization improved minority-class recall.
    - The optimized threshold improved the minority-class F1-score.
    - Improved recall came at the cost of reduced precision and accuracy.
    - Threshold adjustment changes classification decisions, not underlying prediction scores.
    - Probability calibration remains an important limitation.
    - Further external validation is required before considering real-world applications.
    """)

    st.warning(
        "This model is intended for experimental and "
        "educational purposes only. It is not a "
        "production-ready employment decision system."
    )
