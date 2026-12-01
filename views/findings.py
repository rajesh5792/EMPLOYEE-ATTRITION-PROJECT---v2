import streamlit as st

from utils import load_results


def render():

    st.title("Experimental Findings")

    st.caption(
        "Key conclusions, experimental limitations "
        "and future research directions"
    )

    # Load experimental results
    test_results = load_results("test_results.csv")

    default = test_results.iloc[0]
    optimized = test_results.iloc[1]

    # ==================================================
    # KEY EXPERIMENTAL OUTCOMES
    # ==================================================

    st.header("Key Experimental Outcomes")

    recall_change = (
        optimized["Recall"] - default["Recall"]
    ) * 100

    f1_change = (
        optimized["F1 Score"] - default["F1 Score"]
    ) * 100

    accuracy_change = (
        optimized["Accuracy"] - default["Accuracy"]
    ) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Recall Improvement",
        f"{recall_change:+.2f} pp"
    )

    col2.metric(
        "F1-score Improvement",
        f"{f1_change:+.2f} pp"
    )

    col3.metric(
        "Accuracy Change",
        f"{accuracy_change:+.2f} pp"
    )

    st.caption(
        "Changes measured on the held-out test dataset. "
        "pp = percentage points."
    )

    st.divider()

    # ==================================================
    # MAJOR RESEARCH FINDINGS
    # ==================================================

    st.header("Major Research Findings")

    st.subheader("01. The Accuracy Paradox")

    st.write(
        "The majority-class baseline achieved high "
        "classification accuracy while failing to "
        "identify any minority-class instances."
    )

    st.write(
        "This demonstrates that accuracy alone is "
        "insufficient for evaluating classification "
        "performance on imbalanced datasets."
    )

    st.subheader("02. Impact of Class Weighting")

    st.write(
        "Class weighting increased the importance of "
        "minority-class samples during model training."
    )

    st.write(
        "The experimental results demonstrate that "
        "class weighting can improve minority-class "
        "detection, although its effectiveness varies "
        "across classification algorithms."
    )

    st.subheader("03. Classification Threshold Optimization")

    st.write(
        "Reducing the classification threshold from "
        "0.50 to 0.24 improved minority-class recall "
        "and F1-score on the held-out test dataset."
    )

    st.info(
        "Threshold optimization changes classification "
        "decisions without retraining the model or "
        "modifying its underlying prediction scores."
    )

    st.subheader("04. Model Selection")

    st.write(
        "Balanced Random Forest achieved the highest "
        "validation F1-score after classification "
        "threshold optimization among the evaluated models."
    )

    st.write(
        "However, the performance difference between "
        "Balanced Random Forest and Logistic Regression "
        "was small."
    )

    st.write(
        "Model selection should therefore depend on "
        "the evaluation objective rather than assuming "
        "that a particular algorithm is universally superior."
    )

    st.subheader("05. Probability Calibration")

    st.write(
        "The selected model achieved a lower Brier score "
        "than the baseline, indicating improved overall "
        "probability prediction performance."
    )

    st.write(
        "However, the calibration curve revealed "
        "deviations from perfect calibration."
    )

    st.warning(
        "Model-generated prediction scores should not "
        "be interpreted as reliable real-world "
        "attrition probabilities."
    )

    st.divider()

    # ==================================================
    # EXPERIMENTAL TRADE-OFFS
    # ==================================================

    st.header("Experimental Trade-offs")

    st.write(
        "Improved minority-class detection was achieved "
        "at the cost of reduced classification precision "
        "and overall accuracy."
    )

    st.dataframe(
        test_results,
        hide_index=True,
        use_container_width=True
    )

    st.write(
        "The optimized threshold identifies more "
        "actual attrition cases but also introduces "
        "additional false-positive predictions."
    )

    st.info(
        "The preferred classification threshold depends "
        "on the relative consequences of false-positive "
        "and false-negative predictions."
    )

    st.divider()

    # ==================================================
    # STUDY LIMITATIONS
    # ==================================================

    st.header("Study Limitations")

    st.markdown(
        """
        - **Limited dataset:** The experiment uses a
          single dataset containing 1,470 employee records.

        - **Restricted feature selection:** Only six
          model input features were considered.

        - **Generalizability:** Performance on other
          employee populations remains unknown.

        - **Probability calibration:** Prediction scores
          exhibit deviations from perfect calibration.

        - **Model selection uncertainty:** Small performance
          differences do not establish statistically
          significant model superiority.

        - **Fairness assessment:** Potential disparities
          across demographic groups were not evaluated.

        - **External validation:** The model has not been
          validated using independent organizational data.
        """
    )

    st.divider()

    # ==================================================
    # FUTURE RESEARCH DIRECTIONS
    # ==================================================

    st.header("Future Research Directions")

    with st.expander("Resampling Techniques"):

        st.write(
            "Investigate oversampling, undersampling "
            "and SMOTE to evaluate their impact on "
            "minority-class detection. Resampling should "
            "be performed within training folds to "
            "prevent data leakage."
        )

    with st.expander("Hyperparameter Optimization"):

        st.write(
            "Explore systematic hyperparameter tuning "
            "to identify configurations that improve "
            "generalization and minority-class performance."
        )

    with st.expander("Probability Calibration"):

        st.write(
            "Evaluate calibration techniques such as "
            "Platt scaling and isotonic regression "
            "using appropriate validation procedures."
        )

    with st.expander("Cost-Sensitive Classification"):

        st.write(
            "Investigate classification thresholds "
            "based on different misclassification costs "
            "rather than maximizing F1-score alone."
        )

    with st.expander("External Validation"):

        st.write(
            "Evaluate the model using independent "
            "datasets to assess its generalizability "
            "across different employee populations."
        )

    with st.expander("Algorithmic Fairness"):

        st.write(
            "Investigate potential performance disparities "
            "across demographic groups and evaluate "
            "appropriate fairness metrics."
        )

    st.divider()

    # ==================================================
    # FINAL CONCLUSION
    # ==================================================

    st.header("Final Conclusion")

    st.write(
        "This experimental study demonstrates that "
        "effective evaluation of imbalanced classification "
        "problems requires more than maximizing accuracy."
    )

    st.write(
        "Class weighting, appropriate evaluation metrics "
        "and classification threshold optimization can "
        "improve minority-class detection while introducing "
        "important performance trade-offs."
    )

    st.write(
        "The results highlight the importance of aligning "
        "model selection and classification decisions "
        "with clearly defined evaluation objectives."
    )

    st.success(
        "The experimental objective was achieved: "
        "threshold optimization improved minority-class "
        "recall and F1-score on the held-out test dataset, "
        "while revealing the associated performance trade-offs."
    )

    st.warning(
        "This project is intended exclusively for "
        "experimental and educational purposes. "
        "It must not be used to make real-world "
        "employment decisions."
    )