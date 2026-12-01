
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

from config import (
    DATA_PATH,
    MODEL_PATH,
    RESULTS_DIR,
    DEFAULT_CHART_HEIGHT,
    CHART_FONT_SIZE
)


# ==========================================
# FILE VALIDATION
# ==========================================

def validate_file(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path.name}"
        )


# ==========================================
# DATASET LOADING
# ==========================================

@st.cache_data
def load_data():

    validate_file(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("The dataset is empty.")

    if "Attrition" not in df.columns:
        raise ValueError("Attrition column is missing.")

    if not df["Attrition"].isin(["Yes", "No"]).all():
        raise ValueError(
            "Unexpected or missing values in Attrition column."
        )

    return df


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():

    validate_file(MODEL_PATH)

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise TypeError("Invalid model artifact format.")

    required_keys = {
        "model",
        "model_name",
        "threshold",
        "features"
    }

    missing_keys = required_keys - artifact.keys()

    if missing_keys:
        raise ValueError(
            f"Missing model metadata: {missing_keys}"
        )

    if not 0 <= float(artifact["threshold"]) <= 1:
        raise ValueError(
            "Invalid classification threshold."
        )

    if not hasattr(artifact["model"], "predict_proba"):
        raise TypeError(
            "Model does not support predict_proba."
        )

    if not isinstance(artifact["model_name"], str):
        raise TypeError("Invalid model name.")

    if len(artifact["features"]) == 0:
        raise ValueError("Model feature list is empty.")

    return artifact


# ==========================================
# EXPERIMENTAL RESULTS LOADING
# ==========================================

@st.cache_data
def load_results(filename):

    path = (RESULTS_DIR / filename).resolve()

    if not path.is_relative_to(RESULTS_DIR.resolve()):
        raise ValueError("Invalid results file path.")

    validate_file(path)

    results = pd.read_csv(path)

    if results.empty:
        raise ValueError(
            f"Results file is empty: {filename}"
        )

    return results


# ==========================================
# TEST RESULT SELECTION
# ==========================================

def get_test_results():

    results = load_results("test_results.csv")

    required_columns = {
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Average Precision"
    }

    missing_columns = required_columns - set(results.columns)

    if missing_columns:
        raise ValueError(
            f"Missing result columns: {missing_columns}"
        )

    default = results[
        results["Model"] == "Default Threshold"
    ]

    optimized = results[
        results["Model"] == "Optimized Threshold"
    ]

    if len(default) != 1 or len(optimized) != 1:
        raise ValueError(
            "Expected exactly one result for each threshold."
        )

    return default.iloc[0], optimized.iloc[0]


# ==========================================
# SHARED CHART FORMATTING
# ==========================================

def format_chart(
    fig,
    height=DEFAULT_CHART_HEIGHT,
    showlegend=True
):

    fig.update_layout(
        height=height,
        showlegend=showlegend,
        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20
        ),
        font=dict(size=CHART_FONT_SIZE)
    )

    return fig
