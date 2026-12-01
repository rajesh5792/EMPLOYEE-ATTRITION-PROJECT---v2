
import logging
import streamlit as st

from config import (
    APP_TITLE,
    APP_ICON,
    APP_LAYOUT,
    APP_VERSION,
    DEVELOPER_NAME,
    SIDEBAR_TITLE,
    SIDEBAR_SUBTITLE,
    DEFAULT_THRESHOLD,
    PAGES
)


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=APP_LAYOUT,
    initial_sidebar_state="expanded"
)


from utils import load_model

from views import (
    overview,
    dataset_analysis,
    model_comparison,
    threshold_lab,
    model_evaluation,
    prediction,
    findings
)


logger = logging.getLogger(__name__)


# ==================================================
# PAGE REGISTRY
# ==================================================

PAGE_REGISTRY = {
    "Project Overview": overview.render,
    "Dataset Analysis": dataset_analysis.render,
    "Model Comparison": model_comparison.render,
    "Threshold Experimentation": threshold_lab.render,
    "Model Evaluation": model_evaluation.render,
    "Attrition Prediction": prediction.render,
    "Findings & Limitations": findings.render
}


# ==================================================
# NAVIGATION VALIDATION
# ==================================================

if len(PAGES) != len(PAGE_REGISTRY) or set(PAGES) != set(PAGE_REGISTRY):

    st.error(
        "Application navigation configuration is invalid."
    )

    st.stop()


# ==================================================
# MODEL METADATA
# ==================================================

try:

    artifact = load_model()

    model_name = artifact["model_name"]

    optimized_threshold = float(
        artifact["threshold"]
    )

except Exception:

    logger.exception("Model artifact loading failed.")

    st.error(
        "Unable to load the trained model artifact."
    )

    st.info(
        "Check the model file and installed dependencies."
    )

    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title(SIDEBAR_TITLE)

    st.caption(SIDEBAR_SUBTITLE)

    st.divider()

    st.subheader("Navigation")

    selected_page = st.radio(
        "Select a page",
        options=PAGES,
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.divider()

    st.subheader("Selected Model")

    st.markdown(f"**{model_name}**")

    st.caption(
        f"Default Threshold: {DEFAULT_THRESHOLD:.2f}"
    )

    st.caption(
        f"Optimized Threshold: {optimized_threshold:.2f}"
    )

    st.divider()

    st.markdown(f"**Version {APP_VERSION}**")

    st.caption(
        f"Developed by {DEVELOPER_NAME}"
    )

    st.caption(
        "Experimental and Educational Use"
    )


# ==================================================
# PAGE RENDERING
# ==================================================

try:

    PAGE_REGISTRY[selected_page]()

except Exception:

    logger.exception(
        "Failed to render page: %s",
        selected_page
    )

    st.error(
        f"Unable to render {selected_page}."
    )

    st.info(
        "Check the application logs for further details."
    )
