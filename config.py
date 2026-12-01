
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "HR-Employee-Attrition.csv"

MODEL_PATH = BASE_DIR / "model_v2.pkl"

RESULTS_DIR = BASE_DIR / "results"


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

APP_TITLE = "Employee Attrition Prediction V2"

APP_ICON = "👥"

APP_LAYOUT = "wide"

APP_VERSION = "2.0"

DEVELOPER_NAME = "Rajesh Kannan"

SIDEBAR_TITLE = "Employee Attrition V2"

SIDEBAR_SUBTITLE = "Machine Learning Experimental Study"


# ==========================================
# NAVIGATION
# ==========================================

PAGES = [
    "Project Overview",
    "Dataset Analysis",
    "Model Comparison",
    "Threshold Experimentation",
    "Model Evaluation",
    "Attrition Prediction",
    "Findings & Limitations"
]


# ==========================================
# CHART COLOURS
# ==========================================

PRIMARY_COLOR = "#3B82F6"
SECONDARY_COLOR = "#F59E0B"
SUCCESS_COLOR = "#22C55E"
DANGER_COLOR = "#EF4444"
NEUTRAL_COLOR = "#94A3B8"

CLASS_COLORS = {
    "No": PRIMARY_COLOR,
    "Yes": SECONDARY_COLOR
}

METRIC_COLORS = {
    "Accuracy": PRIMARY_COLOR,
    "Precision": SECONDARY_COLOR,
    "Recall": SUCCESS_COLOR,
    "F1 Score": "#A855F7"
}


# ==========================================
# CHART CONFIGURATION
# ==========================================

DEFAULT_CHART_HEIGHT = 400

CHART_FONT_SIZE = 13


# ==========================================
# MODEL CONFIGURATION
# ==========================================

DEFAULT_THRESHOLD = 0.50

RANDOM_STATE = 42


# ==========================================
# DISCLAIMER
# ==========================================

DISCLAIMER = (
    "This application is intended exclusively for "
    "experimental and educational purposes. "
    "It must not be used to make real-world "
    "employment decisions."
)
