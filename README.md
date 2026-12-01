
# Employee Attrition Prediction V2

### An Experimental Machine Learning Study on Class Imbalance and Classification Threshold Optimisation

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.65.0-red)
![Version](https://img.shields.io/badge/Version-2.0-green)
![Status](https://img.shields.io/badge/Status-Experimental-yellow)

## Project Overview

Employee Attrition Prediction V2 is an experimental machine learning project designed to investigate the challenges of binary classification on imbalanced datasets.

Unlike conventional employee attrition prediction systems that primarily focus on classification accuracy, this project explores the effectiveness of class weighting, model selection, classification threshold optimisation and probability evaluation.

The project integrates a complete machine learning experimentation workflow with an interactive, modular Streamlit application, enabling users to explore model behaviour, evaluate performance trade-offs and understand the limitations of predictive models.

## Evolution from V1 to V2

Version 1 focused on developing and deploying a machine learning model for employee attrition prediction.

Version 2 extends the project into a more comprehensive experimental study, with greater emphasis on model evaluation, minority-class detection and classification behaviour.

| Aspect | Version 1 | Version 2 |
|---|---|---|
| Primary objective | Attrition prediction | Experimental model evaluation |
| Model evaluation | Conventional classification metrics | Multi-metric comparative analysis |
| Class imbalance | Limited emphasis | Explicit investigation |
| Classification threshold | Conventional threshold | Validation-based optimisation |
| Model comparison | Basic comparison | Stratified cross-validation |
| Probability evaluation | Probability-based prediction | Calibration and Brier score analysis |
| Application architecture | Prediction dashboard | Modular analytical application |
| User interaction | Employee prediction | Interactive threshold experimentation |

## Problem Statement

Employee attrition datasets frequently contain a significantly smaller number of employees who leave an organisation compared to those who remain.

This imbalance can cause machine learning models to favour the majority class, resulting in apparently high accuracy while failing to identify employees belonging to the minority class.

This project investigates the following questions:

- Is classification accuracy sufficient for evaluating an imbalanced classification model?
- How does class weighting influence minority-class detection?
- Can classification threshold optimisation improve recall and F1 score?
- What performance trade-offs arise when prioritising minority-class detection?
- How reliable are the predicted probabilities?

## Dataset Overview

The project uses the IBM HR Analytics Employee Attrition dataset.

| Dataset characteristic | Value |
|---|---:|
| Total records | 1,470 |
| Total columns | 35 |
| Missing values | 0 |
| Employees without attrition | 1,233 |
| Employees with attrition | 237 |
| Majority-class proportion | 83.88% |
| Minority-class proportion | 16.12% |
| Class imbalance ratio | 5.20:1 |

A classifier that predicts every employee as belonging to the majority class could achieve approximately 83.88% accuracy across the full dataset while identifying none of the attrition cases.

This demonstrates why accuracy alone is insufficient for evaluating the effectiveness of an imbalanced classification model.

## Experimental Objectives

- Analyse the characteristics and distribution of the dataset.
- Investigate the impact of class imbalance.
- Compare baseline and machine learning classifiers.
- Evaluate class-weighted classification approaches.
- Optimise the classification threshold using validation predictions.
- Evaluate the selected model on a held-out test dataset.
- Investigate probability calibration and prediction reliability.
- Develop an interactive application for experimental analysis.

## Experimental Methodology

```mermaid
flowchart TD
    A[Employee Attrition Dataset] --> B[Data Exploration]
    B --> C[Data Preprocessing and Feature Selection]
    C --> D[Stratified Train-Test Split]
    D --> E[Training Dataset]
    D --> F[Held-out Test Dataset]
    E --> G[Stratified Cross-Validation]
    G --> H[Model Comparison]
    H --> I[Validation-Based Threshold Optimisation]
    I --> J[Final Model Selection]
    J --> K[Held-out Test Evaluation]
    F --> K
    K --> L[Probability Calibration Analysis]
    L --> M[Model and Results Export]
    M --> N[Interactive Streamlit Application]
```

### Models Evaluated

- Majority-Class Baseline
- Logistic Regression
- Class-Weighted Logistic Regression
- Class-Weighted Random Forest

### Evaluation Metrics

The models are evaluated using multiple classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Average Precision
- Confusion Matrix
- Brier Score

Particular emphasis is placed on recall and F1 score due to the imbalanced nature of the dataset.

## Cross-Validation Results

Models were evaluated using five-fold stratified cross-validation.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Avg. Precision |
|---|---:|---:|---:|---:|---:|---:|
| Majority Baseline | 83.84% | 0.00% | 0.00% | 0.00% | 0.5000 | 0.1616 |
| Logistic Regression | 84.10% | 58.31% | 10.00% | 16.72% | 0.7477 | 0.4525 |
| Balanced Logistic Regression | 69.22% | 30.15% | 67.89% | 41.73% | 0.7467 | 0.4461 |
| Balanced Random Forest | 84.44% | 56.26% | 22.63% | 31.60% | 0.7327 | 0.4268 |

The results demonstrate that models with higher accuracy do not necessarily provide better minority-class detection.

## Classification Threshold Optimisation

Conventional binary classification commonly uses a probability threshold of 0.50.

However, this threshold may not provide the most suitable balance between precision and recall when working with imbalanced datasets.

Threshold optimisation was performed using validation predictions rather than the held-out test dataset.

The objective was to identify the threshold that maximised the F1 score for each candidate model.

### Optimised Validation Results

| Model | Threshold | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Balanced Random Forest | 0.24 | 80.36% | 41.42% | 52.11% | 46.15% |
| Logistic Regression | 0.32 | 84.01% | 50.64% | 41.58% | 45.66% |
| Balanced Logistic Regression | 0.59 | 77.98% | 37.36% | 53.68% | 44.06% |

The class-weighted Random Forest model was selected because it achieved the highest validation F1 score after threshold optimisation.

However, its advantage over Logistic Regression was relatively small, and the results do not establish universal superiority of Random Forest.

## Final Model Configuration

| Parameter | Configuration |
|---|---|
| Selected model | Class-Weighted Random Forest |
| Application model label | Balanced Random Forest |
| Default threshold | 0.50 |
| Optimised threshold | 0.24 |
| Optimisation objective | F1 Score |
| Random state | 42 |
| Input features | 6 |

### Selected Features

- Age
- Monthly Income
- Years at Company
- Job Satisfaction
- Work-Life Balance
- Overtime

## Held-Out Test Results

The selected model was evaluated on a held-out test dataset containing 294 employee records.

| Metric | Default Threshold (0.50) | Optimised Threshold (0.24) | Change |
|---|---:|---:|---:|
| Accuracy | 82.65% | 76.87% | -5.78 pp |
| Precision | 40.00% | 34.33% | -5.67 pp |
| Recall | 17.02% | 48.94% | +31.91 pp |
| F1 Score | 23.88% | 40.35% | +16.47 pp |
| ROC-AUC | 0.7410 | 0.7410 | Unchanged |
| Average Precision | 0.4092 | 0.4092 | Unchanged |

*pp = percentage points. Changes are calculated using the underlying metric values and rounded for presentation.*

### Confusion Matrix Comparison

| Classification outcome | Default threshold | Optimised threshold |
|---|---:|---:|
| True Negatives | 235 | 203 |
| False Positives | 12 | 44 |
| False Negatives | 39 | 24 |
| True Positives | 8 | 23 |

### Key Experimental Findings

- Recall improved from 17.02% to 48.94%.
- F1 score improved from 23.88% to 40.35%.
- The optimised threshold identified 15 additional attrition cases.
- False negatives decreased from 39 to 24.
- False positives increased from 12 to 44.
- Accuracy and precision decreased as minority-class detection improved.
- ROC-AUC and Average Precision remained unchanged because threshold optimisation changes classification decisions rather than the underlying prediction scores.

These findings demonstrate that threshold optimisation can improve minority-class detection without retraining the model, although the improvement introduces additional false-positive classifications.

## Probability Calibration Analysis

Probability evaluation was performed to investigate the reliability of the model's predicted probabilities.

| Probability estimator | Brier Score |
|---|---:|
| Baseline | 0.1343 |
| Selected model | 0.1209 |

A lower Brier score indicates better overall probabilistic prediction performance.

Although the selected model achieved a lower Brier score than the baseline, calibration deviations remain present.

Therefore, the predicted probabilities should be interpreted as experimental model scores rather than reliable real-world employee attrition probabilities.

## Interactive Streamlit Application

The application consists of seven independently organised modules.

### 1. Project Overview

Introduces the research objectives, experimental methodology and key findings.

### 2. Dataset Analysis

Provides interactive exploration of dataset characteristics, feature distributions and class imbalance.

### 3. Model Comparison

Enables comparison of baseline and machine learning classifiers across multiple evaluation metrics.

### 4. Threshold Experimentation

Allows users to interactively modify the classification threshold and investigate its impact on precision, recall, accuracy and F1 score using validation results.

### 5. Model Evaluation

Presents held-out test performance, confusion matrices, probability evaluation and classification trade-offs.

### 6. Attrition Prediction

Allows users to enter hypothetical employee characteristics and compare classification outcomes under default and optimised thresholds.

### 7. Findings and Limitations

Summarises experimental outcomes, methodological limitations and potential directions for future research.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Model training and evaluation |
| SciPy | Scientific computation |
| Plotly | Interactive data visualisation |
| Streamlit | Web application development |
| Joblib | Model serialisation and loading |
| Jupyter Notebook | Machine learning experimentation |
| Git and GitHub | Version control and repository management |

## Application Architecture

```mermaid
flowchart TD
    A[Streamlit Application - app.py]
    B[Centralised Configuration - config.py]
    C[Shared Utilities - utils.py]
    D[Dataset]
    E[Trained Model Artifact]
    F[Experimental Results]
    G[Modular View Components]

    B --> A
    B --> C
    D --> C
    E --> C
    F --> C
    C --> A
    C --> G
    A --> G
    G --> H[Interactive User Interface]
```

The application follows a modular architecture with separation of responsibilities between configuration, shared utility functions, experimental artifacts and user interface components.

Streamlit caching is used to reduce repeated dataset loading and model deserialisation.

## Project Structure

```text
Employee Attrition Project V2/
│
├── .streamlit/
│   └── config.toml
│
├── results/
│   ├── best_thresholds.csv
│   ├── brier_scores.csv
│   ├── calibration_results.csv
│   ├── cross_validation_results.csv
│   ├── test_predictions.csv
│   ├── test_results.csv
│   ├── threshold_analysis.csv
│   └── validation_predictions.csv
│
├── views/
│   ├── __init__.py
│   ├── overview.py
│   ├── dataset_analysis.py
│   ├── model_comparison.py
│   ├── threshold_lab.py
│   ├── model_evaluation.py
│   ├── prediction.py
│   └── findings.py
│
├── .gitignore
├── app.py
├── config.py
├── utils.py
├── HR-Employee-Attrition.csv
├── model_training_v2.ipynb
├── model_v2.pkl
├── requirements.txt
└── README.md
```

## Installation and Local Execution

### Prerequisites

- Python 3.10
- Git
- pip

### 1. Download the Repository

Clone or download the repository and navigate to the project directory.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Verify Dependencies

```bash
python -m pip check
```

### 6. Launch the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## Experimental Reproducibility

The machine learning experimentation workflow is documented in:

`model_training_v2.ipynb`

The notebook contains the model development, evaluation, threshold optimisation and experimental result generation workflow.

The trained model and associated metadata are stored in:

`model_v2.pkl`

The exported experimental results are available in the `results/` directory.

Application dependencies are version-pinned to reduce compatibility issues.

The application has also been tested in a separate virtual environment using the declared deployment dependencies.

Only trusted model artifacts should be loaded using Joblib.

## Limitations

- The dataset contains a relatively small number of employee records.
- The minority class is significantly underrepresented.
- Only a limited number of input features are used.
- The selected model still fails to identify a substantial proportion of attrition cases.
- Threshold optimisation increases false-positive classifications.
- Predicted probabilities are not perfectly calibrated.
- The model has not been externally validated on independent organisational datasets.
- Potential demographic and algorithmic fairness concerns have not been comprehensively evaluated.
- The experimental results may not generalise to real-world employment environments.

## Future Improvements

- Investigate additional class imbalance handling techniques.
- Explore advanced feature engineering and feature selection.
- Evaluate additional classification algorithms.
- Perform systematic hyperparameter optimisation.
- Investigate probability calibration techniques.
- Introduce model explainability using SHAP.
- Conduct subgroup performance and fairness analysis.
- Evaluate the model using independent datasets.
- Explore cost-sensitive classification and threshold selection.
- Introduce automated testing and continuous integration.

## Conclusion

This project demonstrates that classification accuracy alone can provide an incomplete understanding of model performance when working with imbalanced datasets.

Classification threshold optimisation improved minority-class detection and F1 score while introducing measurable reductions in accuracy and precision.

Rather than presenting a single performance metric as evidence of model effectiveness, the project highlights the importance of evaluating machine learning models through multiple complementary metrics, understanding classification trade-offs and acknowledging experimental limitations.

Employee Attrition Prediction V2 serves as an educational implementation of machine learning experimentation, model evaluation and interactive analytical application development.

## Live Application

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen)](https://employee-attrition-lab-v2.streamlit.app/)

## Disclaimer

This project is developed exclusively for experimental and educational purposes.

The application is not intended for automated employment decisions, employee monitoring, termination decisions or real-world human resource management.

## Author

**Rajesh Kannan**

Python Developer | Machine Learning | Data Science & Analytics | Backend Developer

- [GitHub](https://github.com/rajesh5792)
- [LinkedIn](https://www.linkedin.com/in/rajesh-kannan-sd/)
