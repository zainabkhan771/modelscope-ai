# ModelScope AI – Explainable Machine Learning Analytics Platform

> **"Understand Every Prediction. Trust Every Decision."**

ModelScope AI is a production-ready, fully functional end-to-end web application that enables users to train machine learning models and understand exactly why predictions were made through interactive Explainable AI (XAI) visualizations. By bridging the gap between high accuracy and transparency, it is perfect for industries like finance, healthcare, insurance, and risk analytics where trust is critical.

---

## Key Features

1. **Dataset Upload & Exploration**: Drag and drop CSV/Excel datasets. View summaries, statistics, correlation heatmaps, and feature distributions.
2. **Automated Data Preprocessing**: Automatic handling of missing values (median/mode) and categorical encoding (one-hot encoding) combined with robust scaling.
3. **Model Training Module**: Choose classification (Logistic Regression, Decision Trees, Random Forests) or regression (Linear Regression, Random Forests) algorithms with custom train-test splits and random seeds.
4. **Interactive Evaluation Dashboard**: Inspect confusion matrices, ROC curves, residuals, and prediction-vs-actual scatters.
5. **SHAP Explainability Center**: Analyze global feature beeswarm distributions and trace local prediction waterfall and force plots.
6. **LIME Diagnostic Tab**: Interpret predictions by perturbing inputs locally to generate exact positive and negative boundary weights.
7. **What-If Scenario Simulator**: Modify feature values dynamically in real-time and observe immediate updates to predictions and local explanations without retraining the model.
8. **Automated AI Insights**: At least 5 business-friendly, automatically generated textual insights analyzing decision drivers and data health.
9. **Global Report Exporter**: Download model performance metrics (JSON), feature importance weights (CSV), and local explanations (CSV) instantly.

---

## Directory Structure

```
xai-dashboard/
├── app.py                      # Main entry point and sidebar layout
├── requirements.txt            # Package dependencies
├── generate_sample_data.py     # Script to generate sample classification/regression CSVs
├── README.md                   # Setup and user guide
├── assets/
│   └── custom.css              # Custom styling, fonts, and dark theme
├── models/                     # Saved joblib models and preprocessors
├── reports/                    # Generated reports
├── pages/                      # Multi-page Dash layout
│   ├── data_explorer.py        # Dataset preview and visualizations
│   ├── model_training.py       # Model selector and training triggers
│   ├── evaluation.py           # Metrics and plots (Confusion matrix, residuals)
│   ├── shap_dashboard.py       # Global & Local SHAP interpretations
│   ├── lime_dashboard.py       # Local LIME feature contributions
│   ├── feature_importance.py   # Global feature importances
│   ├── what_if_analysis.py     # Interactive simulator
│   └── insights.py             # Automated AI insights generator
└── utils/                      # Helper modules
    ├── preprocessing.py        # Custom data preprocessing pipeline
    ├── models.py               # Model training helpers
    ├── shap_utils.py           # SHAP computation and Plotly wrappers
    ├── lime_utils.py           # LIME computation and Plotly wrappers
    ├── evaluation_utils.py     # Evaluation metrics and charts
    └── report_generator.py     # CSV/JSON report export utilities
```

---

## Installation & Setup

1. **Clone or navigate** to the project directory:
   ```bash
   cd c:\MLModel
   ```

2. **Install requirements**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate sample datasets** to test classification and regression models:
   ```bash
   python generate_sample_data.py
   ```
   This generates:
   - `classification_dataset.csv` (Credit approval scenario)
   - `regression_dataset.csv` (House prices scenario)

4. **Launch the web platform**:
   ```bash
   python app.py
   ```
   Open your browser and navigate to `http://127.0.0.1:8050/`.

---

## Step-by-Step Platform Walkthrough

### Step 1: Upload a Dataset
- Open the **Data Explorer** tab.
- Drag and drop `classification_dataset.csv` into the upload zone.
- Review the dataset preview, feature counts, missing cells, and the correlation heatmap.

### Step 2: Configure & Train Model
- Open the **Model Training** page.
- Select your target variable (e.g., `Approved`).
- Verify the problem type is **Classification**.
- Select a model (e.g., **Random Forest Classifier**).
- Click **Preprocess & Train Model**.
- Read the generated logs and check the encoding/split metrics.

### Step 3: Evaluate Performance
- Open the **Evaluation Dashboard**.
- Review Accuracy, Precision, Recall, F1, and ROC AUC metrics.
- Examine the Confusion Matrix and ROC Curve.

### Step 4: Explore Explainability
- Go to the **SHAP** and **LIME** dashboards.
- Explore the global Beeswarm plot and Bar charts to see which features matter most.
- Select individual records (e.g. Record 0) to view local Waterfall, Force plots, and plain-English explanation sentences.

### Step 5: What-If Simulator
- Go to the **What-If Simulator**.
- Load any record.
- Slide numerical features (e.g., raise `Income` or lower `Debt_Ratio`) or select categorical drop-downs.
- Observe the predicted class probability and SHAP Waterfall chart update instantly!
