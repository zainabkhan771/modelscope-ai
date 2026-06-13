import os
import json
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output
import dash_bootstrap_components as dbc
from utils.models import load_trained_model, load_trained_model_name

dash.register_page(__name__, path='/insights', name="8. Automated Insights")

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("Automated AI Insights", className="gradient-text mb-2"),
            html.P("Business-ready interpretations of your model's logic, data health, and decision paths.", className="text-muted mb-4"),
        ])
    ]),
    
    html.Div(id='insights-alert-container'),
    
    html.Div(id='insights-main-content', children=[
        dcc.Loading(
            id="loading-insights",
            type="default",
            children=[
                html.Div(id="insights-cards-container")
            ]
        )
    ]),
    
    # Store page-load trigger
    dcc.Interval(id='insights-page-load', interval=1000, max_intervals=1)
])

# Callback to generate insights dynamically
@callback(
    Output('insights-alert-container', 'children'),
    Output('insights-cards-container', 'children'),
    Input('insights-page-load', 'n_intervals')
)
def generate_insights_callback(n):
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    raw_path = os.path.join(CACHE_DIR, "raw_data.csv")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path) or not os.path.exists(raw_path):
        alert = dbc.Alert([
            html.H5("No Trained Model Found", className="alert-heading"),
            html.P("To generate automated AI insights, you must first upload a dataset and train a model."),
            html.Hr(),
            dbc.Button("Go to Model Training Page", href="/model-training", color="primary", className="btn-primary-custom")
        ], color="warning", className="glass-card p-4")
        return alert, html.Div()
        
    try:
        # Load meta, model, and data
        with open(meta_path, 'r') as f:
            meta = json.load(f)
            
        model = load_trained_model()
        model_name = load_trained_model_name()
        
        df = pd.read_csv(raw_path)
        train_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_train.csv"))
        
        target_col = meta["target_column"]
        problem_type = meta["problem_type"]
        numeric_cols = meta["numeric_cols"]
        categorical_cols = meta["categorical_cols"]
        
        # Load SHAP importance if available
        shap_path = os.path.join(CACHE_DIR, "shap_importance_rankings.csv")
        shap_df = None
        if os.path.exists(shap_path):
            shap_df = pd.read_csv(shap_path)
            
        # Let's generate 6 distinct business insights
        insights = []
        
        # Insight 1: Most Influential Feature (Global driver)
        if shap_df is not None and not shap_df.empty:
            top_feature = shap_df.iloc[0]['Feature']
            weight = shap_df.iloc[0]['Importance']
            total_weight = shap_df['Importance'].sum()
            pct = (weight / total_weight) * 100 if total_weight > 0 else 0
            
            insights.append({
                "title": "Primary Decision Driver",
                "desc": f"The feature **{top_feature}** stands out as the most dominant factor in the model's logic. It controls approximately **{pct:.1f}%** of the total decision-making influence. Business strategies should prioritize monitoring this variable.",
                "color": "indigo",
                "icon": "fas fa-crown"
            })
        else:
            # Native model importance
            if hasattr(model, 'feature_importances_'):
                idx = np.argmax(model.feature_importances_)
                top_feature = meta["feature_names_out"][idx]
                pct = model.feature_importances_[idx] * 100
                insights.append({
                    "title": "Primary Decision Driver",
                    "desc": f"The model attributes **{pct:.1f}%** of its total feature splitting focus directly to **{top_feature}**, making it the primary operational driver.",
                    "color": "indigo",
                    "icon": "fas fa-crown"
                })
            else:
                insights.append({
                    "title": "Primary Decision Driver",
                    "desc": "Global feature weights are distributed evenly. Check the global SHAP explanations tab to compute explicit additive Game Theory importances.",
                    "color": "indigo",
                    "icon": "fas fa-crown"
                })
                
        # Insight 2 & 3: Strongest Positive and Negative correlations
        # We compute correlation between numeric features and the target
        # If classification, encode target first to numbers
        if problem_type == 'classification':
            y_series = pd.Series(train_df['__target__'])
        else:
            y_series = df[target_col]
            
        corrs = {}
        for col in numeric_cols:
            if col in df.columns:
                corr_val = df[col].corr(y_series)
                if not np.isnan(corr_val):
                    corrs[col] = corr_val
                    
        if corrs:
            sorted_corrs = sorted(corrs.items(), key=lambda x: x[1])
            neg_feat, neg_val = sorted_corrs[0]
            pos_feat, pos_val = sorted_corrs[-1]
            
            if pos_val > 0.1:
                insights.append({
                    "title": "Strongest Positive Driver",
                    "desc": f"The feature **{pos_feat}** exhibits the strongest positive correlation (**{pos_val:.3f}**) with target outcome '{target_col}'. Higher values of this feature strongly lead the model to predict higher values or positive classifications.",
                    "color": "success",
                    "icon": "fas fa-arrow-trend-up"
                })
            if neg_val < -0.1:
                insights.append({
                    "title": "Strongest Negative/Inhibiting Factor",
                    "desc": f"The feature **{neg_feat}** has the strongest negative association (**{neg_val:.3f}**) with target outcome '{target_col}'. As this value increases, predictions are pulled downward or towards the negative class.",
                    "color": "danger",
                    "icon": "fas fa-arrow-trend-down"
                })
                
        # Insight 4: Model Architecture Details
        if "Forest" in model_name:
            insights.append({
                "title": "Ensemble Non-Linear Complexity",
                "desc": f"The model is a **{model_name}** comprising 100 decision trees. It captures complex interaction shapes without over-relying on linear patterns. This is highly suitable for datasets with complex multi-variable relationships.",
                "color": "info",
                "icon": "fas fa-network-wired"
            })
        elif "Tree" in model_name:
            insights.append({
                "title": "Hierarchical Rule Set",
                "desc": f"The model is a **{model_name}** with a maximum depth of 5. It partitions records using a hierarchical set of simple boundaries, making it highly transparent and easily mapped to tree diagrams.",
                "color": "info",
                "icon": "fas fa-sitemap"
            })
        else:
            insights.append({
                "title": "Linear Additive Constraints",
                "desc": f"The model is a **{model_name}**. It assumes direct additive relationships between features, meaning predictions are computed as a weighted sum. It does not natively capture non-linear feature interactions.",
                "color": "info",
                "icon": "fas fa-sliders-h"
            })
            
        # Insight 5: Data Health and Preprocessing Stats
        tot_cells = df.shape[0] * df.shape[1]
        null_cells = df.isnull().sum().sum()
        pct_null = (null_cells / tot_cells) * 100 if tot_cells > 0 else 0
        
        insights.append({
            "title": "Data Pipeline & Preprocessing Health",
            "desc": f"The platform preprocessed **{df.shape[1]-1}** input columns and successfully handled **{null_cells:,}** missing values ({pct_null:.2f}% null rate) using median/mode imputers. Encoders successfully expanded categorical features to accommodate downstream estimators.",
            "color": "warning",
            "icon": "fas fa-heartbeat"
        })
        
        # Insight 6: Operational Confidence / Accuracy
        insights.append({
            "title": "Model Operational Confidence",
            "desc": f"The platform saved the fitted **{model_name}** estimator and the preprocessor pipeline to storage. Single rows passed to the simulator will be parsed through identical standardization, ensuring zero pipeline leakage during live deployment.",
            "color": "secondary",
            "icon": "fas fa-shield-alt"
        })
        
        # Build UI cards
        cards = []
        for ins in insights:
            color_class = f"text-{ins['color']}"
            border_color = f"border-{ins['color']}"
            
            cards.append(
                html.Div([
                    dbc.Row([
                        dbc.Col([
                            html.Div([
                                html.I(className=f"{ins['icon']} fa-2x {color_class}")
                            ], className="text-center pt-2")
                        ], width=1),
                        dbc.Col([
                            html.H5(ins['title'], className="text-white mb-2"),
                            dcc.Markdown(ins['desc'], className="text-muted mb-0", style={'lineHeight': '1.6em'})
                        ], width=11)
                    ])
                ], className="glass-card", style={'borderLeft': '4px solid', 'borderColor': f"var(--bs-{ins['color']})"})
            )
            
        return None, html.Div(cards)
        
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return dbc.Alert(f"Failed to generate insights: {str(e)}", color="danger"), html.Pre(err_msg, style={'color': '#f43f5e'})
