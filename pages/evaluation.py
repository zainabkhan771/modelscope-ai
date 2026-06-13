import os
import json
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output
import dash_bootstrap_components as dbc
from utils.models import load_trained_model, load_trained_model_name
from utils.evaluation_utils import (
    evaluate_classification, evaluate_regression,
    plot_confusion_matrix, plot_roc_curve,
    plot_predicted_vs_actual, plot_residual_plot
)

dash.register_page(__name__, path='/evaluation', name="3. Evaluation Dashboard")

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("Model Evaluation Dashboard", className="gradient-text mb-2"),
            html.P(id='eval-subtitle', children="Performance metrics and error diagnostic visualizations.", className="text-muted mb-4"),
        ])
    ]),
    
    html.Div(id='evaluation-container', children=[
        # Dynamic contents depending on model load
        html.Div([
            html.Div([
                html.H5("Checking for trained models...", className="text-center text-muted mb-0", style={'padding': '40px'})
            ], className="glass-card")
        ])
    ]),
    
    # Store page-load trigger
    dcc.Interval(id='eval-page-load', interval=1000, max_intervals=1)
])

@callback(
    Output('evaluation-container', 'children'),
    Output('eval-subtitle', 'children'),
    Input('eval-page-load', 'n_intervals')
)
def render_evaluation(n):
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    test_path = os.path.join(CACHE_DIR, "preprocessed_test.csv")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path) or not os.path.exists(test_path):
        return html.Div([
            dbc.Alert([
                html.H5("No Trained Model Found", className="alert-heading"),
                html.P("To view the model evaluation dashboard, you must first upload a dataset and train a model."),
                html.Hr(),
                dbc.Button("Go to Model Training Page", href="/model-training", color="primary", className="btn-primary-custom")
            ], color="warning", className="glass-card p-4")
        ]), "Please train a model before opening this tab."
        
    try:
        # Load files
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            
        problem_type = metadata["problem_type"]
        target_col = metadata["target_column"]
        classes = metadata.get("classes")
        feature_names = metadata["feature_names_out"]
        
        model = load_trained_model()
        model_name = load_trained_model_name()
        
        test_df = pd.read_csv(test_path)
        
        X_test = test_df.drop(columns=['__target__']).values
        y_test = test_df['__target__'].values
        
        subtitle_str = f"Analyzing performance for {model_name} on target variable '{target_col}' ({problem_type.capitalize()})."
        
        if problem_type == 'classification':
            metrics, y_pred, y_prob = evaluate_classification(model, X_test, y_test)
            
            # KPI columns
            kpis = [
                dbc.Col(html.Div([
                    html.H4(f"{metrics['Accuracy']:.4f}", className="kpi-val"),
                    html.Div("Accuracy", className="kpi-label")
                ], className="glass-card text-center"), md=2),
                dbc.Col(html.Div([
                    html.H4(f"{metrics['Precision']:.4f}", className="kpi-val"),
                    html.Div("Precision (W)", className="kpi-label")
                ], className="glass-card text-center"), md=2),
                dbc.Col(html.Div([
                    html.H4(f"{metrics['Recall']:.4f}", className="kpi-val"),
                    html.Div("Recall (W)", className="kpi-label")
                ], className="glass-card text-center"), md=2),
                dbc.Col(html.Div([
                    html.H4(f"{metrics['F1 Score']:.4f}", className="kpi-val"),
                    html.Div("F1 Score (W)", className="kpi-label")
                ], className="glass-card text-center"), md=3),
                dbc.Col(html.Div([
                    html.H4(f"{metrics['ROC AUC']:.4f}" if not np.isnan(metrics['ROC AUC']) else "N/A", className="kpi-val text-indigo"),
                    html.Div("ROC AUC", className="kpi-label")
                ], className="glass-card text-center"), md=3)
            ]
            
            # Build plots
            fig_cm = plot_confusion_matrix(y_test, y_pred, classes)
            fig_roc = plot_roc_curve(y_test, y_prob, classes)
            
            graphs = dbc.Row([
                dbc.Col(html.Div(dcc.Graph(figure=fig_cm), className="glass-card"), lg=6),
                dbc.Col(html.Div(dcc.Graph(figure=fig_roc), className="glass-card"), lg=6)
            ])
            
        else:
            # Regression metrics
            metrics, y_pred = evaluate_regression(model, X_test, y_test)
            
            kpis = [
                dbc.Col(html.Div([
                    html.H4(f"{metrics['MAE']:.4f}", className="kpi-val"),
                    html.Div("MAE", className="kpi-label")
                ], className="glass-card text-center"), md=3),
                dbc.Col(html.Div([
                    html.H4(f"{metrics['MSE']:.4f}", className="kpi-val"),
                    html.Div("MSE", className="kpi-label")
                ], className="glass-card text-center"), md=3),
                dbc.Col(html.Div([
                    html.H4(f"{metrics['RMSE']:.4f}", className="kpi-val"),
                    html.Div("RMSE", className="kpi-label")
                ], className="glass-card text-center"), md=3),
                dbc.Col(html.Div([
                    html.H4(f"{metrics['R² Score']:.4f}", className="kpi-val text-indigo"),
                    html.Div("R² Score", className="kpi-label")
                ], className="glass-card text-center"), md=3)
            ]
            
            # Build plots
            fig_pred_act = plot_predicted_vs_actual(y_test, y_pred)
            fig_residual = plot_residual_plot(y_test, y_pred)
            
            graphs = dbc.Row([
                dbc.Col(html.Div(dcc.Graph(figure=fig_pred_act), className="glass-card"), lg=6),
                dbc.Col(html.Div(dcc.Graph(figure=fig_residual), className="glass-card"), lg=6)
            ])
            
        return html.Div([
            # KPI Summary row
            dbc.Row(kpis, className="mb-4"),
            
            # Graphs row
            graphs
        ]), subtitle_str
        
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return html.Div([
            dbc.Alert(f"Failed to load evaluation: {str(e)}", color="danger", className="mb-3"),
            html.Pre(err_msg, style={'color': '#f43f5e', 'fontSize': '12px', 'background': 'rgba(0,0,0,0.2)', 'padding': '15px'})
        ]), "Evaluation dashboard error."
