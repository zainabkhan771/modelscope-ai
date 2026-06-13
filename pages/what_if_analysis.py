import os
import json
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output, State, ALL
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from utils.preprocessing import PreprocessingPipeline
from utils.models import load_trained_model, load_trained_model_name
from utils.shap_utils import get_shap_explainer, explain_local_shap

dash.register_page(__name__, path='/what-if-analysis', name="7. What-If Simulator")

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("What-If Scenario Simulator", className="gradient-text mb-2"),
            html.P("Modify feature values on-the-fly and observe immediate updates to predictions and explanations.", className="text-muted mb-4"),
        ])
    ]),
    
    html.Div(id='wi-alert-container'),
    
    html.Div(id='wi-main-content', children=[
        dbc.Row([
            # Left panel: Input controls
            dbc.Col([
                html.Div([
                    html.H5("Base Record Selector", className="gradient-text mb-3"),
                    html.Label("Choose a test record to load:", className="text-muted small mb-1"),
                    dcc.Dropdown(
                        id='wi-record-dropdown',
                        className="form-control-custom mb-3"
                    ),
                    
                    html.Hr(style={'borderColor': 'rgba(255,255,255,0.1)'}),
                    
                    html.H5("Adjust Feature Values", className="gradient-text mb-3"),
                    html.Div(
                        id='wi-inputs-container',
                        style={'maxHeight': '450px', 'overflowY': 'auto', 'paddingRight': '10px'}
                    )
                ], className="glass-card")
            ], lg=5),
            
            # Right panel: Prediction Outputs and SHAP
            dbc.Col([
                # Score Board Card
                html.Div([
                    dbc.Row([
                        dbc.Col([
                            html.Div([
                                html.H5("Updated Prediction", className="gradient-text mb-2"),
                                html.Div(id='wi-prediction-value', className="h2 text-indigo font-weight-bold mb-0")
                            ], className="text-center p-2")
                        ], md=6),
                        dbc.Col([
                            html.Div([
                                html.H5("Probability/Score", className="gradient-text mb-2"),
                                html.Div(id='wi-probability-value', className="h2 text-success font-weight-bold mb-0")
                            ], className="text-center p-2")
                        ], md=6)
                    ])
                ], className="glass-card mb-4"),
                
                # Dynamic SHAP waterfall
                html.Div([
                    html.H5("Updated Local SHAP Explanation", className="gradient-text mb-3"),
                    dcc.Loading(
                        id="loading-wi-shap",
                        type="default",
                        children=[
                            html.Div(id='wi-shap-waterfall-container', className="text-center")
                        ]
                    )
                ], className="glass-card", style={'minHeight': '320px'})
            ], lg=7)
        ])
    ])
])

# Callback to check model status and populate records dropdown
@callback(
    Output('wi-alert-container', 'children'),
    Output('wi-record-dropdown', 'options'),
    Output('wi-record-dropdown', 'value'),
    Input('wi-alert-container', 'id'),  # Run on load
    prevent_initial_call=False
)
def init_wi_page(dummy):
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    test_path = os.path.join(CACHE_DIR, "preprocessed_test.csv")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path) or not os.path.exists(test_path):
        alert = dbc.Alert([
            html.H5("No Trained Model Found", className="alert-heading"),
            html.P("To use the What-If Simulator, you must first upload a dataset and train a model."),
            html.Hr(),
            dbc.Button("Go to Model Training Page", href="/model-training", color="primary", className="btn-primary-custom")
        ], color="warning", className="glass-card p-4")
        return alert, [], None
        
    try:
        orig_test_x = pd.read_csv(os.path.join(CACHE_DIR, "orig_test_x.csv"))
        options = [{'label': f"Record {i}", 'value': i} for i in range(len(orig_test_x))]
        return None, options, 0
    except Exception as e:
        return dbc.Alert(f"Error initializing: {str(e)}", color="danger"), [], None

# Callback to render input fields dynamically based on selected record
@callback(
    Output('wi-inputs-container', 'children'),
    Input('wi-record-dropdown', 'value'),
    prevent_initial_call=True
)
def render_feature_inputs(record_idx):
    if record_idx is None:
        return html.P("Select a record first.", className="text-muted")
        
    try:
        orig_test_x = pd.read_csv(os.path.join(CACHE_DIR, "orig_test_x.csv"))
        orig_train_x = pd.read_csv(os.path.join(CACHE_DIR, "orig_train_x.csv"))
        
        row = orig_test_x.iloc[record_idx]
        
        input_elements = []
        
        for col in orig_test_x.columns:
            val = row[col]
            is_numeric = pd.api.types.is_numeric_dtype(orig_test_x[col])
            
            if is_numeric:
                # Get ranges from train set
                col_min = float(orig_train_x[col].min())
                col_max = float(orig_train_x[col].max())
                
                # Check for equal min/max
                if col_min == col_max:
                    col_max = col_min + 1.0
                    
                input_elements.append(html.Div([
                    html.Label(f"{col} (Range: {col_min:.1f} to {col_max:.1f}):", className="text-muted small mb-1"),
                    dcc.Slider(
                        id={'type': 'wi-input-num', 'index': col},
                        min=col_min, max=col_max,
                        value=float(val),
                        tooltip={"always_visible": True, "placement": "top"},
                        className="mb-3"
                    )
                ]))
            else:
                # Categorical dropdown
                options = [{'label': str(o), 'value': str(o)} for o in orig_train_x[col].dropna().unique()]
                input_elements.append(html.Div([
                    html.Label(f"{col}:", className="text-muted small mb-1"),
                    dcc.Dropdown(
                        id={'type': 'wi-input-cat', 'index': col},
                        options=options,
                        value=str(val),
                        className="form-control-custom mb-3"
                    )
                ]))
                
        return input_elements
        
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return html.Div([
            dbc.Alert(f"Failed to render inputs: {str(e)}", color="danger"),
            html.Pre(err_msg, style={'fontSize': '10px'})
        ])

# Callback to process inputs, make predictions and compute SHAP waterfall
@callback(
    Output('wi-prediction-value', 'children'),
    Output('wi-probability-value', 'children'),
    Output('wi-shap-waterfall-container', 'children'),
    Input({'type': 'wi-input-num', 'index': ALL}, 'value'),
    Input({'type': 'wi-input-cat', 'index': ALL}, 'value'),
    State({'type': 'wi-input-num', 'index': ALL}, 'id'),
    State({'type': 'wi-input-cat', 'index': ALL}, 'id'),
    prevent_initial_call=True
)
def update_predictions_simulation(num_vals, cat_vals, num_ids, cat_ids):
    if not num_ids and not cat_ids:
        return "N/A", "N/A", html.P("No features parsed.", className="text-muted")
        
    try:
        # Load Preprocessor and Model
        pipeline = PreprocessingPipeline.load()
        model = load_trained_model()
        model_name = load_trained_model_name()
        
        # Build raw record dictionary from dynamic inputs
        raw_record = {}
        for nid, val in zip(num_ids, num_vals):
            raw_record[nid['index']] = val
        for cid, val in zip(cat_ids, cat_vals):
            raw_record[cid['index']] = val
            
        # 1. Run Preprocessing pipeline on single record
        processed_x = pipeline.transform_single(raw_record)
        
        # 2. Make prediction
        pred = model.predict(processed_x)[0]
        
        # 3. Calculate probability/score
        prob_str = "N/A"
        if pipeline.problem_type == 'classification':
            pred_class = pipeline.label_encoder.classes_[int(pred)] if pipeline.label_encoder else str(pred)
            pred_val_str = str(pred_class)
            
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(processed_x)[0]
                prob_str = f"{proba[int(pred)]*100:.2f}%"
        else:
            pred_val_str = f"{pred:.4f}"
            prob_str = "N/A (Regressor)"
            
        # 4. Update SHAP local explanation for the simulated row
        train_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_train.csv"))
        X_train = train_df.drop(columns=['__target__']).values
        
        # We pass this simulated row as a test dataset of length 1
        dummy_X_test = processed_x
        
        _, _, waterfall_base64, _ = explain_local_shap(
            model=model,
            X_train=X_train,
            X_test=dummy_X_test,
            model_name=model_name,
            feature_names=pipeline.feature_names_out,
            instance_idx=0,
            orig_row_dict=raw_record
        )
        
        shap_img = html.Img(src=waterfall_base64, style={'width': '80%', 'borderRadius': '8px'})
        
        return pred_val_str, prob_str, shap_img
        
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return "Error", "Error", html.Div([
            dbc.Alert(f"Simulation Prediction Failed: {str(e)}", color="danger"),
            html.Pre(err_msg, style={'color': '#f43f5e', 'fontSize': '10px'})
        ])
