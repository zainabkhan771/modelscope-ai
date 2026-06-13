import os
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
from utils.preprocessing import PreprocessingPipeline
from utils.models import get_available_models, train_and_save_model

dash.register_page(__name__, path='/model-training', name="2. Model Training")

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("Model Training Module", className="gradient-text mb-2"),
            html.P("Configure preprocessing settings, select target variables, and train machine learning models.", className="text-muted mb-4"),
        ])
    ]),
    
    dbc.Row([
        # Left Panel: Configurations
        dbc.Col([
            html.Div([
                html.H5("1. Target & Problem Configuration", className="gradient-text mb-3"),
                
                html.Div([
                    html.Label("Target Variable (y):", className="text-muted small mb-1"),
                    dcc.Dropdown(
                        id='target-col-dropdown',
                        placeholder="Select Target Column...",
                        className="form-control-custom mb-3"
                    ),
                ]),
                
                html.Div([
                    html.Label("Problem Type:", className="text-muted small mb-1"),
                    dcc.RadioItems(
                        id='problem-type-radio',
                        options=[
                            {'label': html.Span(' Classification', className="ms-2 me-4"), 'value': 'classification'},
                            {'label': html.Span(' Regression', className="ms-2"), 'value': 'regression'}
                        ],
                        value='classification',
                        labelStyle={'display': 'inline-flex', 'alignItems': 'center'},
                        className="text-white mb-4"
                    ),
                ]),
                
                html.H5("2. Preprocessing & Split Options", className="gradient-text mb-3"),
                
                dbc.Row([
                    dbc.Col([
                        html.Label("Test Size Ratio:", className="text-muted small mb-1"),
                        dcc.Slider(
                            id='test-size-slider',
                            min=0.1, max=0.5, step=0.05, value=0.2,
                            marks={i/10: f"{i*10}%" for i in range(1, 6)},
                            className="mb-3"
                        )
                    ], width=12),
                    
                    dbc.Col([
                        html.Label("Random State:", className="text-muted small mb-1"),
                        dcc.Input(
                            id='random-state-input',
                            type='number', value=42, min=1,
                            className="form-control form-control-custom mb-4"
                        )
                    ], md=6),
                ]),
                
                html.H5("3. Model Selection", className="gradient-text mb-3"),
                
                html.Div([
                    html.Label("Algorithm:", className="text-muted small mb-1"),
                    dcc.Dropdown(
                        id='model-select-dropdown',
                        placeholder="Select Model...",
                        className="form-control-custom mb-4"
                    )
                ]),
                
                html.Div([
                    dbc.Button(
                        "Preprocess & Train Model",
                        id='train-btn',
                        color="primary",
                        className="btn-primary-custom w-100",
                        n_clicks=0
                    )
                ])
            ], className="glass-card")
        ], lg=5),
        
        # Right Panel: Results & Diagnostics
        dbc.Col([
            html.Div([
                html.H5("Training Execution Logs", className="gradient-text mb-3"),
                dcc.Loading(
                    id="loading-training",
                    type="default",
                    children=[
                        html.Div(id='training-output-log', children=[
                            html.P("Waiting for configuration and execution...", className="text-muted")
                        ])
                    ]
                )
            ], className="glass-card", style={'minHeight': '520px'})
        ], lg=7)
    ]),
    
    # Store page-load trigger
    dcc.Interval(id='train-page-load', interval=1000, max_intervals=1)
])

# Callback to populate target column choices on page load/dataset cached
@callback(
    Output('target-col-dropdown', 'options'),
    Output('target-col-dropdown', 'value'),
    Input('train-page-load', 'n_intervals')
)
def populate_targets(n):
    cache_path = os.path.join(CACHE_DIR, "raw_data.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        options = [{'label': col, 'value': col} for col in df.columns]
        # Guess default target (last column)
        default_val = df.columns[-1]
        return options, default_val
    return [], None

# Callback to update model list based on classification/regression
@callback(
    Output('model-select-dropdown', 'options'),
    Output('model-select-dropdown', 'value'),
    Input('problem-type-radio', 'value')
)
def update_model_dropdown(problem_type):
    models = get_available_models(problem_type)
    options = [{'label': m, 'value': m} for m in models.keys()]
    default_val = list(models.keys())[-1] if models else None
    return options, default_val

# Callback to execute pipeline fitting and training
@callback(
    Output('training-output-log', 'children'),
    Input('train-btn', 'n_clicks'),
    State('target-col-dropdown', 'value'),
    State('problem-type-radio', 'value'),
    State('test-size-slider', 'value'),
    State('random-state-input', 'value'),
    State('model-select-dropdown', 'value'),
    prevent_initial_call=True
)
def handle_training(n_clicks, target_col, problem_type, test_size, random_state, model_name):
    if not n_clicks:
        return html.P("Waiting for configuration and execution...", className="text-muted")
        
    cache_path = os.path.join(CACHE_DIR, "raw_data.csv")
    if not os.path.exists(cache_path):
        return dbc.Alert("Error: No dataset has been uploaded yet. Please go to the Data Explorer first.", color="danger")
        
    if not target_col:
        return dbc.Alert("Error: Please select a target variable.", color="warning")
        
    if not model_name:
        return dbc.Alert("Error: Please select a model to train.", color="warning")
        
    try:
        # Load Raw Data
        df = pd.read_csv(cache_path)
        
        # 1. Run Preprocessing
        pipeline = PreprocessingPipeline(
            target_column=target_col,
            problem_type=problem_type,
            test_size=test_size,
            random_state=random_state
        )
        
        X_train, X_test, y_train, y_test = pipeline.fit_transform(df)
        
        # 2. Train the model
        model = train_and_save_model(
            model_name=model_name,
            problem_type=problem_type,
            X_train=X_train,
            y_train=y_train
        )
        
        # Build Preprocessing summary
        orig_features = len(pipeline.feature_names_in)
        proc_features = len(pipeline.feature_names_out)
        
        return html.Div([
            dbc.Alert(f"Success! Model '{model_name}' trained successfully.", color="success", className="mb-4"),
            
            html.H6("Execution Performance & Details:", className="text-indigo mb-3"),
            html.Table([
                html.Tr([html.Td("Model Name:", style={'fontWeight': 'bold', 'width': '200px'}), html.Td(model_name)]),
                html.Tr([html.Td("Problem Type:", style={'fontWeight': 'bold'}), html.Td(problem_type.capitalize())]),
                html.Tr([html.Td("Target Variable:", style={'fontWeight': 'bold'}), html.Td(target_col)]),
                html.Tr([html.Td("Original Columns:", style={'fontWeight': 'bold'}), html.Td(f"{orig_features}")]),
                html.Tr([html.Td("Encoded Columns:", style={'fontWeight': 'bold'}), html.Td(f"{proc_features} features")]),
                html.Tr([html.Td("Total Records:", style={'fontWeight': 'bold'}), html.Td(f"{len(df):,}")]),
                html.Tr([html.Td("Training Split size:", style={'fontWeight': 'bold'}), html.Td(f"{len(X_train):,} records ({(1-test_size)*100:.0f}%)")]),
                html.Tr([html.Td("Testing Split size:", style={'fontWeight': 'bold'}), html.Td(f"{len(X_test):,} records ({test_size*100:.0f}%)")]),
            ], style={'width': '100%', 'color': '#e2e8f0', 'lineHeight': '2em'}, className="mb-4"),
            
            html.H6("Preprocessing Summary:", className="text-indigo mb-2"),
            html.Div([
                html.P(f"• Categorical columns handled: {', '.join(pipeline.categorical_cols) if pipeline.categorical_cols else 'None'}", className="mb-1 text-muted"),
                html.P(f"• Numerical columns scaled: {', '.join(pipeline.numeric_cols) if pipeline.numeric_cols else 'None'}", className="mb-1 text-muted"),
                html.P("• Missing values handled automatically (numerical with Median, categorical with Mode).", className="mb-1 text-muted"),
                html.P("• One-hot encoding applied to all categorical features.", className="mb-1 text-muted"),
            ], className="p-3 border rounded border-secondary", style={'background': 'rgba(255,255,255,0.02)'})
        ])
        
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return html.Div([
            dbc.Alert(f"Training Failed: {str(e)}", color="danger", className="mb-3"),
            html.Pre(err_msg, style={'color': '#f43f5e', 'fontSize': '12px', 'background': 'rgba(0,0,0,0.2)', 'padding': '15px'})
        ])
