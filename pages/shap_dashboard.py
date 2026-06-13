import os
import json
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
from utils.models import load_trained_model, load_trained_model_name
from utils.shap_utils import compute_global_shap, plot_shap_bar_chart, explain_local_shap

dash.register_page(__name__, path='/shap-dashboard', name="4. SHAP Explanations")

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("SHAP Explainability Dashboard", className="gradient-text mb-2"),
            html.P("Analyze global model patterns and explain individual predictions using Shapley additive explanations.", className="text-muted mb-4"),
        ])
    ]),
    
    html.Div(id='shap-alert-container'),
    
    dbc.Tabs([
        dbc.Tab(label="Global Explanations", tab_id="global-tab", label_class_name="text-white", tab_class_name="glass-card"),
        dbc.Tab(label="Local Explanations", tab_id="local-tab", label_class_name="text-white", tab_class_name="glass-card")
    ], id="shap-tabs", active_tab="global-tab", className="mb-4"),
    
    html.Div(id="shap-tab-content")
])

@callback(
    Output('shap-alert-container', 'children'),
    Output('shap-tab-content', 'children'),
    Input('shap-tabs', 'active_tab')
)
def render_shap_tabs(active_tab):
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    test_path = os.path.join(CACHE_DIR, "preprocessed_test.csv")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path) or not os.path.exists(test_path):
        alert = dbc.Alert([
            html.H5("No Trained Model Found", className="alert-heading"),
            html.P("To generate SHAP explanations, you must first upload a dataset and train a model."),
            html.Hr(),
            dbc.Button("Go to Model Training Page", href="/model-training", color="primary", className="btn-primary-custom")
        ], color="warning", className="glass-card p-4")
        return alert, html.Div()
        
    try:
        # Load files
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            
        problem_type = metadata["problem_type"]
        feature_names = metadata["feature_names_out"]
        
        # Load data
        train_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_train.csv"))
        test_df = pd.read_csv(test_path)
        orig_test_x = pd.read_csv(os.path.join(CACHE_DIR, "orig_test_x.csv"))
        
        X_train = train_df.drop(columns=['__target__']).values
        X_test = test_df.drop(columns=['__target__']).values
        
        model = load_trained_model()
        model_name = load_trained_model_name()
        
        if active_tab == "global-tab":
            # Global tab content
            # Add a loading spinner around the computation
            return None, dcc.Loading(
                id="loading-shap-global",
                type="default",
                children=[
                    html.Div(id="shap-global-inner-content")
                ]
            )
            
        elif active_tab == "local-tab":
            # Local tab content
            test_indices = [{'label': f"Record {i} (Index {i})", 'value': i} for i in range(len(test_df))]
            
            local_layout = dbc.Row([
                # Left control panel
                dbc.Col([
                    html.Div([
                        html.H5("Select Record to Explain", className="gradient-text mb-3"),
                        
                        html.Label("Choose Test Record Index:", className="text-muted small mb-1"),
                        dcc.Dropdown(
                            id='shap-local-index-dropdown',
                            options=test_indices,
                            value=0 if test_indices else None,
                            className="form-control-custom mb-4"
                        ),
                        
                        html.H6("Selected Record Values (Raw):", className="text-indigo mb-2"),
                        html.Div(id='shap-local-record-table-container', className="mb-3")
                    ], className="glass-card")
                ], lg=4),
                
                # Right explain charts
                dbc.Col([
                    html.Div([
                        html.H5("SHAP Local Visualizations", className="gradient-text mb-4"),
                        
                        dcc.Loading(
                            id="loading-shap-local",
                            type="default",
                            children=[
                                html.Div(id="shap-local-visuals-container")
                            ]
                        )
                    ], className="glass-card", style={'minHeight': '500px'})
                ], lg=8)
            ])
            return None, local_layout
            
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return dbc.Alert(f"SHAP Page Error: {str(e)}", color="danger"), html.Pre(err_msg, style={'color': '#f43f5e', 'fontSize': '12px'})

# Callback to load global SHAP computations in background
@callback(
    Output('shap-global-inner-content', 'children'),
    Input('shap-tabs', 'active_tab'),
    prevent_initial_call=False
)
def compute_global_shap_callback(active_tab):
    if active_tab != "global-tab":
        return html.Div()
        
    try:
        # Load files
        meta_path = os.path.join(CACHE_DIR, "metadata.json")
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            
        feature_names = metadata["feature_names_out"]
        
        train_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_train.csv"))
        test_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_test.csv"))
        
        X_train = train_df.drop(columns=['__target__']).values
        X_test = test_df.drop(columns=['__target__']).values
        
        model = load_trained_model()
        model_name = load_trained_model_name()
        
        # Compute global SHAP values
        importance_df, beeswarm_base64 = compute_global_shap(
            model=model,
            X_train=X_train,
            X_test=X_test,
            model_name=model_name,
            feature_names=feature_names
        )
        
        # Save feature importance rankings for Feature Importance page
        importance_df.to_csv(os.path.join(CACHE_DIR, "shap_importance_rankings.csv"), index=False)
        
        fig_bar = plot_shap_bar_chart(importance_df)
        
        # Convert table to dict list
        rankings_data = importance_df.head(10).to_dict('records')
        
        return html.Div([
            dbc.Row([
                # Interactive bar plot
                dbc.Col([
                    html.Div(dcc.Graph(figure=fig_bar), className="p-2")
                ], lg=6),
                
                # Matplotlib beeswarm image
                dbc.Col([
                    html.Div([
                        html.H6("SHAP Beeswarm Summary Plot", className="text-center text-white mb-2"),
                        html.Img(src=beeswarm_base64, style={'width': '100%', 'borderRadius': '8px'})
                    ], className="p-2 text-center")
                ], lg=6)
            ], className="mb-4"),
            
            dbc.Row([
                # Feature rankings table
                dbc.Col([
                    html.Div([
                        html.H5("Top 10 Important Features (Global SHAP)", className="gradient-text mb-3"),
                        dash_table.DataTable(
                            data=rankings_data,
                            columns=[
                                {'name': 'Feature Name', 'id': 'Feature'},
                                {'name': 'Mean Absolute SHAP Value', 'id': 'Importance', 'type': 'numeric', 'format': {'specifier': '.4f'}}
                            ],
                            style_header={
                                'backgroundColor': 'rgba(15, 23, 42, 0.9)',
                                'color': '#94a3b8',
                                'fontWeight': 'bold'
                            },
                            style_data={
                                'backgroundColor': 'rgba(30, 41, 59, 0.3)',
                                'color': '#f8fafc'
                            },
                            
                        )
                    ], className="p-2")
                ], width=12)
            ])
        ])
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return html.Div([
            dbc.Alert(f"Global SHAP calculation failed: {str(e)}", color="danger"),
            html.Pre(err_msg, style={'color': '#f43f5e'})
        ])

# Callback to show raw values of selected record
@callback(
    Output('shap-local-record-table-container', 'children'),
    Input('shap-local-index-dropdown', 'value'),
    prevent_initial_call=False
)
def update_selected_record_table(instance_idx):
    if instance_idx is None:
        return html.P("No record selected.", className="text-muted")
        
    orig_path = os.path.join(CACHE_DIR, "orig_test_x.csv")
    if not os.path.exists(orig_path):
        return html.P("No test dataset cached.", className="text-muted")
        
    df = pd.read_csv(orig_path)
    if instance_idx >= len(df):
        return html.P("Invalid record index.", className="text-danger")
        
    row = df.iloc[instance_idx]
    row_df = pd.DataFrame({
        "Feature": row.index,
        "Raw Value": row.values
    })
    
    return dash_table.DataTable(
        data=row_df.to_dict('records'),
        columns=[{'name': 'Feature', 'id': 'Feature'}, {'name': 'Value', 'id': 'Raw Value'}],
        style_table={'overflowY': 'auto', 'maxHeight': '300px'},
        style_header={
            'backgroundColor': 'rgba(15, 23, 42, 0.9)',
            'color': '#94a3b8',
            'fontWeight': 'bold'
        },
        style_data={
            'backgroundColor': 'rgba(30, 41, 59, 0.3)',
            'color': '#f8fafc',
            'fontSize': '12px'
        },
        
    )

# Callback to run local SHAP explanations
@callback(
    Output('shap-local-visuals-container', 'children'),
    Input('shap-local-index-dropdown', 'value'),
    prevent_initial_call=False
)
def compute_local_shap_callback(instance_idx):
    if instance_idx is None:
        return html.P("Please select an instance to explain.", className="text-muted")
        
    try:
        # Load files
        meta_path = os.path.join(CACHE_DIR, "metadata.json")
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            
        feature_names = metadata["feature_names_out"]
        
        train_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_train.csv"))
        test_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_test.csv"))
        orig_test_x = pd.read_csv(os.path.join(CACHE_DIR, "orig_test_x.csv"))
        
        X_train = train_df.drop(columns=['__target__']).values
        X_test = test_df.drop(columns=['__target__']).values
        
        model = load_trained_model()
        model_name = load_trained_model_name()
        
        # Get original record dict for text insights
        orig_row_dict = orig_test_x.iloc[instance_idx].to_dict()
        
        # Compute local SHAP values
        exp_df, text_insights, waterfall_base64, force_html = explain_local_shap(
            model=model,
            X_train=X_train,
            X_test=X_test,
            model_name=model_name,
            feature_names=feature_names,
            instance_idx=instance_idx,
            orig_row_dict=orig_row_dict
        )
        
        # Save local SHAP details for downloads or reports
        exp_df.to_csv(os.path.join(CACHE_DIR, "last_shap_local.csv"), index=False)
        
        # Bullet list for text insights
        insights_bullets = [html.Li(dcc.Markdown(ins)) for ins in text_insights]
        
        return html.Div([
            # Force Plot iframe first
            html.Div([
                html.H6("SHAP Force Plot", className="text-white mb-2"),
                html.Iframe(
                    srcDoc=force_html,
                    style={'width': '100%', 'height': '140px', 'border': 'none', 'borderRadius': '8px', 'background': '#0b0f19'}
                )
            ], className="mb-4"),
            
            # Waterfall and Text side-by-side
            dbc.Row([
                # Waterfall image
                dbc.Col([
                    html.Div([
                        html.H6("SHAP Waterfall Contribution Plot", className="text-white mb-2"),
                        html.Img(src=waterfall_base64, style={'width': '100%', 'borderRadius': '8px'})
                    ], className="text-center")
                ], lg=7),
                
                # Text Insights
                dbc.Col([
                    html.Div([
                        html.H6("Individual Feature Contributions", className="text-indigo mb-2"),
                        html.Ul(insights_bullets, className="text-muted small", style={'paddingLeft': '20px', 'lineHeight': '1.8em'})
                    ], className="p-3 border rounded border-secondary", style={'background': 'rgba(255,255,255,0.02)', 'height': '100%'})
                ], lg=5)
            ])
        ])
        
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return html.Div([
            dbc.Alert(f"Local SHAP calculation failed: {str(e)}", color="danger"),
            html.Pre(err_msg, style={'color': '#f43f5e'})
        ])
