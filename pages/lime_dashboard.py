import os
import json
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
from utils.models import load_trained_model, load_trained_model_name
from utils.lime_utils import explain_local_lime

dash.register_page(__name__, path='/lime-dashboard', name="5. LIME Explanations")

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("LIME Explainability Dashboard", className="gradient-text mb-2"),
            html.P("Local Interpretable Model-agnostic Explanations: understand individual predictions by perturbing inputs.", className="text-muted mb-4"),
        ])
    ]),
    
    html.Div(id='lime-alert-container'),
    
    html.Div(id='lime-main-content', children=[
        dbc.Row([
            # Control panel
            dbc.Col([
                html.Div([
                    html.H5("Select Record to Explain", className="gradient-text mb-3"),
                    
                    html.Label("Choose Test Record Index:", className="text-muted small mb-1"),
                    dcc.Dropdown(
                        id='lime-local-index-dropdown',
                        className="form-control-custom mb-4"
                    ),
                    
                    html.H6("Selected Record Values (Raw):", className="text-indigo mb-2"),
                    html.Div(id='lime-local-record-table-container', className="mb-3")
                ], className="glass-card")
            ], lg=4),
            
            # Visualizations
            dbc.Col([
                html.Div([
                    html.H5("LIME Contribution Analysis", className="gradient-text mb-4"),
                    
                    dcc.Loading(
                        id="loading-lime",
                        type="default",
                        children=[
                            html.Div(id="lime-visuals-container")
                        ]
                    )
                ], className="glass-card", style={'minHeight': '500px'})
            ], lg=8)
        ])
    ])
])

# Callback to check if model exists and set index options
@callback(
    Output('lime-alert-container', 'children'),
    Output('lime-local-index-dropdown', 'options'),
    Output('lime-local-index-dropdown', 'value'),
    Input('lime-alert-container', 'id')  # Dummy input to trigger on load
)
def init_lime_page(dummy):
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    test_path = os.path.join(CACHE_DIR, "preprocessed_test.csv")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path) or not os.path.exists(test_path):
        alert = dbc.Alert([
            html.H5("No Trained Model Found", className="alert-heading"),
            html.P("To generate LIME explanations, you must first upload a dataset and train a model."),
            html.Hr(),
            dbc.Button("Go to Model Training Page", href="/model-training", color="primary", className="btn-primary-custom")
        ], color="warning", className="glass-card p-4")
        return alert, [], None
        
    try:
        test_df = pd.read_csv(test_path)
        test_indices = [{'label': f"Record {i} (Index {i})", 'value': i} for i in range(len(test_df))]
        return None, test_indices, 0
    except Exception as e:
        return dbc.Alert(f"Error initializing page: {str(e)}", color="danger"), [], None

# Callback to show raw values of selected record
@callback(
    Output('lime-local-record-table-container', 'children'),
    Input('lime-local-index-dropdown', 'value'),
    prevent_initial_call=True
)
def update_lime_record_table(instance_idx):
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

# Callback to run local LIME explanations
@callback(
    Output('lime-visuals-container', 'children'),
    Input('lime-local-index-dropdown', 'value'),
    prevent_initial_call=True
)
def compute_local_lime_callback(instance_idx):
    if instance_idx is None:
        return html.P("Please select an instance to explain.", className="text-muted")
        
    try:
        # Load files
        meta_path = os.path.join(CACHE_DIR, "metadata.json")
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            
        feature_names = metadata["feature_names_out"]
        problem_type = metadata["problem_type"]
        classes = metadata.get("classes")
        
        train_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_train.csv"))
        test_df = pd.read_csv(os.path.join(CACHE_DIR, "preprocessed_test.csv"))
        orig_test_x = pd.read_csv(os.path.join(CACHE_DIR, "orig_test_x.csv"))
        
        X_train = train_df.drop(columns=['__target__']).values
        X_test = test_df.drop(columns=['__target__']).values
        
        model = load_trained_model()
        
        # Get original record dict for text insights
        orig_row_dict = orig_test_x.iloc[instance_idx].to_dict()
        
        # Compute local LIME values
        df_lime, fig_lime, summary_text = explain_local_lime(
            model=model,
            X_train=X_train,
            X_test=X_test,
            feature_names=feature_names,
            problem_type=problem_type,
            instance_idx=instance_idx,
            classes=classes,
            orig_row_dict=orig_row_dict
        )
        
        # Save LIME results for reports
        df_lime.to_csv(os.path.join(CACHE_DIR, "last_lime_local.csv"), index=False)
        
        # Highlight positive vs negative impact lists
        pos_impacts = df_lime[df_lime['Weight'] > 0]
        neg_impacts = df_lime[df_lime['Weight'] < 0]
        
        pos_list = [html.Li(f"{row['FeatureCondition']} ({row['Weight']+.0001:.4f})") for _, row in pos_impacts.iterrows()]
        neg_list = [html.Li(f"{row['FeatureCondition']} ({row['Weight']+.0001:.4f})") for _, row in neg_impacts.iterrows()]
        
        return html.Div([
            # Explanation summary
            html.Div([
                html.H6("LIME Summary Explanation:", className="text-indigo mb-2"),
                dcc.Markdown(summary_text, className="text-white mb-0")
            ], className="p-3 border rounded border-secondary mb-4", style={'background': 'rgba(255,255,255,0.02)'}),
            
            dbc.Row([
                # Plotly Chart
                dbc.Col([
                    dcc.Graph(figure=fig_lime)
                ], lg=7),
                
                # Impact lists
                dbc.Col([
                    html.Div([
                        html.H6("Supporting Variables (+)", className="text-success mb-2"),
                        html.Ul(pos_list if pos_list else [html.Li("None", className="text-muted")], 
                                className="small text-muted mb-4", style={'paddingLeft': '20px'}),
                                
                        html.H6("Opposing Variables (-)", className="text-danger mb-2"),
                        html.Ul(neg_list if neg_list else [html.Li("None", className="text-muted")], 
                                className="small text-muted", style={'paddingLeft': '20px'})
                    ], className="p-3 border rounded border-secondary", style={'background': 'rgba(255,255,255,0.02)', 'height': '100%'})
                ], lg=5)
            ])
        ])
        
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        return html.Div([
            dbc.Alert(f"LIME explanation failed: {str(e)}", color="danger"),
            html.Pre(err_msg, style={'color': '#f43f5e'})
        ])
