import os
import json
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from utils.models import load_trained_model, load_trained_model_name

dash.register_page(__name__, path='/feature-importance', name="6. Feature Importance Center")

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("Feature Importance Center", className="gradient-text mb-2"),
            html.P("Compare relative global feature impacts across different visualization techniques.", className="text-muted mb-4"),
        ])
    ]),
    
    html.Div(id='fi-alert-container'),
    
    html.Div(id='fi-main-content', children=[
        # Export and KPI row
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.H5("Feature Rankings Summary", className="gradient-text mb-3"),
                    html.Div(id='fi-kpi-container', className="d-flex justify-content-around align-items-center flex-wrap gap-3")
                ], className="glass-card")
            ], lg=8),
            dbc.Col([
                html.Div([
                    html.H5("Actions", className="gradient-text mb-3"),
                    dbc.Button(
                        "Export Rankings (CSV)",
                        id='fi-export-btn',
                        color="success",
                        className="btn-primary-custom w-100 mb-2"
                    ),
                    dcc.Download(id="fi-download-csv")
                ], className="glass-card")
            ], lg=4)
        ]),
        
        # Plots Tab
        dbc.Tabs([
            dbc.Tab(label="Interactive Bar Chart", tab_id="fi-bar-tab", label_class_name="text-white", tab_class_name="glass-card"),
            dbc.Tab(label="Treemap", tab_id="fi-treemap-tab", label_class_name="text-white", tab_class_name="glass-card"),
            dbc.Tab(label="Pie/Donut Chart", tab_id="fi-pie-tab", label_class_name="text-white", tab_class_name="glass-card")
        ], id="fi-plots-tabs", active_tab="fi-bar-tab", className="mb-4"),
        
        dbc.Row([
            # Plot container
            dbc.Col([
                html.Div([
                    dcc.Loading(
                        id="loading-fi-plot",
                        type="default",
                        children=[
                            dcc.Graph(id="fi-active-plot", style={'height': '500px'})
                        ]
                    )
                ], className="glass-card")
            ], lg=7),
            
            # Ranking Table
            dbc.Col([
                html.Div([
                    html.H5("Feature Rankings Table", className="gradient-text mb-3"),
                    dash_table.DataTable(
                        id='fi-rankings-table',
                        columns=[
                            {'name': 'Rank', 'id': 'Rank'},
                            {'name': 'Feature Name', 'id': 'Feature'},
                            {'name': 'Relative Weight', 'id': 'Importance', 'type': 'numeric', 'format': {'specifier': '.4f'}}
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
                        page_size=10,
                        
                    )
                ], className="glass-card")
            ], lg=5)
        ])
    ])
])

# Load or compute feature importance
def get_importance_data():
    shap_path = os.path.join(CACHE_DIR, "shap_importance_rankings.csv")
    if os.path.exists(shap_path):
        df = pd.read_csv(shap_path)
        # Normalize to sum to 1 for easy representation
        total = df['Importance'].sum()
        if total > 0:
            df['Importance'] = df['Importance'] / total
        return df, "SHAP Explainability Model-Agnostic Weight"
        
    # Fallback to Native model importances
    model = load_trained_model()
    model_name = load_trained_model_name()
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    
    if model is None or not os.path.exists(meta_path):
        return None, None
        
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    feature_names = meta["feature_names_out"]
    
    importances = None
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        coef = model.coef_
        # handle multi-class coefficients
        if len(coef.shape) > 1:
            importances = np.abs(coef).mean(axis=0)
        else:
            importances = np.abs(coef)
            
    if importances is not None:
        # Normalize
        total = importances.sum()
        if total > 0:
            importances = importances / total
        df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        return df, "Native Model Attribute Score"
        
    # Uniform if fallback fails
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': [1.0/len(feature_names)] * len(feature_names)
    })
    return df, "Uniform Baseline"

# Callback to check model availability
@callback(
    Output('fi-alert-container', 'children'),
    Output('fi-kpi-container', 'children'),
    Output('fi-rankings-table', 'data'),
    Input('fi-alert-container', 'id'),  # Run on load
    prevent_initial_call=False
)
def check_fi_model_status(dummy):
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        alert = dbc.Alert([
            html.H5("No Trained Model Found", className="alert-heading"),
            html.P("To view feature importances, you must first upload a dataset and train a model."),
            html.Hr(),
            dbc.Button("Go to Model Training Page", href="/model-training", color="primary", className="btn-primary-custom")
        ], color="warning", className="glass-card p-4")
        return alert, [], []
        
    try:
        df_imp, imp_type = get_importance_data()
        if df_imp is None:
            return dbc.Alert("Could not extract feature importances from this model type.", color="danger"), [], []
            
        # Add rank column
        df_imp['Rank'] = range(1, len(df_imp) + 1)
        
        most_imp = df_imp.iloc[0]['Feature']
        least_imp = df_imp.iloc[-1]['Feature']
        
        kpi_elements = [
            html.Div([
                html.Span("Most Influential: ", className="text-muted small"),
                html.Span(most_imp, className="text-indigo font-weight-bold", style={'fontSize': '16px'}),
            ]),
            html.Div([
                html.Span("Least Influential: ", className="text-muted small"),
                html.Span(least_imp, className="text-danger font-weight-bold", style={'fontSize': '16px'}),
            ]),
            html.Div([
                html.Span("Source: ", className="text-muted small"),
                html.Span(imp_type, className="text-white small", style={'backgroundColor': 'rgba(255,255,255,0.05)', 'padding': '4px 8px', 'borderRadius': '4px'}),
            ])
        ]
        
        return None, kpi_elements, df_imp.to_dict('records')
    except Exception as e:
        return dbc.Alert(f"Error: {str(e)}", color="danger"), [], []

# Callback for plot selector
@callback(
    Output('fi-active-plot', 'figure'),
    Input('fi-plots-tabs', 'active_tab'),
    Input('fi-rankings-table', 'data')
)
def update_fi_plot(active_tab, rankings_data):
    if not rankings_data:
        return go.Figure()
        
    df = pd.DataFrame(rankings_data)
    
    if active_tab == 'fi-bar-tab':
        top_10 = df.head(10).sort_values('Importance', ascending=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=top_10['Feature'],
            x=top_10['Importance'],
            orientation='h',
            marker=dict(
                color=top_10['Importance'],
                colorscale='Cividis',
                line=dict(color='rgba(0,0,0,0)', width=0)
            )
        ))
        fig.update_layout(
            title="Top 10 Feature Weights",
            xaxis=dict(title="Relative Importance Weight", gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            margin=dict(l=150, r=40, t=50, b=40)
        )
    elif active_tab == 'fi-treemap-tab':
        # Treemaps must have positive values
        df_tm = df.copy()
        df_tm['Importance'] = df_tm['Importance'].clip(lower=0.0001)
        fig = px.treemap(
            df_tm,
            path=['Feature'],
            values='Importance',
            color='Importance',
            color_continuous_scale='Cividis'
        )
        fig.update_layout(
            title="Feature Hierarchy Treemap",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            margin=dict(l=20, r=20, t=50, b=20)
        )
    elif active_tab == 'fi-pie-tab':
        top_8 = df.head(8).copy()
        others = df['Importance'].iloc[8:].sum() if len(df) > 8 else 0
        if others > 0:
            top_8 = pd.concat([top_8, pd.DataFrame([{'Feature': 'Others', 'Importance': others}])])
            
        fig = px.pie(
            top_8,
            values='Importance',
            names='Feature',
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.Cividis
        )
        fig.update_layout(
            title="Relative Importance Donut Chart",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            margin=dict(l=40, r=40, t=50, b=40)
        )
        
    return fig

# Callback to download CSV file
@callback(
    Output("fi-download-csv", "data"),
    Input("fi-export-btn", "n_clicks"),
    State("fi-rankings-table", "data"),
    prevent_initial_call=True
)
def export_fi_rankings(n_clicks, table_data):
    if not n_clicks or not table_data:
        return None
    df = pd.DataFrame(table_data)
    return dcc.send_data_frame(df.to_csv, "feature_importance_rankings.csv", index=False)
