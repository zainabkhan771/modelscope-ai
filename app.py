import os
import json
import pandas as pd
import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc

# Initialize Dash application with multi-page support enabled
app = dash.Dash(
    __name__,
    use_pages=True,
    external_stylesheets=[
        dbc.themes.DARKLY,
        "https://use.fontawesome.com/releases/v6.1.1/css/all.css"
    ],
    suppress_callback_exceptions=True
)

app.title = "ModelScope AI - Explainable ML Analytics"

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"
REPORTS_DIR = "c:\\MLModel\\reports"

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Layout: Sidebar Navigation + Main Content Area
app.layout = html.Div([
    # Sidebar
    html.Div([
        # Brand Header
        html.Div([
            html.I(className="fas fa-radar fa-lg text-indigo me-2", style={'color': '#6366f1'}),
            html.Span("ModelScope AI", className="brand-logo")
        ], className="brand-container"),
        
        html.P("Understand Every Prediction. Trust Every Decision.", 
               className="text-muted small mb-4", style={'fontSize': '11px', 'lineHeight': '1.4em'}),
        
        # Navigation Menu Links
        html.Div([
            dcc.Link(
                html.Span([html.I(className="fas fa-search-plus me-2"), page['name']]),
                href=page['relative_path'],
                className="nav-link-custom",
                id=f"link-{page['module'].replace('.', '-')}"
            ) for page in dash.page_registry.values()
        ], className="flex-grow-1", style={'overflowY': 'auto'}),
        
        html.Hr(style={'borderColor': 'rgba(255,255,255,0.08)'}),
        
        # Global Report Exporter Section
        html.Div([
            html.H6("Report Export Center", className="text-muted small text-uppercase mb-3", style={'letterSpacing': '0.5px'}),
            
            dbc.Button(
                [html.I(className="fas fa-file-invoice-dollar me-2"), "Metrics Report (JSON)"],
                id="export-metrics-btn",
                size="sm", color="secondary",
                className="w-100 mb-2 text-start font-weight-500",
                style={'fontSize': '12px', 'background': 'rgba(255,255,255,0.04)', 'border': '1px solid rgba(255,255,255,0.05)'}
            ),
            
            dbc.Button(
                [html.I(className="fas fa-file-csv me-2"), "Feature Weights (CSV)"],
                id="export-importance-btn",
                size="sm", color="secondary",
                className="w-100 mb-2 text-start font-weight-500",
                style={'fontSize': '12px', 'background': 'rgba(255,255,255,0.04)', 'border': '1px solid rgba(255,255,255,0.05)'}
            ),
            
            dbc.Button(
                [html.I(className="fas fa-file-medical me-2"), "Last Local Expl. (CSV)"],
                id="export-local-btn",
                size="sm", color="secondary",
                className="w-100 text-start font-weight-500",
                style={'fontSize': '12px', 'background': 'rgba(255,255,255,0.04)', 'border': '1px solid rgba(255,255,255,0.05)'}
            ),
            
            # Downloads handlers
            dcc.Download(id="download-global-metrics"),
            dcc.Download(id="download-global-importance"),
            dcc.Download(id="download-global-local"),
            
            html.Div(id="global-export-status", className="text-muted mt-2 small text-center", style={'fontSize': '11px'})
        ], className="p-3 border rounded border-secondary mt-auto", style={'background': 'rgba(0,0,0,0.15)'})
        
    ], className="sidebar"),
    
    # Main content wrapper
    html.Div([
        dash.page_container
    ], className="main-content")
])

# We will edit the layout to add dcc.Location
app.layout.children.append(dcc.Location(id='url', refresh=False))

# Now let's implement the active link coloring callback using dcc.Location
@app.callback(
    [Output(f"link-{page['module'].replace('.', '-')}", "className") for page in dash.page_registry.values()],
    Input('url', 'pathname')
)
def update_sidebar_active_state(pathname):
    classes = []
    for page in dash.page_registry.values():
        if pathname == page['relative_path'] or (pathname == '/' and page['relative_path'] == '/'):
            classes.append("nav-link-custom active")
        else:
            classes.append("nav-link-custom")
    return classes

# Callbacks for Global Exports
@app.callback(
    Output("download-global-metrics", "data"),
    Output("global-export-status", "children"),
    Input("export-metrics-btn", "n_clicks"),
    prevent_initial_call=True
)
def export_global_metrics(n_clicks):
    meta_path = os.path.join(CACHE_DIR, "metadata.json")
    if not os.path.exists(meta_path):
        return None, "Error: Train a model first."
        
    try:
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
            
        # We can construct a clean summary JSON
        summary = {
            "platform": "ModelScope AI - Explainable ML Platform",
            "problem_type": metadata["problem_type"],
            "target_column": metadata["target_column"],
            "features_count": len(metadata["feature_names_out"]),
            "original_columns": metadata["feature_names_in"],
            "numerical_columns": metadata["numeric_cols"],
            "categorical_columns": metadata["categorical_cols"]
        }
        
        # Save to reports folder
        report_path = os.path.join(REPORTS_DIR, "platform_metadata_report.json")
        with open(report_path, "w") as f:
            json.dump(summary, f, indent=4)
            
        return dcc.send_file(report_path), "Metrics report downloaded."
    except Exception as e:
        return None, f"Failed: {str(e)}"

@app.callback(
    Output("download-global-importance", "data"),
    Input("export-importance-btn", "n_clicks"),
    prevent_initial_call=True
)
def export_global_importance(n_clicks):
    shap_path = os.path.join(CACHE_DIR, "shap_importance_rankings.csv")
    if os.path.exists(shap_path):
        return dcc.send_file(shap_path)
    return None

@app.callback(
    Output("download-global-local", "data"),
    Input("export-local-btn", "n_clicks"),
    prevent_initial_call=True
)
def export_global_local_explanation(n_clicks):
    local_path = os.path.join(CACHE_DIR, "last_shap_local.csv")
    if os.path.exists(local_path):
        return dcc.send_file(local_path)
    return None

if __name__ == '__main__':
    # Run server locally
    app.run(host='127.0.0.1', port=8050, debug=True)
