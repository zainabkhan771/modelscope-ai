import io
import os
import base64
import json
import pandas as pd
import numpy as np
import dash
from dash import dcc, html, callback, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go

dash.register_page(__name__, path='/', name="1. Data Explorer")

CACHE_DIR = "c:\\MLModel\\.cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def parse_contents(contents, filename):
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    try:
        if 'csv' in filename:
            # Assume that the user uploaded a CSV file
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
            return df
        elif 'xls' in filename:
            # Assume that the user uploaded an excel file
            df = pd.read_excel(io.BytesIO(decoded))
            return df
    except Exception as e:
        print(e)
        return None
    return None

layout = html.Div([
    dbc.Row([
        dbc.Col([
            html.H2("Dataset Explorer", className="gradient-text mb-2"),
            html.P("Upload your tabular data, preview summaries, and explore distributions.", className="text-muted mb-4"),
        ])
    ]),
    
    dbc.Row([
        dbc.Col([
            dcc.Upload(
                id='upload-data',
                children=html.Div([
                    html.I(className="fas fa-cloud-upload-alt fa-2x text-indigo mb-2"),
                    html.P('Drag and Drop or Select a CSV/Excel File', className="mb-0", style={'fontWeight': '500'}),
                    html.Small('Supports .csv and .xlsx files', className="text-muted")
                ]),
                className="upload-area glass-card d-flex flex-column align-items-center justify-content-center",
                multiple=False
            ),
        ], width=12)
    ]),
    
    html.Div(id='explorer-content', children=[
        # Placeholder before data upload
        html.Div([
            html.Div([
                html.H5("No Dataset Loaded", className="text-center text-muted mb-0", style={'padding': '40px'})
            ], className="glass-card")
        ])
    ])
])

@callback(
    Output('explorer-content', 'children'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_explorer(contents, filename):
    if contents is None:
        # Check if cache raw_data.csv already exists to persist on page refresh
        cache_path = os.path.join(CACHE_DIR, "raw_data.csv")
        if os.path.exists(cache_path):
            try:
                df = pd.read_csv(cache_path)
            except Exception:
                return html.Div([
                    html.Div([
                        html.H5("Please upload a valid CSV/Excel file to start.", className="text-center text-muted mb-0", style={'padding': '40px'})
                    ], className="glass-card")
                ])
        else:
            return html.Div([
                html.Div([
                    html.H5("Please upload a valid CSV/Excel file to start.", className="text-center text-muted mb-0", style={'padding': '40px'})
                ], className="glass-card")
            ])
    else:
        df = parse_contents(contents, filename)
        if df is None:
            return html.Div([
                dbc.Alert("Error parsing file. Please ensure it is a valid CSV or Excel file.", color="danger")
            ], className="mt-3")
        
        # Save to cache
        df.to_csv(os.path.join(CACHE_DIR, "raw_data.csv"), index=False)
        
    # Dataset details
    rows, cols = df.shape
    missing_cells = df.isnull().sum().sum()
    pct_missing = (missing_cells / (rows * cols)) * 100 if (rows * cols) > 0 else 0
    
    # Calculate column stats
    stats_list = []
    for col in df.columns:
        null_count = df[col].isnull().sum()
        pct_null = (null_count / rows) * 100
        stats_list.append({
            "Column Name": col,
            "Data Type": str(df[col].dtype),
            "Null Count": null_count,
            "Null %": f"{pct_null:.2f}%",
            "Unique Values": df[col].nunique(),
            "Sample Value": str(df[col].dropna().iloc[0]) if len(df[col].dropna()) > 0 else "N/A"
        })
    stats_df = pd.DataFrame(stats_list)
    
    # Dropdowns for interactive plots
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()
    
    # Correlation matrix heatmap
    corr_fig = go.Figure()
    if len(numerical_cols) > 1:
        corr_matrix = df[numerical_cols].corr()
        corr_fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1
        )
        corr_fig.update_layout(
            title={
                'text': "Correlation Heatmap (Numeric Features)",
                'y':0.95, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top'
            },
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            margin=dict(l=40, r=40, t=60, b=40)
        )
    
    return html.Div([
        # KPI Row
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.Div([
                        html.H4(f"{rows:,}", className="kpi-val"),
                        html.Div("Total Records", className="kpi-label")
                    ], className="kpi-container")
                ], className="glass-card text-center")
            ], md=3),
            dbc.Col([
                html.Div([
                    html.Div([
                        html.H4(f"{cols}", className="kpi-val"),
                        html.Div("Total Features", className="kpi-label")
                    ], className="kpi-container")
                ], className="glass-card text-center")
            ], md=3),
            dbc.Col([
                html.Div([
                    html.Div([
                        html.H4(f"{missing_cells:,}", className="kpi-val text-warning"),
                        html.Div("Missing Values", className="kpi-label")
                    ], className="kpi-container")
                ], className="glass-card text-center")
            ], md=3),
            dbc.Col([
                html.Div([
                    html.Div([
                        html.H4(f"{pct_missing:.2f}%", className="kpi-val text-warning"),
                        html.Div("Missing Data %", className="kpi-label")
                    ], className="kpi-container")
                ], className="glass-card text-center")
            ], md=3),
        ], className="mb-4"),
        
        # Preview and stats row
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.H5("Dataset Preview (First 8 Rows)", className="gradient-text mb-3"),
                    dash_table.DataTable(
                        data=df.head(8).to_dict('records'),
                        columns=[{'name': i, 'id': i} for i in df.columns],
                        style_table={'overflowX': 'auto'},
                        style_header={
                            'backgroundColor': 'rgba(15, 23, 42, 0.9)',
                            'color': '#94a3b8',
                            'fontWeight': 'bold',
                            'border': '1px solid rgba(255,255,255,0.08)'
                        },
                        style_data={
                            'backgroundColor': 'rgba(30, 41, 59, 0.3)',
                            'color': '#f8fafc',
                            'border': '1px solid rgba(255,255,255,0.05)'
                        },
                        page_size=8,
                        
                    )
                ], className="glass-card")
            ], width=12)
        ]),
        
        # Stats summary table and Heatmap
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.H5("Feature Schema Summary", className="gradient-text mb-3"),
                    dash_table.DataTable(
                        data=stats_df.to_dict('records'),
                        columns=[{'name': i, 'id': i} for i in stats_df.columns],
                        style_table={'overflowY': 'auto', 'maxHeight': '400px'},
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
            ], lg=7),
            
            dbc.Col([
                html.Div([
                    dcc.Graph(figure=corr_fig, id='corr-heatmap', style={'height': '430px'}) if len(numerical_cols) > 1 else 
                    html.P("Correlation heatmap requires at least 2 numerical features.", className="text-center text-muted pt-5")
                ], className="glass-card")
            ], lg=5)
        ]),
        
        # Interactive Distribution Plots
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.H5("Feature Distribution Explorer", className="gradient-text mb-3"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select Column to Plot:", className="text-muted small mb-1"),
                            dcc.Dropdown(
                                id='explorer-col-select',
                                options=[{'label': c, 'value': c} for c in all_cols],
                                value=all_cols[0] if all_cols else None,
                                className="form-control-custom"
                            )
                        ], md=6),
                        dbc.Col([
                            html.Label("Plot Type:", className="text-muted small mb-1"),
                            dcc.Dropdown(
                                id='explorer-plot-type',
                                options=[
                                    {'label': 'Histogram / Count Plot', 'value': 'hist'},
                                    {'label': 'Box Plot', 'value': 'box'},
                                    {'label': 'Violin Plot', 'value': 'violin'}
                                ],
                                value='hist',
                                className="form-control-custom"
                            )
                        ], md=6),
                    ], className="mb-4"),
                    dcc.Graph(id='explorer-dist-graph')
                ], className="glass-card")
            ], width=12)
        ])
    ])

@callback(
    Output('explorer-dist-graph', 'figure'),
    Input('explorer-col-select', 'value'),
    Input('explorer-plot-type', 'value')
)
def update_dist_plot(selected_col, plot_type):
    if not selected_col:
        return go.Figure()
        
    cache_path = os.path.join(CACHE_DIR, "raw_data.csv")
    if not os.path.exists(cache_path):
        return go.Figure()
        
    df = pd.read_csv(cache_path)
    
    is_numeric = pd.api.types.is_numeric_dtype(df[selected_col])
    
    if plot_type == 'hist':
        if is_numeric:
            fig = px.histogram(df, x=selected_col, color_discrete_sequence=['#6366f1'], marginal="box")
        else:
            fig = px.histogram(df, x=selected_col, color_discrete_sequence=['#0ea5e9'])
    elif plot_type == 'box':
        if is_numeric:
            fig = px.box(df, y=selected_col, color_discrete_sequence=['#a855f7'])
        else:
            fig = px.box(df, x=selected_col, color_discrete_sequence=['#a855f7'])
    elif plot_type == 'violin':
        if is_numeric:
            fig = px.violin(df, y=selected_col, box=True, points="all", color_discrete_sequence=['#f43f5e'])
        else:
            fig = px.violin(df, x=selected_col, color_discrete_sequence=['#f43f5e'])
            
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title=selected_col),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Count' if plot_type == 'hist' and not is_numeric else selected_col),
        margin=dict(l=40, r=40, t=20, b=40)
    )
    return fig
