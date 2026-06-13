import os
import io
import json
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import plotly.graph_objects as go
import plotly.express as px
from sklearn.cluster import KMeans

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

def get_shap_explainer(model, X_train, model_name):
    # Downsample background data for speed
    if len(X_train) > 100:
        # Use random sampling for simplicity and reliability
        X_train_summary = shap.sample(X_train, 100, random_state=42)
    else:
        X_train_summary = X_train
        
    try:
        if "Forest" in model_name or "Tree" in model_name:
            explainer = shap.TreeExplainer(model)
        elif "Linear" in model_name or "Logistic" in model_name:
            # LinearExplainer works well with background data
            explainer = shap.LinearExplainer(model, X_train_summary)
        else:
            explainer = shap.Explainer(model, X_train_summary)
    except Exception as e:
        print(f"Fallback to general Explainer due to: {e}")
        explainer = shap.Explainer(model, X_train_summary)
        
    return explainer

def compute_global_shap(model, X_train, X_test, model_name, feature_names):
    explainer = get_shap_explainer(model, X_train, model_name)
    
    # Downsample X_test if too large for quick display
    X_test_sample = X_test
    if len(X_test) > 200:
        X_test_sample = X_test[:200]
        
    # Compute SHAP values
    shap_values_obj = explainer(X_test_sample)
    
    # Handle SHAP output format variations (e.g. multiclass or binary list outputs)
    if isinstance(shap_values_obj.values, list):
        # Multi-class output, take the positive class/first class for simplicity
        shap_vals = shap_values_obj.values[1]
        base_val = shap_values_obj.base_values[1]
    elif len(shap_values_obj.values.shape) == 3:
        # Multiclass classification shape (samples, features, classes)
        # We take class 1 for binary or class 0 if only 1 class. Let's inspect class count
        class_idx = 1 if shap_values_obj.values.shape[2] > 1 else 0
        shap_vals = shap_values_obj.values[:, :, class_idx]
        base_val = shap_values_obj.base_values[:, class_idx] if len(shap_values_obj.base_values.shape) > 1 else shap_values_obj.base_values
    else:
        # Regression or binary classification shape (samples, features)
        shap_vals = shap_values_obj.values
        base_val = shap_values_obj.base_values
        
    # Average absolute SHAP values for importance
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': mean_abs_shap
    }).sort_values('Importance', ascending=False)
    
    # Generate beeswarm matplotlib plot
    plt.figure(figsize=(8, 5))
    # Hack to reset style for shap
    with plt.style.context('dark_background'):
        shap.summary_plot(shap_vals, X_test_sample, feature_names=feature_names, show=False)
        plt.title("SHAP Beeswarm Plot", color='white', fontsize=12)
        plt.tight_layout()
        
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150, facecolor='#0b0f19')
    plt.close()
    beeswarm_base64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode('utf-8')
    
    return importance_df, beeswarm_base64

def plot_shap_bar_chart(importance_df):
    top_10 = importance_df.head(10).sort_values('Importance', ascending=True)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=top_10['Feature'],
        x=top_10['Importance'],
        orientation='h',
        marker=dict(
            color=top_10['Importance'],
            colorscale='Viridis',
            line=dict(color='rgba(0,0,0,0)', width=0)
        )
    ))
    
    fig.update_layout(
        title={
            'text': "Top 10 Features by SHAP Importance (Global)",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        xaxis=dict(title='Mean Absolute SHAP Value', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Feature', gridcolor='rgba(255,255,255,0.05)'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        margin=dict(l=150, r=40, t=60, b=40)
    )
    return fig

def plot_shap_pie_chart(importance_df):
    top_5 = importance_df.head(5).copy()
    others_val = importance_df['Importance'].iloc[5:].sum() if len(importance_df) > 5 else 0
    if others_val > 0:
        top_5 = pd.concat([top_5, pd.DataFrame([{'Feature': 'Others', 'Importance': others_val}])])
        
    fig = px.pie(
        top_5,
        values='Importance',
        names='Feature',
        hole=0.4,
        color_discrete_sequence=px.colors.sequential.Plotly3
    )
    fig.update_layout(
        title={
            'text': "Relative Feature SHAP Contribution (Top 5 & Others)",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def explain_local_shap(model, X_train, X_test, model_name, feature_names, instance_idx, orig_row_dict=None):
    explainer = get_shap_explainer(model, X_train, model_name)
    
    # Compute SHAP for a single instance
    instance = X_test[instance_idx:instance_idx+1]
    
    # Ensure correct format for shap explanation object
    shap_values_obj = explainer(instance)
    
    # Handle shapes
    if isinstance(shap_values_obj.values, list):
        # Multiclass output, list format
        # We take positive class or index 1
        shap_vals = shap_values_obj.values[1][0]
        base_val = shap_values_obj.base_values[1]
    elif len(shap_values_obj.values.shape) == 3:
        # Multiclass shape (samples, features, classes)
        class_idx = 1 if shap_values_obj.values.shape[2] > 1 else 0
        shap_vals = shap_values_obj.values[0, :, class_idx]
        base_val = shap_values_obj.base_values[0, class_idx] if len(shap_values_obj.base_values.shape) > 1 else shap_values_obj.base_values[0]
    else:
        # Regression or binary classification (samples, features)
        shap_vals = shap_values_obj.values[0]
        base_val = shap_values_obj.base_values[0] if isinstance(shap_values_obj.base_values, np.ndarray) else shap_values_obj.base_values
        
    # Generate local explanation text
    explanations = []
    # Combine feature names, values, and shap values
    for i, name in enumerate(feature_names):
        val = instance[0][i]
        shap_v = shap_vals[i]
        explanations.append({
            'Feature': name,
            'Value': float(val),
            'SHAP': float(shap_v),
            'Abs_SHAP': float(abs(shap_v))
        })
        
    exp_df = pd.DataFrame(explanations).sort_values('Abs_SHAP', ascending=False)
    
    # Create plain English sentences
    text_insights = []
    for _, row in exp_df.head(5).iterrows():
        direction = "positively" if row['SHAP'] > 0 else "negatively"
        impact = "strong" if row['Abs_SHAP'] > 0.1 else "moderate"
        
        # If we have original values (non-scaled), use them in the sentence
        val_str = f"{row['Value']:.2f}"
        if orig_row_dict and row['Feature'] in orig_row_dict:
            orig_val = orig_row_dict[row['Feature']]
            if isinstance(orig_val, (int, float)):
                val_str = f"{orig_val:.2f}"
            else:
                val_str = str(orig_val)
                
        text_insights.append(
            f"**{row['Feature']}** (value: {val_str}) {direction} contributed to the prediction with a {impact} impact (SHAP value: {row['SHAP']+.0001:.4f})."
        )
        
    # Waterfall plot
    plt.figure(figsize=(8, 5))
    with plt.style.context('dark_background'):
        # Construct a single Explanation object
        exp_obj = shap.Explanation(
            values=shap_vals,
            base_values=base_val,
            data=instance[0],
            feature_names=feature_names
        )
        shap.plots.waterfall(exp_obj, show=False, max_display=10)
        plt.title("Local Prediction SHAP Waterfall Explanation", color='white', fontsize=12)
        plt.tight_layout()
        
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150, facecolor='#0b0f19')
    plt.close()
    waterfall_base64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode('utf-8')
    
    # Force plot HTML generator
    try:
        # shap.force_plot returns a HTML visualizer
        force_plot_obj = shap.force_plot(base_val, shap_vals, instance[0], feature_names=feature_names, matplotlib=False)
        temp_html_path = os.path.join(CACHE_DIR, "force_plot.html")
        shap.save_html(temp_html_path, force_plot_obj)
        with open(temp_html_path, 'r', encoding='utf-8') as f:
            force_html = f.read()
    except Exception as e:
        print(f"Force plot failed: {e}")
        force_html = f"<div style='color:#94a3b8; font-family:sans-serif; padding:10px;'>Force plot is only supported for certain standard configurations. Error: {str(e)}</div>"
        
    return exp_df, text_insights, waterfall_base64, force_html
