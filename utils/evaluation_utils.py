import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, mean_absolute_error, mean_squared_error, r2_score
)

def evaluate_classification(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    # Check if model has predict_proba
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
        # Handle binary vs multiclass ROC AUC
        if y_prob.shape[1] == 2:
            roc_auc = roc_auc_score(y_test, y_prob[:, 1])
        else:
            roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr')
    else:
        y_prob = None
        roc_auc = np.nan
        
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
        "Recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, average='weighted', zero_division=0),
        "ROC AUC": roc_auc
    }
    
    return metrics, y_pred, y_prob

def evaluate_regression(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R² Score": r2
    }
    
    return metrics, y_pred

def plot_confusion_matrix(y_true, y_pred, classes=None):
    cm = confusion_matrix(y_true, y_pred)
    if classes is None:
        classes = [f"Class {i}" for i in range(len(cm))]
        
    fig = px.imshow(
        cm,
        text_auto=True,
        x=classes,
        y=classes,
        color_continuous_scale='Blues',
        labels=dict(x="Predicted Label", y="True Label", color="Count")
    )
    fig.update_layout(
        title={
            'text': "Confusion Matrix",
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

def plot_roc_curve(y_true, y_prob, classes=None):
    # Only binary support or simple one-vs-rest for class 1
    fig = go.Figure()
    
    if y_prob is not None:
        if len(y_prob.shape) == 2 and y_prob.shape[1] == 2:
            # Binary class
            fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
            auc_score = roc_auc_score(y_true, y_prob[:, 1])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                     name=f'ROC Curve (AUC = {auc_score:.4f})',
                                     line=dict(color='#6366f1', width=3)))
        else:
            # Multiclass: Plot ROC for each class
            for i in range(y_prob.shape[1]):
                y_true_binary = (y_true == i).astype(int)
                fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, i])
                auc_score = roc_auc_score(y_true_binary, y_prob[:, i])
                name = classes[i] if classes and i < len(classes) else f"Class {i}"
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                         name=f'{name} (AUC = {auc_score:.2f})'))
                                         
    # Diagonal baseline
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
                             line=dict(dash='dash', color='#64748b'),
                             name='Random Guess'))
                             
    fig.update_layout(
        title={
            'text': "Receiver Operating Characteristic (ROC) Curve",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        xaxis=dict(title='False Positive Rate', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='True Positive Rate', gridcolor='rgba(255,255,255,0.05)'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(x=0.6, y=0.1)
    )
    return fig

def plot_predicted_vs_actual(y_true, y_pred):
    fig = go.Figure()
    
    # Scatter plot
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred,
        mode='markers',
        marker=dict(color='#0ea5e9', opacity=0.6, size=8, line=dict(color='rgba(0,0,0,0.1)', width=1)),
        name='Predictions'
    ))
    
    # 45-degree identity line
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    fig.add_trace(go.Scatter(
        x=[mn, mx],
        y=[mn, mx],
        mode='lines',
        line=dict(color='#e11d48', dash='dash', width=2),
        name='Perfect Fit'
    ))
    
    fig.update_layout(
        title={
            'text': "Predicted vs. Actual",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        xaxis=dict(title='Actual Values', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Predicted Values', gridcolor='rgba(255,255,255,0.05)'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_residual_plot(y_true, y_pred):
    residuals = y_true - y_pred
    fig = go.Figure()
    
    # Scatter plot
    fig.add_trace(go.Scatter(
        x=y_pred,
        y=residuals,
        mode='markers',
        marker=dict(color='#a855f7', opacity=0.6, size=8),
        name='Residuals'
    ))
    
    # Horizontal line at 0
    fig.add_trace(go.Scatter(
        x=[y_pred.min(), y_pred.max()],
        y=[0, 0],
        mode='lines',
        line=dict(color='#22c55e', width=2),
        name='Zero Residual'
    ))
    
    fig.update_layout(
        title={
            'text': "Residual Plot (Residuals vs. Predicted)",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        xaxis=dict(title='Predicted Values', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Residuals', gridcolor='rgba(255,255,255,0.05)'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig
