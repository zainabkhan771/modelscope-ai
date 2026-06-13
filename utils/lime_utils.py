import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from lime.lime_tabular import LimeTabularExplainer

def get_lime_explainer(X_train, feature_names, problem_type, classes=None):
    mode = 'classification' if problem_type == 'classification' else 'regression'
    
    # We pass the training data as a numpy array, LIME treats it as pure numerical features (already preprocessed)
    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=classes,
        mode=mode,
        verbose=False,
        random_state=42
    )
    return explainer

def explain_local_lime(model, X_train, X_test, feature_names, problem_type, instance_idx, classes=None, orig_row_dict=None):
    explainer = get_lime_explainer(X_train, feature_names, problem_type, classes)
    
    instance = X_test[instance_idx]
    
    # Select prediction function
    if problem_type == 'classification':
        predict_fn = model.predict_proba
    else:
        predict_fn = model.predict
        
    # Explain the instance
    exp = explainer.explain_instance(
        data_row=instance,
        predict_fn=predict_fn,
        num_features=10
    )
    
    # Get LIME weights
    # LIME returns list of tuples: (feature_index, weight)
    weights_list = exp.as_list()
    
    # weights_list contains items like: ('Age > 0.5', 0.12) or ('Income <= -0.1', -0.05)
    # We want to match feature index or parse features
    # Let's extract LIME weights as structured data
    contributions = []
    for feature_condition, weight in weights_list:
        # Try to find which feature this condition belongs to
        matching_feature = "Unknown"
        for name in feature_names:
            if name in feature_condition:
                matching_feature = name
                break
                
        contributions.append({
            'FeatureCondition': feature_condition,
            'Feature': matching_feature,
            'Weight': float(weight),
            'Impact': 'Positive' if weight > 0 else 'Negative'
        })
        
    df_lime = pd.DataFrame(contributions)
    
    # Build a Plotly bar chart
    fig = go.Figure()
    
    if not df_lime.empty:
        # Sort values for plotting (descending weight)
        df_lime_plot = df_lime.iloc[::-1]  # invert order to show largest at top
        
        colors = ['#22c55e' if w > 0 else '#ef4444' for w in df_lime_plot['Weight']]
        
        fig.add_trace(go.Bar(
            y=df_lime_plot['FeatureCondition'],
            x=df_lime_plot['Weight'],
            orientation='h',
            marker=dict(color=colors, line=dict(color='rgba(0,0,0,0)', width=0))
        ))
        
    fig.update_layout(
        title={
            'text': "LIME Feature Contributions (Local explanation)",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        xaxis=dict(title='Weight (Effect on Prediction)', gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(title='Feature Condition', gridcolor='rgba(255,255,255,0.05)'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        margin=dict(l=220, r=40, t=60, b=40)
    )
    
    # Generate a human-readable text explanation
    # Identify key positive and negative drivers
    positive_drivers = df_lime[df_lime['Weight'] > 0].head(2)
    negative_drivers = df_lime[df_lime['Weight'] < 0].head(2)
    
    explanation_sentences = []
    
    if problem_type == 'classification':
        pred_val = model.predict(instance.reshape(1, -1))[0]
        pred_class_name = classes[int(pred_val)] if classes else f"Class {pred_val}"
        
        main_sentence = f"The model predicts **{pred_class_name}** for this record."
        explanation_sentences.append(main_sentence)
        
        if not positive_drivers.empty:
            pos_features = ", ".join([f"**{row['Feature']}**" for _, row in positive_drivers.iterrows()])
            explanation_sentences.append(f"The primary positive drivers supporting this prediction are: {pos_features}.")
        if not negative_drivers.empty:
            neg_features = ", ".join([f"**{row['Feature']}**" for _, row in negative_drivers.iterrows()])
            explanation_sentences.append(f"Counteracting factors that pull the model away are: {neg_features}.")
    else:
        pred_val = model.predict(instance.reshape(1, -1))[0]
        explanation_sentences.append(f"The model predicts a value of **{pred_val:.4f}**.")
        
        if not positive_drivers.empty:
            pos_features = ", ".join([f"**{row['Feature']}**" for _, row in positive_drivers.iterrows()])
            explanation_sentences.append(f"Features driving the prediction upward are: {pos_features}.")
        if not negative_drivers.empty:
            neg_features = ", ".join([f"**{row['Feature']}**" for _, row in negative_drivers.iterrows()])
            explanation_sentences.append(f"Features pulling the prediction downward are: {neg_features}.")
            
    summary_text = " ".join(explanation_sentences)
    
    return df_lime, fig, summary_text
