import os
import pandas as pd
import numpy as np
import json
from utils.preprocessing import PreprocessingPipeline
from utils.models import train_and_save_model, load_trained_model, load_trained_model_name
from utils.evaluation_utils import evaluate_classification
from utils.shap_utils import compute_global_shap, explain_local_shap
from utils.lime_utils import explain_local_lime

def main():
    print("Starting backend verification test...")
    
    # 1. Load Data
    data_path = "c:\\MLModel\\classification_dataset.csv"
    if not os.path.exists(data_path):
        print("FAIL: dataset not found.")
        return
    df = pd.read_csv(data_path)
    print(f"Loaded dataset shape: {df.shape}")
    
    # 2. Preprocessing
    print("Testing Preprocessing...")
    pipeline = PreprocessingPipeline(
        target_column="Approved",
        problem_type="classification",
        test_size=0.2,
        random_state=42
    )
    X_train, X_test, y_train, y_test = pipeline.fit_transform(df)
    print("SUCCESS: Preprocessing pipeline ran and saved cached data.")
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    
    # 3. Model Training
    print("Testing Model Training...")
    model_name = "Random Forest Classifier"
    model = train_and_save_model(
        model_name=model_name,
        problem_type="classification",
        X_train=X_train,
        y_train=y_train
    )
    print("SUCCESS: Model trained and saved.")
    
    # 4. Evaluation
    print("Testing Evaluation...")
    metrics, y_pred, y_prob = evaluate_classification(model, X_test, y_test)
    print(f"SUCCESS: Evaluation metrics computed: {metrics}")
    
    # 5. Global SHAP
    print("Testing Global SHAP...")
    meta_path = "c:\\MLModel\\.cache\\metadata.json"
    with open(meta_path, 'r') as f:
        metadata = json.load(f)
    feature_names = metadata["feature_names_out"]
    
    importance_df, beeswarm_base64 = compute_global_shap(
        model=model,
        X_train=X_train,
        X_test=X_test,
        model_name=model_name,
        feature_names=feature_names
    )
    print("SUCCESS: Global SHAP Beeswarm generated.")
    print(f"Top 3 Features:\n{importance_df.head(3)}")
    
    # 6. Local SHAP
    print("Testing Local SHAP...")
    orig_test_x = pd.read_csv("c:\\MLModel\\.cache\\orig_test_x.csv")
    orig_row_dict = orig_test_x.iloc[0].to_dict()
    
    exp_df, text_insights, waterfall_base64, force_html = explain_local_shap(
        model=model,
        X_train=X_train,
        X_test=X_test,
        model_name=model_name,
        feature_names=feature_names,
        instance_idx=0,
        orig_row_dict=orig_row_dict
    )
    print("SUCCESS: Local SHAP explanations generated.")
    print(f"Local SHAP Insights count: {len(text_insights)}")
    
    # 7. Local LIME
    print("Testing Local LIME...")
    df_lime, fig_lime, summary_text = explain_local_lime(
        model=model,
        X_train=X_train,
        X_test=X_test,
        feature_names=feature_names,
        problem_type="classification",
        instance_idx=0,
        classes=metadata["classes"],
        orig_row_dict=orig_row_dict
    )
    print("SUCCESS: Local LIME explanation generated.")
    print(f"LIME Summary Text: {summary_text}")
    
    print("\n--- ALL BACKEND VERIFICATIONS COMPLETED SUCCESSFULLY! ---")

if __name__ == "__main__":
    main()
