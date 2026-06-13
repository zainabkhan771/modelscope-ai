import os
import json
import pandas as pd

REPORTS_DIR = "c:\\MLModel\\reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

def generate_json_report(model_name, problem_type, metrics, feature_importance_df=None):
    report = {
        "model_name": model_name,
        "problem_type": problem_type,
        "metrics": metrics
    }
    
    if feature_importance_df is not None:
        report["feature_importance"] = feature_importance_df.to_dict(orient="records")
        
    report_path = os.path.join(REPORTS_DIR, "model_summary_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)
        
    return report_path, json.dumps(report, indent=4)

def generate_csv_report(feature_importance_df, metrics):
    # Create feature importance CSV
    importance_path = os.path.join(REPORTS_DIR, "feature_importance_rankings.csv")
    feature_importance_df.to_csv(importance_path, index=False)
    
    # Create metrics CSV
    metrics_df = pd.DataFrame([metrics])
    metrics_path = os.path.join(REPORTS_DIR, "model_performance_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    
    return importance_path, metrics_path
