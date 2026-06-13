import os
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import joblib

MODELS_DIR = "c:\\MLModel\\models"
os.makedirs(MODELS_DIR, exist_ok=True)

def get_available_models(problem_type):
    if problem_type == 'classification':
        return {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
            'Random Forest Classifier': RandomForestClassifier(n_estimators=100, random_state=42)
        }
    elif problem_type == 'regression':
        return {
            'Linear Regression': LinearRegression(),
            'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42)
        }
    return {}

def train_and_save_model(model_name, problem_type, X_train, y_train, hyperparameters=None):
    models = get_available_models(problem_type)
    if model_name not in models:
        raise ValueError(f"Model {model_name} is not available for problem type {problem_type}")
        
    model = models[model_name]
    
    # Apply optional custom hyperparameters
    if hyperparameters:
        model.set_params(**hyperparameters)
        
    # Fit the model
    model.fit(X_train, y_train)
    
    # Save the model
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    joblib.dump(model, model_path)
    
    # Save metadata about the selected model name
    with open(os.path.join(MODELS_DIR, "model_info.txt"), "w") as f:
        f.write(model_name)
        
    return model

def load_trained_model():
    model_path = os.path.join(MODELS_DIR, "model.joblib")
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

def load_trained_model_name():
    info_path = os.path.join(MODELS_DIR, "model_info.txt")
    if not os.path.exists(info_path):
        return "Unknown Model"
    with open(info_path, "r") as f:
        return f.read().strip()
