import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

CACHE_DIR = "c:\\MLModel\\.cache"
MODELS_DIR = "c:\\MLModel\\models"

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

class PreprocessingPipeline:
    def __init__(self, target_column, problem_type, test_size=0.2, random_state=42):
        self.target_column = target_column
        self.problem_type = problem_type
        self.test_size = test_size
        self.random_state = random_state
        self.preprocessor = None
        self.label_encoder = None
        self.feature_names_in = []
        self.feature_names_out = []
        self.categorical_cols = []
        self.numeric_cols = []

    def fit_transform(self, df):
        # Separate X and y
        y = df[self.target_column]
        X = df.drop(columns=[self.target_column])
        
        self.feature_names_in = list(X.columns)
        
        # Identify column types
        self.categorical_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        self.numeric_cols = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
        
        # Define transformers
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine transformers
        transformers = []
        if self.numeric_cols:
            transformers.append(('num', numeric_transformer, self.numeric_cols))
        if self.categorical_cols:
            transformers.append(('cat', categorical_transformer, self.categorical_cols))
            
        self.preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
        
        # Fit transform features
        X_processed = self.preprocessor.fit_transform(X)
        
        # Get output feature names
        self.feature_names_out = []
        if self.numeric_cols:
            self.feature_names_out.extend(self.numeric_cols)
        if self.categorical_cols:
            cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
            cat_features = cat_encoder.get_feature_names_out(self.categorical_cols).tolist()
            self.feature_names_out.extend(cat_features)
            
        # Target Encoding
        if self.problem_type == 'classification':
            if not pd.api.types.is_numeric_dtype(y):
                self.label_encoder = LabelEncoder()
                y_processed = self.label_encoder.fit_transform(y)
            else:
                y_processed = y.to_numpy()
        else:
            y_processed = y.to_numpy()
            
        # Ensure standard numpy arrays to prevent PyArrow indexing issues
        X_processed = np.asarray(X_processed)
        y_processed = np.asarray(y_processed)
            
        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y_processed, test_size=self.test_size, random_state=self.random_state
        )
        
        # Save preprocessed parts for training/evaluation
        train_df = pd.DataFrame(X_train, columns=self.feature_names_out)
        train_df['__target__'] = y_train
        train_df.to_csv(os.path.join(CACHE_DIR, "preprocessed_train.csv"), index=False)
        
        test_df = pd.DataFrame(X_test, columns=self.feature_names_out)
        test_df['__target__'] = y_test
        test_df.to_csv(os.path.join(CACHE_DIR, "preprocessed_test.csv"), index=False)
        
        # Save indices or original parts for LIME and What-If
        X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        X_train_orig.to_csv(os.path.join(CACHE_DIR, "orig_train_x.csv"), index=False)
        X_test_orig.to_csv(os.path.join(CACHE_DIR, "orig_test_x.csv"), index=False)
        pd.Series(y_train_orig).to_csv(os.path.join(CACHE_DIR, "orig_train_y.csv"), index=False)
        pd.Series(y_test_orig).to_csv(os.path.join(CACHE_DIR, "orig_test_y.csv"), index=False)
        
        # Save preprocessor state
        self.save()
        
        # Save metadata
        metadata = {
            "target_column": self.target_column,
            "problem_type": self.problem_type,
            "test_size": self.test_size,
            "random_state": self.random_state,
            "feature_names_in": self.feature_names_in,
            "feature_names_out": self.feature_names_out,
            "categorical_cols": self.categorical_cols,
            "numeric_cols": self.numeric_cols,
            "classes": self.label_encoder.classes_.tolist() if self.label_encoder else None
        }
        with open(os.path.join(CACHE_DIR, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=4)
            
        return X_train, X_test, y_train, y_test

    def transform_single(self, row_dict):
        """Preprocesses a single data row (given as a dictionary)."""
        df_row = pd.DataFrame([row_dict])
        # Reorder columns to match fit order
        df_row = df_row[self.feature_names_in]
        # Fill missing values and scale/encode
        processed = self.preprocessor.transform(df_row)
        return processed

    def save(self):
        joblib.dump(self, os.path.join(MODELS_DIR, "preprocessor.joblib"))

    @staticmethod
    def load():
        return joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
