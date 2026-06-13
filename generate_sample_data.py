import os
import pandas as pd
import numpy as np

WORKSPACE_DIR = "c:\\MLModel"
os.makedirs(WORKSPACE_DIR, exist_ok=True)

def generate_classification_data(n_samples=1000, random_state=42):
    np.random.seed(random_state)
    
    # Generate features
    age = np.random.randint(18, 70, size=n_samples)
    income = np.random.normal(55000, 20000, size=n_samples).clip(min=12000)
    debt_ratio = np.random.beta(2, 5, size=n_samples) # right-skewed
    credit_score = np.random.randint(300, 850, size=n_samples)
    
    employment_status = np.random.choice(
        ['Employed', 'Self-Employed', 'Unemployed'], 
        size=n_samples, 
        p=[0.75, 0.15, 0.10]
    )
    
    prior_defaults = np.random.choice(
        ['Yes', 'No'],
        size=n_samples,
        p=[0.12, 0.88]
    )
    
    # Sigmoid function for probability
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
        
    # Non-linear probability score
    # Normalize features to reasonable scales inside math logic
    norm_credit = (credit_score - 550) / 100 # centering at 550
    norm_income = (income - 50000) / 25000
    norm_debt = (debt_ratio - 0.3) / 0.15
    norm_age = (age - 35) / 15
    
    score = (
        norm_credit * 2.0 + 
        norm_income * 1.5 - 
        norm_debt * 1.2 + 
        (employment_status == 'Employed') * 1.0 - 
        (prior_defaults == 'Yes') * 2.5 +
        np.random.normal(0, 0.5, size=n_samples) # noise
    )
    
    prob = sigmoid(score)
    approved = np.where(prob >= 0.5, 'Approved', 'Rejected')
    
    df = pd.DataFrame({
        'Age': age,
        'Income': income.round(2),
        'Debt_Ratio': debt_ratio.round(4),
        'Credit_Score': credit_score,
        'Employment_Status': employment_status,
        'Prior_Defaults': prior_defaults,
        'Approved': approved
    })
    
    csv_path = os.path.join(WORKSPACE_DIR, "classification_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Generated classification dataset with {n_samples} rows: {csv_path}")

def generate_regression_data(n_samples=1000, random_state=42):
    np.random.seed(random_state)
    
    # Generate features
    med_income = np.random.normal(5.5, 2.0, size=n_samples).clip(min=1.5) # tens of thousands
    house_age = np.random.randint(1, 52, size=n_samples)
    ave_rooms = np.random.normal(5.5, 1.2, size=n_samples).clip(min=2.0)
    population = np.random.randint(200, 5000, size=n_samples)
    
    location_type = np.random.choice(
        ['Urban', 'Suburban', 'Rural'], 
        size=n_samples, 
        p=[0.4, 0.45, 0.15]
    )
    
    # Target: house price (in thousands of dollars)
    noise = np.random.normal(0, 25, size=n_samples)
    
    price = (
        med_income * 45.0 - 
        house_age * 0.8 + 
        ave_rooms * 12.0 - 
        (location_type == 'Rural') * 35.0 + 
        (location_type == 'Urban') * 20.0 +
        150.0 + # intercept
        noise
    ).round(2)
    
    # Clip negative values
    price = np.clip(price, a_min=30, a_max=None)
    
    df = pd.DataFrame({
        'Med_Income_10k': med_income.round(3),
        'House_Age': house_age,
        'Ave_Rooms': ave_rooms.round(3),
        'Population': population,
        'Location_Type': location_type,
        'House_Price_1k': price
    })
    
    csv_path = os.path.join(WORKSPACE_DIR, "regression_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Generated regression dataset with {n_samples} rows: {csv_path}")

if __name__ == "__main__":
    generate_classification_data()
    generate_regression_data()
