import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_auto_loan_data(n_samples=10000):
    """Generate synthetic auto loan dataset"""
    np.random.seed(42)
    random.seed(42)
    
    data = {}
    
    # Customer demographics
    data['customer_id'] = [f'CUST_{i:06d}' for i in range(1, n_samples + 1)]
    data['age'] = np.random.normal(40, 12, n_samples).astype(int)
    data['age'] = np.clip(data['age'], 18, 80)
    
    # Income (annual)
    data['annual_income'] = np.random.lognormal(10.5, 0.6, n_samples)
    data['annual_income'] = np.round(data['annual_income'], 2)
    
    # Employment
    employment_types = ['Full-time', 'Part-time', 'Self-employed', 'Unemployed']
    employment_weights = [0.7, 0.15, 0.12, 0.03]
    data['employment_type'] = np.random.choice(employment_types, n_samples, p=employment_weights)
    
    # Employment length (years)
    data['employment_length'] = np.random.exponential(3, n_samples)
    data['employment_length'] = np.round(data['employment_length'], 1)
    data['employment_length'] = np.clip(data['employment_length'], 0, 40)
    
    # Credit score
    data['credit_score'] = np.random.normal(700, 80, n_samples).astype(int)
    data['credit_score'] = np.clip(data['credit_score'], 300, 850)
    
    # Loan details
    data['loan_amount'] = np.random.uniform(5000, 80000, n_samples)
    data['loan_amount'] = np.round(data['loan_amount'], 2)
    
    data['loan_term_months'] = np.random.choice([36, 48, 60, 72, 84], n_samples, 
                                               p=[0.15, 0.25, 0.35, 0.20, 0.05])
    
    # Vehicle details
    vehicle_age_probs = [0.2, 0.18, 0.15, 0.12, 0.1, 0.08, 0.06, 0.04, 0.03, 0.02, 0.01, 0.005, 0.003, 0.002, 0.001]
    vehicle_age_probs = np.array(vehicle_age_probs) / np.sum(vehicle_age_probs)  # normalize
    data['vehicle_age'] = np.random.choice(range(0, 15), n_samples, p=vehicle_age_probs)
    
    data['vehicle_value'] = data['loan_amount'] * np.random.uniform(0.8, 1.5, n_samples)
    data['vehicle_value'] = np.round(data['vehicle_value'], 2)
    
    # Down payment
    data['down_payment'] = data['vehicle_value'] * np.random.uniform(0, 0.3, n_samples)
    data['down_payment'] = np.round(data['down_payment'], 2)
    
    # Previous credit history
    data['previous_loans'] = np.random.poisson(2, n_samples)
    data['previous_defaults'] = np.random.binomial(data['previous_loans'], 0.1, n_samples)
    
    # Monthly payment
    interest_rates = np.random.uniform(0.03, 0.15, n_samples)  # 3% to 15%
    monthly_rate = interest_rates / 12
    data['monthly_payment'] = (data['loan_amount'] * monthly_rate * 
                              (1 + monthly_rate) ** data['loan_term_months']) / \
                              ((1 + monthly_rate) ** data['loan_term_months'] - 1)
    data['monthly_payment'] = np.round(data['monthly_payment'], 2)
    
    # Debt-to-income ratio
    data['monthly_income'] = data['annual_income'] / 12
    data['existing_debt'] = data['monthly_income'] * np.random.uniform(0, 0.4, n_samples)
    data['debt_to_income'] = (data['existing_debt'] + data['monthly_payment']) / data['monthly_income']
    
    # Payment history (number of late payments in last 12 months)
    data['late_payments_12m'] = np.random.poisson(0.5, n_samples)
    
    # State (simplified to a few states)
    states = ['CA', 'TX', 'FL', 'NY', 'PA', 'IL', 'OH', 'GA', 'NC', 'MI']
    data['state'] = np.random.choice(states, n_samples)
    
    # Create default probability based on features
    default_prob = (
        -0.3 +  # base probability
        -0.002 * (data['credit_score'] - 600) +  # credit score effect
        0.5 * (data['debt_to_income'] > 0.4) +  # high DTI
        0.3 * (data['previous_defaults'] > 0) +  # previous defaults
        0.2 * (data['employment_type'] == 'Unemployed') +  # unemployment
        0.1 * (data['employment_type'] == 'Part-time') +  # part-time
        0.05 * data['late_payments_12m'] +  # late payments
        -0.1 * (data['down_payment'] / data['vehicle_value']) +  # down payment ratio
        0.01 * data['vehicle_age']  # vehicle age
    )
    
    # Convert to probability using sigmoid
    default_prob = 1 / (1 + np.exp(-default_prob))
    
    # Generate actual defaults
    data['default'] = np.random.binomial(1, default_prob, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Clean up some unrealistic combinations
    df.loc[df['employment_type'] == 'Unemployed', 'annual_income'] *= 0.3
    df.loc[df['employment_type'] == 'Part-time', 'annual_income'] *= 0.6
    
    return df

if __name__ == "__main__":
    # Generate the dataset
    df = generate_auto_loan_data(10000)
    
    # Save to CSV
    df.to_csv('../data/auto_loan_data.csv', index=False)
    print(f"Generated dataset with {len(df)} samples")
    print(f"Default rate: {df['default'].mean():.2%}")
    print("\nDataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())