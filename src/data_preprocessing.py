import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')
        self.feature_columns = []
        
    def load_data(self, file_path):
        """Load data from CSV file"""
        try:
            df = pd.read_csv(file_path)
            logging.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            raise
    
    def clean_data(self, df):
        """Clean the dataset"""
        df_clean = df.copy()
        
        # Handle missing values
        missing_counts = df_clean.isnull().sum()
        if missing_counts.sum() > 0:
            logging.info(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
        
        # Remove duplicate customer IDs
        duplicates = df_clean['customer_id'].duplicated().sum()
        if duplicates > 0:
            logging.warning(f"Found {duplicates} duplicate customer IDs. Removing duplicates.")
            df_clean = df_clean.drop_duplicates(subset=['customer_id'])
        
        # Data validation and cleaning
        # Remove negative incomes
        negative_income = (df_clean['annual_income'] <= 0).sum()
        if negative_income > 0:
            logging.warning(f"Removing {negative_income} records with negative/zero income")
            df_clean = df_clean[df_clean['annual_income'] > 0]
        
        # Remove unrealistic ages
        unrealistic_age = ((df_clean['age'] < 18) | (df_clean['age'] > 100)).sum()
        if unrealistic_age > 0:
            logging.warning(f"Removing {unrealistic_age} records with unrealistic ages")
            df_clean = df_clean[(df_clean['age'] >= 18) & (df_clean['age'] <= 100)]
        
        # Remove negative loan amounts
        negative_loan = (df_clean['loan_amount'] <= 0).sum()
        if negative_loan > 0:
            logging.warning(f"Removing {negative_loan} records with negative/zero loan amounts")
            df_clean = df_clean[df_clean['loan_amount'] > 0]
        
        # Cap extreme DTI ratios
        extreme_dti = (df_clean['debt_to_income'] > 2).sum()
        if extreme_dti > 0:
            logging.warning(f"Capping {extreme_dti} records with DTI > 200%")
            df_clean['debt_to_income'] = np.clip(df_clean['debt_to_income'], 0, 2)
        
        logging.info(f"Data cleaning completed. Final shape: {df_clean.shape}")
        return df_clean
    
    def engineer_features(self, df):
        """Create additional features"""
        df_features = df.copy()
        
        # Loan-to-value ratio
        df_features['loan_to_value'] = df_features['loan_amount'] / df_features['vehicle_value']
        
        # Down payment ratio
        df_features['down_payment_ratio'] = df_features['down_payment'] / df_features['vehicle_value']
        
        # Payment to income ratio
        df_features['payment_to_income'] = df_features['monthly_payment'] / df_features['monthly_income']
        
        # Age groups
        df_features['age_group'] = pd.cut(df_features['age'], 
                                         bins=[0, 25, 35, 50, 65, 100], 
                                         labels=['18-25', '26-35', '36-50', '51-65', '65+'])
        
        # Income groups
        df_features['income_group'] = pd.cut(df_features['annual_income'], 
                                           bins=[0, 30000, 50000, 75000, 100000, np.inf], 
                                           labels=['Low', 'Lower-Mid', 'Mid', 'Upper-Mid', 'High'])
        
        # Credit score groups
        df_features['credit_score_group'] = pd.cut(df_features['credit_score'], 
                                                  bins=[0, 580, 670, 740, 800, 850], 
                                                  labels=['Poor', 'Fair', 'Good', 'Very Good', 'Excellent'])
        
        # Employment stability (binary)
        df_features['stable_employment'] = (df_features['employment_length'] >= 2).astype(int)
        
        # High risk indicators
        df_features['high_dti'] = (df_features['debt_to_income'] > 0.4).astype(int)
        df_features['recent_late_payments'] = (df_features['late_payments_12m'] > 0).astype(int)
        df_features['previous_default_history'] = (df_features['previous_defaults'] > 0).astype(int)
        
        # Vehicle depreciation factor
        df_features['vehicle_depreciation'] = df_features['vehicle_age'] / 10  # normalized
        
        logging.info(f"Feature engineering completed. New shape: {df_features.shape}")
        return df_features
    
    def prepare_features(self, df, target_column='default'):
        """Prepare features for modeling"""
        df_model = df.copy()
        
        # Separate features and target
        y = df_model[target_column]
        X = df_model.drop([target_column, 'customer_id'], axis=1)
        
        # Handle categorical variables
        categorical_columns = X.select_dtypes(include=['object', 'category']).columns
        numerical_columns = X.select_dtypes(include=[np.number]).columns
        
        # Encode categorical variables
        for col in categorical_columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Store feature columns for later use
        self.feature_columns = X.columns.tolist()
        
        # Handle any remaining missing values
        if X.isnull().sum().sum() > 0:
            X = pd.DataFrame(self.imputer.fit_transform(X), columns=X.columns, index=X.index)
        
        logging.info(f"Features prepared. Shape: {X.shape}")
        logging.info(f"Target distribution:\n{y.value_counts(normalize=True)}")
        
        return X, y
    
    def get_feature_names(self):
        """Get list of feature names"""
        return self.feature_columns

def main():
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load and process data
    df = preprocessor.load_data('../data/auto_loan_data.csv')
    df_clean = preprocessor.clean_data(df)
    df_features = preprocessor.engineer_features(df_clean)
    X, y = preprocessor.prepare_features(df_features)
    
    # Save processed data
    df_features.to_csv('../data/processed_auto_loan_data.csv', index=False)
    
    # Display summary
    print("\n=== Data Processing Summary ===")
    print(f"Original dataset: {df.shape}")
    print(f"After cleaning: {df_clean.shape}")
    print(f"After feature engineering: {df_features.shape}")
    print(f"Final features for modeling: {X.shape}")
    print(f"Target variable distribution:")
    print(y.value_counts(normalize=True))
    
    return df_features, X, y

if __name__ == "__main__":
    df_features, X, y = main()