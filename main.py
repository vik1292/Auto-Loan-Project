"""
Auto Loan Default Risk Prediction Model
========================================

This is the main application script that ties together all components of the 
auto loan default risk prediction system.

Components:
1. Data generation and preprocessing
2. Model training and evaluation
3. Model explainability analysis
4. Risk assessment reporting

Usage:
    python main.py [--mode MODE] [--data-file DATA_FILE] [--retrain]

Modes:
    - full: Run complete pipeline (default)
    - train: Only train models
    - predict: Only generate predictions for existing data
    - report: Only generate risk assessment reports
"""

import argparse
import logging
import os
import sys
from datetime import datetime

# Add src directory to path
sys.path.append('./src')

from data_generator import generate_auto_loan_data
from data_preprocessing import DataPreprocessor
from model_training import AutoLoanRiskModel
from model_explainability import ModelExplainer
from risk_assessment_report import RiskAssessmentReport

class AutoLoanRiskApp:
    def __init__(self):
        self.setup_logging()
        self.data_file = './data/auto_loan_data.csv'
        self.model_file = './models/best_model.pkl'
        
    def setup_logging(self):
        """Setup logging configuration"""
        log_dir = './logs'
        os.makedirs(log_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = f'{log_dir}/auto_loan_risk_{timestamp}.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        self.logger = logging.getLogger('AutoLoanRiskApp')
        self.logger.info(f"Application started. Log file: {log_file}")
    
    def generate_data(self, n_samples=10000):
        """Generate synthetic auto loan data"""
        self.logger.info(f"Generating {n_samples} synthetic loan records...")
        
        try:
            df = generate_auto_loan_data(n_samples)
            df.to_csv(self.data_file, index=False)
            
            self.logger.info(f"Data generated successfully: {df.shape[0]} records")
            self.logger.info(f"Default rate: {df['default'].mean():.2%}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error generating data: {e}")
            raise
    
    def train_models(self, retrain=False):
        """Train machine learning models"""
        if os.path.exists(self.model_file) and not retrain:
            self.logger.info("Model already exists. Use --retrain to force retraining.")
            return None, None
        
        self.logger.info("Starting model training pipeline...")
        
        try:
            # Initialize model trainer
            model_trainer = AutoLoanRiskModel()
            
            # Load and prepare data
            X, y, df_features = model_trainer.load_and_prepare_data(self.data_file)
            
            # Split data
            X_train, X_test, y_train, y_test = model_trainer.split_data(X, y)
            
            # Train models
            self.logger.info("Training Logistic Regression...")
            model_trainer.train_logistic_regression(X_train, y_train)
            
            self.logger.info("Training Random Forest...")
            model_trainer.train_random_forest(X_train, y_train)
            
            self.logger.info("Training XGBoost...")
            model_trainer.train_xgboost(X_train, y_train)
            
            # Evaluate models
            results = model_trainer.evaluate_models(X_test, y_test)
            
            # Create visualizations
            model_trainer.plot_roc_curves(results, y_test, './output/roc_curves.png')
            model_trainer.plot_confusion_matrices(results, y_test, './output/confusion_matrices.png')
            feature_importance = model_trainer.plot_feature_importance(save_path='./output/feature_importance.png')
            
            # Save the best model
            model_trainer.save_model('./models/best_model.pkl')
            
            self.logger.info(f"Best model: {model_trainer.model_name}")
            self.logger.info(f"Test AUC Score: {results[model_trainer.model_name]['auc_score']:.4f}")
            
            return model_trainer, results
            
        except Exception as e:
            self.logger.error(f"Error training models: {e}")
            raise
    
    def generate_explanations(self):
        """Generate model explanations using SHAP"""
        self.logger.info("Generating model explanations...")
        
        try:
            # Initialize explainer
            explainer = ModelExplainer(self.model_file)
            
            # Load test data
            preprocessor = DataPreprocessor()
            df = preprocessor.load_data(self.data_file)
            df_clean = preprocessor.clean_data(df)
            df_features = preprocessor.engineer_features(df_clean)
            X, y = preprocessor.prepare_features(df_features)
            
            # Get sample for explanation
            sample_size = min(100, len(X))
            X_sample = X.sample(n=sample_size, random_state=42)
            
            # Generate SHAP explanations
            explainer.explain_predictions(X_sample)
            
            # Generate individual explanations for first 5 customers
            explanations = []
            for i in range(5):
                customer_data = X_sample.iloc[i:i+1]
                customer_id = df_features.iloc[X_sample.index[i]]['customer_id']
                explanation = explainer.explain_individual_prediction(
                    customer_data, customer_id, X_sample
                )
                explanations.append(explanation)
            
            # Generate explanation report
            explainer.generate_explanation_report(explanations)
            
            self.logger.info("Model explanations generated successfully")
            
        except Exception as e:
            self.logger.error(f"Error generating explanations: {e}")
            raise
    
    def generate_risk_reports(self):
        """Generate comprehensive risk assessment reports"""
        self.logger.info("Generating risk assessment reports...")
        
        try:
            # Initialize report generator
            report_generator = RiskAssessmentReport(self.model_file)
            
            # Generate batch report
            results_df = report_generator.generate_batch_report(self.data_file)
            
            # Generate dashboard data
            report_generator.generate_risk_dashboard_data(results_df, './output/')
            
            # Log summary
            risk_summary = results_df['risk_category'].value_counts()
            total_customers = len(results_df)
            
            self.logger.info(f"Risk assessment completed for {total_customers:,} customers")
            self.logger.info(f"High Risk: {risk_summary.get('High Risk', 0)} ({risk_summary.get('High Risk', 0)/total_customers*100:.1f}%)")
            self.logger.info(f"Medium Risk: {risk_summary.get('Medium Risk', 0)} ({risk_summary.get('Medium Risk', 0)/total_customers*100:.1f}%)")
            self.logger.info(f"Low Risk: {risk_summary.get('Low Risk', 0)} ({risk_summary.get('Low Risk', 0)/total_customers*100:.1f}%)")
            
            return results_df
            
        except Exception as e:
            self.logger.error(f"Error generating risk reports: {e}")
            raise
    
    def run_full_pipeline(self, retrain=False, n_samples=10000):
        """Run the complete pipeline"""
        self.logger.info("="*60)
        self.logger.info("STARTING AUTO LOAN RISK PREDICTION PIPELINE")
        self.logger.info("="*60)
        
        try:
            # Step 1: Generate data if it doesn't exist
            if not os.path.exists(self.data_file):
                self.generate_data(n_samples)
            else:
                self.logger.info("Data file already exists. Skipping data generation.")
            
            # Step 2: Train models
            train_result = self.train_models(retrain)
            if train_result[0] is not None:
                model_trainer, results = train_result
            else:
                model_trainer, results = None, None
            
            # Step 3: Generate explanations
            self.generate_explanations()
            
            # Step 4: Generate risk reports
            results_df = self.generate_risk_reports()
            
            self.logger.info("="*60)
            self.logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info("="*60)
            
            return results_df
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise
    
    def predict_single_customer(self, customer_data):
        """Predict risk for a single customer"""
        try:
            report_generator = RiskAssessmentReport(self.model_file)
            risk_prob, risk_category = report_generator.assess_customer_risk(customer_data)
            
            return {
                'risk_probability': risk_prob[0],
                'risk_category': risk_category[0]
            }
            
        except Exception as e:
            self.logger.error(f"Error predicting customer risk: {e}")
            raise

def main():
    parser = argparse.ArgumentParser(description='Auto Loan Default Risk Prediction System')
    parser.add_argument('--mode', choices=['full', 'train', 'predict', 'report'], 
                       default='full', help='Mode to run the application')
    parser.add_argument('--data-file', help='Path to data file (optional)')
    parser.add_argument('--retrain', action='store_true', 
                       help='Force model retraining even if model exists')
    parser.add_argument('--samples', type=int, default=10000,
                       help='Number of samples to generate (default: 10000)')
    
    args = parser.parse_args()
    
    # Initialize application
    app = AutoLoanRiskApp()
    
    if args.data_file:
        app.data_file = args.data_file
    
    try:
        if args.mode == 'full':
            results_df = app.run_full_pipeline(args.retrain, args.samples)
            
            print("\n" + "="*60)
            print("AUTO LOAN RISK PREDICTION SYSTEM")
            print("="*60)
            print("\nExecution completed successfully!")
            print(f"Total customers processed: {len(results_df):,}")
            
            risk_summary = results_df['risk_category'].value_counts()
            print(f"\nRisk Distribution:")
            print(f"- High Risk (>=70%): {risk_summary.get('High Risk', 0):,}")
            print(f"- Medium Risk (40-69%): {risk_summary.get('Medium Risk', 0):,}")
            print(f"- Low Risk (<40%): {risk_summary.get('Low Risk', 0):,}")
            
            print(f"\nGenerated Files in './output/':")
            print("- customer_risk_assessments.csv")
            print("- risk_assessment_summary.txt")
            print("- high_risk_customers_detailed.txt")
            print("- Model evaluation plots (ROC curves, confusion matrices)")
            print("- SHAP explanation plots")
            
        elif args.mode == 'train':
            app.train_models(args.retrain)
            print("Model training completed successfully!")
            
        elif args.mode == 'predict':
            results_df = app.generate_risk_reports()
            print(f"Risk predictions generated for {len(results_df):,} customers!")
            
        elif args.mode == 'report':
            app.generate_explanations()
            results_df = app.generate_risk_reports()
            print("Risk assessment reports generated successfully!")
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()