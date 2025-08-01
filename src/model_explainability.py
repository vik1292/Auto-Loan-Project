import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import logging
from model_training import AutoLoanRiskModel

class ModelExplainer:
    def __init__(self, model_path=None):
        self.model_data = None
        self.explainer = None
        self.shap_values = None
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load the trained model and create SHAP explainer"""
        try:
            self.model_data = joblib.load(model_path)
            logging.info(f"Model loaded: {self.model_data['model_name']}")
            
            # We'll create the explainer later when we have background data
            logging.info("Model loaded successfully, explainer will be created when needed")
            
        except Exception as e:
            logging.error(f"Error loading model: {e}")
            raise
    
    def _create_explainer(self, background_data):
        """Create SHAP explainer with background data"""
        if self.explainer is not None:
            return  # Already created
            
        model = self.model_data['model']
        
        if self.model_data['model_name'] == 'random_forest':
            self.explainer = shap.TreeExplainer(model)
        elif self.model_data['model_name'] == 'xgboost':
            self.explainer = shap.TreeExplainer(model)
        else:
            # For logistic regression and other models, use model.predict_proba
            background_sample = shap.sample(background_data, min(100, len(background_data)))
            self.explainer = shap.Explainer(model.predict_proba, background_sample)
            
        logging.info("SHAP explainer created successfully")
    
    def _get_background_data(self):
        """Get background data for SHAP explainer"""
        # You would typically use training data here
        # For now, we'll create some dummy data
        return np.random.random((100, len(self.model_data['feature_names'])))
    
    def explain_predictions(self, X_sample, save_plots=True):
        """Generate SHAP explanations for a sample of predictions"""
        if self.model_data is None:
            raise ValueError("Model not loaded. Load a model first.")
        
        # Create explainer if not already created
        self._create_explainer(X_sample)
        
        # Calculate SHAP values
        shap_values_result = self.explainer(X_sample)
        
        # Extract SHAP values (for binary classification, we want positive class)
        if hasattr(shap_values_result, 'values'):
            if len(shap_values_result.values.shape) == 3:  # Binary classification
                self.shap_values = shap_values_result.values[:, :, 1]  # positive class
            else:
                self.shap_values = shap_values_result.values
        else:
            self.shap_values = shap_values_result
        
        if save_plots:
            self._create_explanation_plots(X_sample)
        
        return self.shap_values
    
    def _create_explanation_plots(self, X_sample):
        """Create various SHAP explanation plots"""
        try:
            # Summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(self.shap_values, X_sample, 
                            feature_names=self.model_data['feature_names'],
                            show=False)
            plt.tight_layout()
            plt.savefig('../output/shap_summary_plot.png', dpi=300, bbox_inches='tight')
            plt.close()
            logging.info("SHAP summary plot saved")
            
            # Feature importance plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(self.shap_values, X_sample,
                            feature_names=self.model_data['feature_names'],
                            plot_type="bar", show=False)
            plt.tight_layout()
            plt.savefig('../output/shap_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            logging.info("SHAP feature importance plot saved")
            
            # Waterfall plot for first prediction
            if len(X_sample) > 0:
                plt.figure(figsize=(10, 8))
                shap.waterfall_plot(
                    shap.Explanation(values=self.shap_values[0],
                                   base_values=self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0,
                                   data=X_sample.iloc[0],
                                   feature_names=self.model_data['feature_names']),
                    show=False
                )
                plt.tight_layout()
                plt.savefig('../output/shap_waterfall_example.png', dpi=300, bbox_inches='tight')
                plt.close()
                logging.info("SHAP waterfall plot saved")
                
        except Exception as e:
            logging.warning(f"Error creating SHAP plots: {e}")
    
    def explain_individual_prediction(self, customer_data, customer_id=None, background_data=None):
        """Provide detailed explanation for a single customer's risk assessment"""
        if self.model_data is None:
            raise ValueError("Model not loaded. Load a model first.")
        
        # Create explainer if not already created
        if background_data is not None:
            self._create_explainer(background_data)
        elif self.explainer is None:
            # Use customer data as background (not ideal but works for demo)
            self._create_explainer(customer_data)
        
        # Get prediction
        model = self.model_data['model']
        risk_prob = model.predict_proba(customer_data)[0][1]
        risk_category = 'High Risk' if risk_prob > 0.7 else ('Medium Risk' if risk_prob > 0.4 else 'Low Risk')
        
        # Get SHAP values
        shap_values_result = self.explainer(customer_data)
        
        # Extract SHAP values for individual prediction
        if hasattr(shap_values_result, 'values'):
            if len(shap_values_result.values.shape) == 3:  # Binary classification
                shap_values = shap_values_result.values[0, :, 1]  # positive class, first sample
            else:
                shap_values = shap_values_result.values[0]
        else:
            if isinstance(shap_values_result, list):
                shap_values = shap_values_result[0]
            else:
                shap_values = shap_values_result
        
        # Create explanation DataFrame
        explanation_df = pd.DataFrame({
            'Feature': self.model_data['feature_names'],
            'Value': customer_data.iloc[0].values,
            'SHAP_Impact': shap_values,
            'Abs_Impact': np.abs(shap_values)
        }).sort_values('Abs_Impact', ascending=False)
        
        # Determine top risk factors (positive SHAP values)
        risk_factors = explanation_df[explanation_df['SHAP_Impact'] > 0].head(5)
        protective_factors = explanation_df[explanation_df['SHAP_Impact'] < 0].head(5)
        
        explanation = {
            'customer_id': customer_id,
            'risk_probability': risk_prob,
            'risk_category': risk_category,
            'top_risk_factors': risk_factors.to_dict('records'),
            'top_protective_factors': protective_factors.to_dict('records'),
            'full_explanation': explanation_df.to_dict('records')
        }
        
        return explanation
    
    def generate_explanation_report(self, explanations, save_path='../output/customer_explanations.txt'):
        """Generate human-readable explanation report"""
        with open(save_path, 'w') as f:
            f.write("AUTO LOAN DEFAULT RISK - DETAILED EXPLANATIONS\n")
            f.write("=" * 60 + "\n\n")
            
            for explanation in explanations:
                customer_id = explanation.get('customer_id', 'Unknown')
                risk_prob = explanation['risk_probability']
                risk_category = explanation['risk_category']
                
                f.write(f"Customer ID: {customer_id}\n")
                f.write(f"Default Risk Probability: {risk_prob:.2%}\n")
                f.write(f"Risk Category: {risk_category}\n")
                f.write("-" * 40 + "\n")
                
                f.write("TOP RISK FACTORS (increasing default risk):\n")
                for i, factor in enumerate(explanation['top_risk_factors'], 1):
                    feature = factor['Feature']
                    value = factor['Value']
                    impact = factor['SHAP_Impact']
                    f.write(f"{i}. {feature}: {value:.3f} (Impact: +{impact:.3f})\n")
                
                f.write("\nTOP PROTECTIVE FACTORS (decreasing default risk):\n")
                for i, factor in enumerate(explanation['top_protective_factors'], 1):
                    feature = factor['Feature']
                    value = factor['Value']
                    impact = factor['SHAP_Impact']
                    f.write(f"{i}. {feature}: {value:.3f} (Impact: {impact:.3f})\n")
                
                f.write("\n" + "=" * 60 + "\n\n")
        
        logging.info(f"Explanation report saved to {save_path}")

def main():
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    try:
        # Initialize explainer
        explainer = ModelExplainer('../models/best_model.pkl')
        
        # Load some test data for explanation
        from data_preprocessing import DataPreprocessor
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data('../data/auto_loan_data.csv')
        df_clean = preprocessor.clean_data(df)
        df_features = preprocessor.engineer_features(df_clean)
        X, y = preprocessor.prepare_features(df_features)
        
        # Get a sample for explanation
        sample_size = min(100, len(X))
        X_sample = X.sample(n=sample_size, random_state=42)
        
        # Generate SHAP explanations
        explainer.explain_predictions(X_sample)
        
        # Generate individual explanations for first 5 customers
        explanations = []
        for i in range(5):
            customer_data = X_sample.iloc[i:i+1]
            customer_id = df_features.iloc[X_sample.index[i]]['customer_id']
            explanation = explainer.explain_individual_prediction(customer_data, customer_id, X_sample)
            explanations.append(explanation)
        
        # Generate explanation report
        explainer.generate_explanation_report(explanations)
        
        print("\n=== Model Explainability Summary ===")
        print("SHAP explanations generated successfully!")
        print("Generated files:")
        print("- ../output/shap_summary_plot.png")
        print("- ../output/shap_feature_importance.png")
        print("- ../output/shap_waterfall_example.png")
        print("- ../output/customer_explanations.txt")
        
        # Show sample explanation
        print(f"\nSample Explanation for Customer {explanations[0]['customer_id']}:")
        print(f"Risk Probability: {explanations[0]['risk_probability']:.2%}")
        print(f"Risk Category: {explanations[0]['risk_category']}")
        print("\nTop Risk Factors:")
        for factor in explanations[0]['top_risk_factors'][:3]:
            print(f"- {factor['Feature']}: {factor['Value']:.3f} (Impact: +{factor['SHAP_Impact']:.3f})")
        
    except Exception as e:
        logging.error(f"Error in main execution: {e}")
        raise

if __name__ == "__main__":
    main()