import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime
import os
from model_training import AutoLoanRiskModel
from model_explainability import ModelExplainer

class RiskAssessmentReport:
    def __init__(self, model_path='../models/best_model.pkl'):
        self.model_data = joblib.load(model_path)
        self.model = self.model_data['model']
        self.feature_names = self.model_data['feature_names']
        self.preprocessor = self.model_data['preprocessor']
        self.explainer = ModelExplainer(model_path)
        
    def assess_customer_risk(self, customer_data):
        """Assess risk for a single customer or batch of customers"""
        # Get predictions
        risk_probabilities = self.model.predict_proba(customer_data)[:, 1]
        
        # Categorize risk levels
        risk_categories = []
        for prob in risk_probabilities:
            if prob >= 0.7:
                risk_categories.append('High Risk')
            elif prob >= 0.4:
                risk_categories.append('Medium Risk')
            else:
                risk_categories.append('Low Risk')
        
        return risk_probabilities, risk_categories
    
    def generate_individual_report(self, customer_data, customer_id, background_data):
        """Generate detailed report for individual customer"""
        risk_prob, risk_category = self.assess_customer_risk(customer_data)
        
        # Get SHAP explanation
        explanation = self.explainer.explain_individual_prediction(
            customer_data, customer_id, background_data
        )
        
        return {
            'customer_id': customer_id,
            'risk_probability': risk_prob[0],
            'risk_category': risk_category[0],
            'explanation': explanation
        }
    
    def generate_batch_report(self, data_file_path, output_path='../output/'):
        """Generate comprehensive risk assessment for all customers"""
        logging.info("Starting batch risk assessment...")
        
        # Load and preprocess data
        df = self.preprocessor.load_data(data_file_path)
        df_clean = self.preprocessor.clean_data(df)
        df_features = self.preprocessor.engineer_features(df_clean)
        X, y = self.preprocessor.prepare_features(df_features)
        
        # Get risk assessments
        risk_probabilities, risk_categories = self.assess_customer_risk(X)
        
        # Create results dataframe
        results_df = pd.DataFrame({
            'customer_id': df_features['customer_id'],
            'risk_probability': risk_probabilities,
            'risk_category': risk_categories,
            'age': df_features['age'],
            'annual_income': df_features['annual_income'],
            'credit_score': df_features['credit_score'],
            'loan_amount': df_features['loan_amount'],
            'debt_to_income': df_features['debt_to_income'],
            'employment_type': df_features['employment_type'],
            'loan_term_months': df_features['loan_term_months'],
            'down_payment_ratio': df_features['down_payment_ratio'],
            'late_payments_12m': df_features['late_payments_12m'],
            'previous_defaults': df_features['previous_defaults']
        })
        
        # Sort by risk probability (highest risk first)
        results_df = results_df.sort_values('risk_probability', ascending=False)
        
        # Generate summary statistics
        risk_summary = results_df['risk_category'].value_counts()
        
        # Save detailed results
        results_df.to_csv(f'{output_path}customer_risk_assessments.csv', index=False)
        
        # Generate human-readable summary
        self._generate_summary_report(results_df, risk_summary, output_path)
        
        # Generate high-risk customer report
        self._generate_high_risk_report(results_df, X, output_path)
        
        logging.info(f"Batch assessment completed. Results saved to {output_path}")
        
        return results_df
    
    def _generate_summary_report(self, results_df, risk_summary, output_path):
        """Generate executive summary report"""
        total_customers = len(results_df)
        
        report_content = f"""
AUTO LOAN DEFAULT RISK ASSESSMENT SUMMARY
==========================================
Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Model Used: {self.model_data['model_name'].title()}

EXECUTIVE SUMMARY
-----------------
Total Customers Assessed: {total_customers:,}

Risk Distribution:
- High Risk (>=70%): {risk_summary.get('High Risk', 0):,} customers ({risk_summary.get('High Risk', 0)/total_customers*100:.1f}%)
- Medium Risk (40-69%): {risk_summary.get('Medium Risk', 0):,} customers ({risk_summary.get('Medium Risk', 0)/total_customers*100:.1f}%)
- Low Risk (<40%): {risk_summary.get('Low Risk', 0):,} customers ({risk_summary.get('Low Risk', 0)/total_customers*100:.1f}%)

RISK INSIGHTS
-------------
Average Risk Probability: {results_df['risk_probability'].mean():.1%}
Median Risk Probability: {results_df['risk_probability'].median():.1%}

High Risk Customers (Top 10):
"""
        
        # Add top 10 high-risk customers
        high_risk_customers = results_df.head(10)
        for idx, row in high_risk_customers.iterrows():
            report_content += f"""
{row['customer_id']}: {row['risk_probability']:.1%} risk
  - Age: {row['age']}, Income: ${row['annual_income']:,.0f}
  - Credit Score: {row['credit_score']}, Loan: ${row['loan_amount']:,.0f}
  - DTI: {row['debt_to_income']:.1%}, Late Payments: {row['late_payments_12m']}
"""

        report_content += f"""

RECOMMENDATIONS
---------------
1. IMMEDIATE ATTENTION REQUIRED:
   - {risk_summary.get('High Risk', 0)} customers with >=70% default probability
   - Consider enhanced monitoring, modified terms, or loan denial

2. MONITORING RECOMMENDED:
   - {risk_summary.get('Medium Risk', 0)} customers with 40-69% default probability
   - Implement periodic reviews and early intervention strategies

3. STANDARD PROCESSING:
   - {risk_summary.get('Low Risk', 0)} customers with <40% default probability
   - Process with standard terms and monitoring

KEY RISK FACTORS IDENTIFIED:
- Low credit scores (especially <600)
- High debt-to-income ratios (>40%)
- Recent late payment history
- Low down payment ratios
- Previous default history

NEXT STEPS:
1. Review high-risk customers individually
2. Implement risk-based pricing strategies
3. Enhance monitoring systems for medium-risk customers
4. Consider additional verification for high-risk applications
"""

        # Save summary report
        with open(f'{output_path}risk_assessment_summary.txt', 'w', encoding='utf-8') as f:
            f.write(report_content)
    
    def _generate_high_risk_report(self, results_df, X, output_path):
        """Generate detailed report for high-risk customers"""
        high_risk_customers = results_df[results_df['risk_category'] == 'High Risk']
        
        if len(high_risk_customers) == 0:
            logging.info("No high-risk customers found")
            return
        
        report_content = f"""
HIGH-RISK CUSTOMERS - DETAILED ANALYSIS
======================================
Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total High-Risk Customers: {len(high_risk_customers)}

PRIORITY ACTION REQUIRED
-----------------------
The following customers have been identified as having >=70% probability of default.
Immediate review and decision required for each application.

"""
        
        # Get detailed explanations for high-risk customers (limit to first 20 for performance)
        for idx, (orig_idx, row) in enumerate(high_risk_customers.head(20).iterrows()):
            customer_data = X.iloc[orig_idx:orig_idx+1]
            
            try:
                explanation = self.explainer.explain_individual_prediction(
                    customer_data, row['customer_id'], X.sample(100)
                )
                
                report_content += f"""
{'='*60}
CUSTOMER: {row['customer_id']}
DEFAULT RISK: {row['risk_probability']:.1%}
{'='*60}

CUSTOMER PROFILE:
- Age: {row['age']} years
- Annual Income: ${row['annual_income']:,.0f}
- Credit Score: {row['credit_score']}
- Employment: {row['employment_type']}

LOAN DETAILS:
- Loan Amount: ${row['loan_amount']:,.0f}
- Loan Term: {row['loan_term_months']} months
- Down Payment Ratio: {row['down_payment_ratio']:.1%}
- Debt-to-Income: {row['debt_to_income']:.1%}

RISK FACTORS:
"""
                
                # Add top risk factors
                for i, factor in enumerate(explanation['top_risk_factors'][:5], 1):
                    report_content += f"{i}. {factor['Feature']}: {factor['Value']:.3f} (Impact: +{factor['SHAP_Impact']:.3f})\n"
                
                report_content += "\nPROTECTIVE FACTORS:\n"
                for i, factor in enumerate(explanation['top_protective_factors'][:3], 1):
                    report_content += f"{i}. {factor['Feature']}: {factor['Value']:.3f} (Impact: {factor['SHAP_Impact']:.3f})\n"
                
                report_content += f"""
RECOMMENDATION: 
{'DENY LOAN - High default risk' if row['risk_probability'] > 0.8 else 'REVIEW CAREFULLY - Consider higher rate or additional collateral'}

"""
                
            except Exception as e:
                logging.warning(f"Could not generate explanation for customer {row['customer_id']}: {e}")
                report_content += f"""
CUSTOMER: {row['customer_id']} - DEFAULT RISK: {row['risk_probability']:.1%}
(Detailed explanation not available)

"""
        
        # Save high-risk report
        with open(f'{output_path}high_risk_customers_detailed.txt', 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        # Save high-risk customers CSV for easy filtering
        high_risk_customers.to_csv(f'{output_path}high_risk_customers.csv', index=False)
    
    def generate_risk_dashboard_data(self, results_df, output_path):
        """Generate data files for dashboard visualization"""
        # Risk distribution
        risk_dist = results_df['risk_category'].value_counts().to_dict()
        
        # Risk by demographics
        age_bins = pd.cut(results_df['age'], bins=[0, 25, 35, 50, 65, 100], labels=['18-25', '26-35', '36-50', '51-65', '65+'])
        risk_by_age = results_df.groupby(age_bins)['risk_probability'].mean()
        
        income_bins = pd.cut(results_df['annual_income'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        risk_by_income = results_df.groupby(income_bins)['risk_probability'].mean()
        
        credit_bins = pd.cut(results_df['credit_score'], bins=[0, 580, 670, 740, 800, 850], labels=['Poor', 'Fair', 'Good', 'Very Good', 'Excellent'])
        risk_by_credit_score = results_df.groupby(credit_bins)['risk_probability'].mean()
        
        # Save dashboard data
        dashboard_data = {
            'risk_distribution': risk_dist,
            'risk_by_age': {str(k): float(v) for k, v in risk_by_age.items() if pd.notna(v)},
            'risk_by_income': {str(k): float(v) for k, v in risk_by_income.items() if pd.notna(v)},
            'risk_by_credit_score': {str(k): float(v) for k, v in risk_by_credit_score.items() if pd.notna(v)},
            'total_customers': int(len(results_df)),
            'avg_risk': float(results_df['risk_probability'].mean()),
            'high_risk_count': int(len(results_df[results_df['risk_category'] == 'High Risk']))
        }
        
        # Save as JSON for easy dashboard consumption
        import json
        with open(f'{output_path}dashboard_data.json', 'w') as f:
            json.dump(dashboard_data, f, indent=2, default=str)

def main():
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    try:
        # Initialize report generator
        report_generator = RiskAssessmentReport()
        
        # Generate batch report
        results_df = report_generator.generate_batch_report('../data/auto_loan_data.csv')
        
        # Generate dashboard data
        report_generator.generate_risk_dashboard_data(results_df, '../output/')
        
        print("\n" + "="*60)
        print("AUTO LOAN RISK ASSESSMENT COMPLETED")
        print("="*60)
        
        # Display summary
        risk_summary = results_df['risk_category'].value_counts()
        total_customers = len(results_df)
        
        print(f"\nTotal Customers Assessed: {total_customers:,}")
        print(f"High Risk (>=70%): {risk_summary.get('High Risk', 0):,} ({risk_summary.get('High Risk', 0)/total_customers*100:.1f}%)")
        print(f"Medium Risk (40-69%): {risk_summary.get('Medium Risk', 0):,} ({risk_summary.get('Medium Risk', 0)/total_customers*100:.1f}%)")
        print(f"Low Risk (<40%): {risk_summary.get('Low Risk', 0):,} ({risk_summary.get('Low Risk', 0)/total_customers*100:.1f}%)")
        
        print(f"\nAverage Risk Probability: {results_df['risk_probability'].mean():.1%}")
        
        print("\nGenerated Files:")
        print("- customer_risk_assessments.csv (All customer assessments)")
        print("- risk_assessment_summary.txt (Executive summary)")
        print("- high_risk_customers_detailed.txt (Detailed high-risk analysis)")
        print("- high_risk_customers.csv (High-risk customers data)")
        print("- dashboard_data.json (Dashboard visualization data)")
        
        print(f"\nTop 5 Highest Risk Customers:")
        top_5 = results_df.head(5)
        for _, row in top_5.iterrows():
            print(f"- {row['customer_id']}: {row['risk_probability']:.1%} risk")
        
        return results_df
        
    except Exception as e:
        logging.error(f"Error generating risk assessment report: {e}")
        raise

if __name__ == "__main__":
    results = main()