"""
Simple demo script for Auto Loan Default Risk Prediction
"""
import os
import sys
import logging

# Add src to path
sys.path.append('./src')

def main():
    print("="*60)
    print("AUTO LOAN DEFAULT RISK PREDICTION DEMO")
    print("="*60)
    
    # Set up basic logging
    logging.basicConfig(level=logging.INFO)
    
    try:
        print("\n1. Generating synthetic data...")
        from data_generator import generate_auto_loan_data
        df = generate_auto_loan_data(5000)  # Smaller dataset for demo
        df.to_csv('./data/auto_loan_data.csv', index=False)
        print(f"   > Generated {len(df)} customer records")
        print(f"   > Default rate: {df['default'].mean():.1%}")
        
        print("\n2. Training machine learning models...")
        from model_training import AutoLoanRiskModel
        model_trainer = AutoLoanRiskModel()
        X, y, df_features = model_trainer.load_and_prepare_data('./data/auto_loan_data.csv')
        X_train, X_test, y_train, y_test = model_trainer.split_data(X, y)
        
        model_trainer.train_logistic_regression(X_train, y_train)
        model_trainer.train_random_forest(X_train, y_train)
        model_trainer.train_xgboost(X_train, y_train)
        
        results = model_trainer.evaluate_models(X_test, y_test)
        model_trainer.plot_roc_curves(results, y_test, './output/roc_curves.png')
        model_trainer.plot_confusion_matrices(results, y_test, './output/confusion_matrices.png')
        model_trainer.plot_feature_importance(save_path='./output/feature_importance.png')
        model_trainer.save_model('./models/best_model.pkl')
        
        print(f"   > Best model: {model_trainer.model_name}")
        print(f"   > AUC Score: {results[model_trainer.model_name]['auc_score']:.3f}")
        
        print("\n3. Generating model explanations...")
        from model_explainability import ModelExplainer
        explainer = ModelExplainer('./models/best_model.pkl')
        sample_size = min(100, len(X))
        X_sample = X.sample(n=sample_size, random_state=42)
        explainer.explain_predictions(X_sample)
        print("   > SHAP analysis completed")
        
        print("\n4. Creating risk assessment reports...")
        from risk_assessment_report import RiskAssessmentReport
        report_generator = RiskAssessmentReport('./models/best_model.pkl')
        results_df = report_generator.generate_batch_report('./data/auto_loan_data.csv', './output/')
        report_generator.generate_risk_dashboard_data(results_df, './output/')
        
        # Summary statistics
        risk_summary = results_df['risk_category'].value_counts()
        total = len(results_df)
        
        print(f"   > Assessed {total:,} customers")
        print(f"   > High Risk: {risk_summary.get('High Risk', 0)} ({risk_summary.get('High Risk', 0)/total*100:.1f}%)")
        print(f"   > Medium Risk: {risk_summary.get('Medium Risk', 0)} ({risk_summary.get('Medium Risk', 0)/total*100:.1f}%)")
        print(f"   > Low Risk: {risk_summary.get('Low Risk', 0)} ({risk_summary.get('Low Risk', 0)/total*100:.1f}%)")
        
        print("\n" + "="*60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        print("\nGenerated Files:")
        print("Data & Models:")
        print("   - data/auto_loan_data.csv (Raw data)")
        print("   - models/best_model.pkl (Trained model)")
        
        print("\nVisualizations:")
        print("   - output/roc_curves.png")
        print("   - output/confusion_matrices.png") 
        print("   - output/feature_importance.png")
        print("   - output/shap_summary_plot.png")
        
        print("\nReports:")
        print("   - output/customer_risk_assessments.csv")
        print("   - output/risk_assessment_summary.txt")
        print("   - output/high_risk_customers_detailed.txt")
        
        print("\nKey Insights:")
        top_5 = results_df.nlargest(5, 'risk_probability')
        print(f"   - Average risk probability: {results_df['risk_probability'].mean():.1%}")
        print(f"   - Highest risk customer: {top_5.iloc[0]['customer_id']} ({top_5.iloc[0]['risk_probability']:.1%})")
        
        print("\nNext Steps:")
        print("   1. Review the risk assessment summary report")
        print("   2. Examine high-risk customer details")
        print("   3. Analyze SHAP explanations for model insights")
        print("   4. Use the trained model for new predictions")
        
        return True
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)