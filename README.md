# Auto Loan Default Risk Prediction Model

A comprehensive machine learning system for predicting auto loan default risk, featuring model training, explainability analysis, and detailed risk assessment reporting.

## 🎯 Project Overview

This system helps lenders proactively manage credit risk by predicting which customers are likely to default on their auto loans. It provides:

- **Risk Prediction**: ML models to predict default probability
- **Model Explainability**: SHAP analysis to understand risk factors
- **Comprehensive Reporting**: Detailed risk assessments and recommendations
- **Easy-to-use Interface**: Simple command-line application

## 📊 Features

### Machine Learning Components
- **Data Preprocessing**: Automated data cleaning and feature engineering
- **Multiple Models**: Logistic Regression, Random Forest, and XGBoost
- **Model Evaluation**: ROC curves, confusion matrices, and performance metrics
- **Feature Engineering**: DTI ratios, payment history, risk indicators

### Explainability & Insights
- **SHAP Analysis**: Understand which features drive risk predictions
- **Individual Explanations**: Detailed risk factor analysis per customer
- **Feature Importance**: Identify the most predictive risk factors

### Risk Assessment & Reporting
- **Risk Categorization**: High (≥70%), Medium (40-69%), Low (<40%) risk levels
- **Executive Summary**: High-level overview for decision makers
- **Detailed Reports**: Individual customer risk profiles
- **Dashboard Data**: JSON exports for visualization tools

## 🚀 Quick Start

### Installation

#### Option 1: Quick Setup (Recommended)
```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
python install_requirements.py
```

#### Option 2: Manual Setup
1. **Create virtual environment**:
   ```bash
   python -m venv .venv
   ```

2. **Activate virtual environment**:
   ```bash
   # Windows
   .venv\Scripts\activate
   
   # macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

#### Run the Application
```bash
# Quick demo (recommended for first run)
python run_demo.py

# Full application with options
python main.py --mode full
```

### Basic Usage

```bash
# Run full pipeline (recommended for first time)
python main.py --mode full

# Only train models
python main.py --mode train

# Only generate predictions and reports
python main.py --mode report

# Force model retraining
python main.py --mode full --retrain
```

## 📁 Project Structure

```
Auto Loan Project/
├── main.py                 # Main application script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── src/                   # Source code
│   ├── data_generator.py        # Synthetic data generation
│   ├── data_preprocessing.py    # Data cleaning & feature engineering
│   ├── model_training.py        # ML model training & evaluation
│   ├── model_explainability.py # SHAP analysis & explanations
│   └── risk_assessment_report.py # Risk reporting & analysis
├── data/                  # Data files
│   ├── auto_loan_data.csv       # Raw dataset
│   └── processed_auto_loan_data.csv # Processed features
├── models/                # Trained models
│   └── best_model.pkl           # Best performing model
├── output/                # Generated reports & visualizations
│   ├── customer_risk_assessments.csv    # All customer risk scores
│   ├── risk_assessment_summary.txt      # Executive summary
│   ├── high_risk_customers_detailed.txt # High-risk customer details
│   ├── high_risk_customers.csv          # High-risk customer data
│   ├── dashboard_data.json              # Dashboard visualization data
│   ├── roc_curves.png                   # Model ROC curves
│   ├── confusion_matrices.png           # Confusion matrices
│   ├── feature_importance.png           # Feature importance plot
│   ├── shap_summary_plot.png           # SHAP summary
│   ├── shap_feature_importance.png     # SHAP feature importance
│   └── shap_waterfall_example.png      # SHAP waterfall plot
└── logs/                  # Application logs
```

## 📈 Model Performance

The system trains and compares three models:
- **Logistic Regression**: Fast, interpretable baseline
- **Random Forest**: Handles non-linear relationships
- **XGBoost**: High-performance gradient boosting

The best performing model is automatically selected based on AUC score.

## 🔍 Key Risk Factors

The model identifies several important risk factors:
- **Credit Score**: Lower scores indicate higher risk
- **Debt-to-Income Ratio**: Higher ratios increase default probability
- **Down Payment Ratio**: Lower down payments increase risk
- **Payment History**: Recent late payments are strong predictors
- **Previous Defaults**: History of defaults increases risk
- **Employment Stability**: Longer employment reduces risk

## 📊 Output Files

### For Business Users
- **`risk_assessment_summary.txt`**: Executive summary with key insights
- **`high_risk_customers_detailed.txt`**: Detailed analysis of high-risk customers
- **`customer_risk_assessments.csv`**: Complete risk scores for all customers

### For Data Scientists
- **Model evaluation plots**: ROC curves, confusion matrices
- **SHAP analysis plots**: Feature importance and explanations
- **`dashboard_data.json`**: Structured data for building dashboards

## 🎛️ Usage Examples

### Full Pipeline
```bash
# Generate data, train models, create reports
python main.py --mode full --samples 10000
```

### Training Only
```bash
# Train models with existing data
python main.py --mode train --retrain
```

### Reporting Only
```bash
# Generate reports with trained model
python main.py --mode report
```

### Custom Data File
```bash
# Use your own data file
python main.py --data-file /path/to/your/data.csv
```

## 🔧 Customization

### Adding New Features
1. Modify `data_preprocessing.py` to add feature engineering
2. Update the preprocessing pipeline
3. Retrain models with `--retrain` flag

### Using Real Data
1. Prepare your data with the same column structure as the synthetic data
2. Use `--data-file` parameter to specify your data file
3. Ensure data follows the expected format (see `data_generator.py` for schema)

### Model Tuning
1. Modify hyperparameter grids in `model_training.py`
2. Add new models by extending the `AutoLoanRiskModel` class
3. Update evaluation metrics as needed

## 📋 Requirements

- **Python 3.7+** (tested with Python 3.13)
- **Virtual Environment** (recommended for isolation)

### Core Dependencies (automatically installed):
- **pandas==2.3.1** - Data manipulation and analysis
- **numpy==2.2.6** - Numerical computing
- **scikit-learn==1.7.1** - Machine learning algorithms
- **xgboost==3.0.2** - Gradient boosting framework
- **matplotlib==3.10.3** - Plotting and visualization
- **seaborn==0.13.2** - Statistical data visualization
- **shap==0.48.0** - Model explainability analysis
- **joblib==1.5.1** - Model serialization

All exact versions are specified in `requirements.txt` for reproducible installations.

## 🚨 Important Notes

- **Synthetic Data**: This demo uses synthetic data for illustration
- **Model Validation**: Always validate models with real historical data
- **Regulatory Compliance**: Ensure compliance with fair lending practices
- **Data Privacy**: Handle customer data according to privacy regulations

## 📞 Support

For questions or issues:
1. Check the logs in the `logs/` directory
2. Review the generated reports for insights
3. Examine model performance metrics

## 🎯 Next Steps

1. **Deploy the Model**: Integrate with your loan origination system
2. **Monitor Performance**: Track model performance over time
3. **A/B Testing**: Compare model predictions with actual outcomes
4. **Regulatory Review**: Ensure compliance with lending regulations
5. **Dashboard Integration**: Use `dashboard_data.json` to build monitoring dashboards

---

**Strategic Impact**: This system helps lenders reduce losses, improve approval strategies, and make data-driven lending decisions while maintaining explainability and regulatory compliance.