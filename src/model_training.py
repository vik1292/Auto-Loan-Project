import pandas as pd
import numpy as np
import joblib
import logging
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import DataPreprocessor

class AutoLoanRiskModel:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.model_name = None
        self.preprocessor = DataPreprocessor()
        self.feature_names = []
        
    def load_and_prepare_data(self, file_path):
        """Load and prepare data for modeling"""
        df = self.preprocessor.load_data(file_path)
        df_clean = self.preprocessor.clean_data(df)
        df_features = self.preprocessor.engineer_features(df_clean)
        X, y = self.preprocessor.prepare_features(df_features)
        self.feature_names = self.preprocessor.get_feature_names()
        return X, y, df_features
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        logging.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        logging.info("Training Logistic Regression...")
        
        param_grid = {
            'C': [0.1, 1, 10],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear']
        }
        
        lr = LogisticRegression(random_state=42, max_iter=1000)
        grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        self.models['logistic_regression'] = grid_search.best_estimator_
        logging.info(f"Best LR params: {grid_search.best_params_}")
        logging.info(f"Best LR CV score: {grid_search.best_score_:.4f}")
        
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        logging.info("Training Random Forest...")
        
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        self.models['random_forest'] = grid_search.best_estimator_
        logging.info(f"Best RF params: {grid_search.best_params_}")
        logging.info(f"Best RF CV score: {grid_search.best_score_:.4f}")
        
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        logging.info("Training XGBoost...")
        
        param_grid = {
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'n_estimators': [100, 200],
            'subsample': [0.8, 1.0]
        }
        
        xgb_clf = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        grid_search = GridSearchCV(xgb_clf, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        self.models['xgboost'] = grid_search.best_estimator_
        logging.info(f"Best XGB params: {grid_search.best_params_}")
        logging.info(f"Best XGB CV score: {grid_search.best_score_:.4f}")
        
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        results = {}
        
        for name, model in self.models.items():
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'auc_score': auc_score,
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }
            
            logging.info(f"{name.upper()} - AUC Score: {auc_score:.4f}")
        
        # Select best model based on AUC
        best_model_name = max(results.keys(), key=lambda x: results[x]['auc_score'])
        self.best_model = results[best_model_name]['model']
        self.model_name = best_model_name
        
        logging.info(f"Best model: {best_model_name} (AUC: {results[best_model_name]['auc_score']:.4f})")
        
        return results
    
    def plot_roc_curves(self, results, y_test, save_path='../output/roc_curves.png'):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for name, result in results.items():
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            auc_score = result['auc_score']
            plt.plot(fpr, tpr, label=f'{name.title()} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Auto Loan Default Risk Models')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"ROC curves saved to {save_path}")
    
    def plot_confusion_matrices(self, results, y_test, save_path='../output/confusion_matrices.png'):
        """Plot confusion matrices for all models"""
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (name, result) in enumerate(results.items()):
            cm = result['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
            axes[idx].set_title(f'{name.title()}\nAUC: {result["auc_score"]:.3f}')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"Confusion matrices saved to {save_path}")
    
    def get_feature_importance(self):
        """Get feature importance from the best model"""
        if self.best_model is None:
            return None
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importance = np.abs(self.best_model.coef_[0])
        else:
            return None
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def plot_feature_importance(self, top_n=15, save_path='../output/feature_importance.png'):
        """Plot feature importance"""
        feature_importance = self.get_feature_importance()
        
        if feature_importance is None:
            logging.warning("Feature importance not available for this model")
            return
        
        plt.figure(figsize=(10, 8))
        top_features = feature_importance.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importance - {self.model_name.title()}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"Feature importance plot saved to {save_path}")
        
        return feature_importance
    
    def save_model(self, save_path='../models/best_model.pkl'):
        """Save the best model"""
        if self.best_model is not None:
            model_data = {
                'model': self.best_model,
                'model_name': self.model_name,
                'feature_names': self.feature_names,
                'preprocessor': self.preprocessor
            }
            joblib.dump(model_data, save_path)
            logging.info(f"Best model saved to {save_path}")
        else:
            logging.warning("No model to save")
    
    def predict_risk(self, customer_data):
        """Predict default risk for new customers"""
        if self.best_model is None:
            raise ValueError("No trained model available")
        
        # Ensure customer_data has the same features as training data
        if len(customer_data.columns) != len(self.feature_names):
            logging.warning("Feature count mismatch. Adjusting...")
        
        risk_proba = self.best_model.predict_proba(customer_data)[:, 1]
        risk_category = np.where(risk_proba > 0.7, 'High Risk',
                        np.where(risk_proba > 0.4, 'Medium Risk', 'Low Risk'))
        
        return risk_proba, risk_category

def main():
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Initialize model
    model = AutoLoanRiskModel()
    
    # Load and prepare data
    X, y, df_features = model.load_and_prepare_data('../data/auto_loan_data.csv')
    
    # Split data
    X_train, X_test, y_train, y_test = model.split_data(X, y)
    
    # Train models
    model.train_logistic_regression(X_train, y_train)
    model.train_random_forest(X_train, y_train)
    model.train_xgboost(X_train, y_train)
    
    # Evaluate models
    results = model.evaluate_models(X_test, y_test)
    
    # Create visualizations
    model.plot_roc_curves(results, y_test)
    model.plot_confusion_matrices(results, y_test)
    feature_importance = model.plot_feature_importance()
    
    # Save the best model
    model.save_model()
    
    # Print summary
    print("\n=== Model Training Summary ===")
    print(f"Best Model: {model.model_name}")
    print(f"Test AUC Score: {results[model.model_name]['auc_score']:.4f}")
    print("\nTop 10 Most Important Features:")
    if feature_importance is not None:
        print(feature_importance.head(10).to_string(index=False))
    
    return model, results

if __name__ == "__main__":
    model, results = main()