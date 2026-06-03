"""
Model Training Script for Credit Risk Model - Task 4 (FIXED)
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.cluster import KMeans
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import warnings
warnings.filterwarnings('ignore')


RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CLUSTERS = 3

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("credit_risk_modeling")


# ============================================================
# 1. LOAD DATA (KEEP CUSTOMERID)
# ============================================================

def load_and_process_data():
    """Load raw data and apply feature engineering while keeping CustomerId."""
    print("=" * 60)
    print("STEP 1: Loading and Processing Data")
    print("=" * 60)
    
    # Load raw data
    raw_df = pd.read_csv('data/raw/data.csv')
    print(f" Raw data: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    
    # Import pipeline
    from src.data_processing import process_data
    
    # Process data but keep CustomerId by adding it back
    processed_df, pipeline = process_data(raw_df, fit=True)
    
    # Add CustomerId back to processed_df
    processed_df['CustomerId'] = raw_df['CustomerId'].values
    
    print(f" Processed data: {processed_df.shape[0]} rows, {processed_df.shape[1]} columns")
    print(f" Columns: {processed_df.columns.tolist()[:10]}...")
    
    return raw_df, processed_df, pipeline


# ============================================================
# 2. CREATE PROXY TARGET USING RFM
# ============================================================

def create_proxy_target(raw_df, processed_df):
    """
    Create proxy target using RFM features.
    Need to aggregate at customer level first.
    """
    print("\n" + "=" * 60)
    print("STEP 2: Creating Proxy Target Variable")
    print("=" * 60)
    
    # Get unique customers and their RFM stats from raw data
    customer_rfm = raw_df.groupby('CustomerId').agg({
        'TransactionId': 'count',  # Frequency
        'Amount': ['sum', 'mean']   # Monetary
    }).reset_index()
    
    customer_rfm.columns = ['CustomerId', 'frequency', 'monetary_sum', 'monetary_mean']
    
    # Calculate recency (days since last transaction)
    raw_df['TransactionStartTime'] = pd.to_datetime(raw_df['TransactionStartTime'])
    last_transaction = raw_df.groupby('CustomerId')['TransactionStartTime'].max()
    reference_date = raw_df['TransactionStartTime'].max()
    recency = (reference_date - last_transaction).dt.days.reset_index()
    recency.columns = ['CustomerId', 'recency']
    
    # Merge RFM
    customer_rfm = customer_rfm.merge(recency, on='CustomerId')
    
    print(f" RFM data for {len(customer_rfm)} customers")
    print(f"   Recency range: {customer_rfm['recency'].min()} to {customer_rfm['recency'].max()} days")
    print(f"   Frequency range: {customer_rfm['frequency'].min()} to {customer_rfm['frequency'].max()}")
    print(f"   Monetary range: {customer_rfm['monetary_sum'].min():.0f} to {customer_rfm['monetary_sum'].max():.0f}")
    
    # Prepare RFM features for clustering
    rfm_features = customer_rfm[['recency', 'frequency', 'monetary_sum']].copy()
    
    # Handle potential infinities
    rfm_features = rfm_features.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Standardize
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_features)
    
    # K-Means clustering
    print(f"\n Applying K-Means with {N_CLUSTERS} clusters...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    customer_rfm['cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # Analyze clusters
    cluster_summary = customer_rfm.groupby('cluster').agg({
        'recency': 'mean',
        'frequency': 'mean',
        'monetary_sum': 'mean'
    }).round(2)
    
    print("\n Cluster Analysis:")
    print(cluster_summary)
    
    # Identify high-risk cluster (high recency, low frequency, low monetary)
    # Lower frequency and monetary + higher recency = higher risk
    cluster_summary['risk_score'] = (
        cluster_summary['recency'].rank(ascending=False) +
        cluster_summary['frequency'].rank(ascending=True) +
        cluster_summary['monetary_sum'].rank(ascending=True)
    )
    
    high_risk_cluster = cluster_summary['risk_score'].idxmin()  # Lowest score = highest risk
    print(f"\n High-risk cluster: Cluster {high_risk_cluster}")
    print(f"   (High recency, Low frequency, Low monetary)")
    
    # Create proxy target
    customer_rfm['is_high_risk'] = (customer_rfm['cluster'] == high_risk_cluster).astype(int)
    
    high_risk_count = customer_rfm['is_high_risk'].sum()
    print(f"\n Proxy Target Distribution:")
    print(f"   High-risk (1): {high_risk_count} customers ({high_risk_count/len(customer_rfm)*100:.1f}%)")
    print(f"   Low-risk (0): {len(customer_rfm)-high_risk_count} customers ({(len(customer_rfm)-high_risk_count)/len(customer_rfm)*100:.1f}%)")
    
    # Map to transaction level
    risk_map = dict(zip(customer_rfm['CustomerId'], customer_rfm['is_high_risk']))
    processed_df['is_high_risk'] = processed_df['CustomerId'].map(risk_map)
    
    return processed_df, kmeans, scaler, high_risk_cluster


# ============================================================
# 3. PREPARE MODEL DATA
# ============================================================

def prepare_model_data(processed_df):
    """Separate features and target."""
    print("\n" + "=" * 60)
    print("STEP 3: Preparing Data for Modeling")
    print("=" * 60)
    
    # Exclude non-feature columns
    exclude_cols = ['CustomerId', 'is_high_risk', 'last_transaction_date']
    feature_cols = [col for col in processed_df.columns if col not in exclude_cols]
    
    X = processed_df[feature_cols]
    y = processed_df['is_high_risk']
    
    print(f" Features: {X.shape[1]} columns")
    print(f" Target distribution: {y.sum():.0f} positive ({(y.sum()/len(y))*100:.1f}%), {len(y)-y.sum():.0f} negative")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f" Train: {X_train.shape[0]} samples")
    print(f" Test: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test, feature_cols


# ============================================================
# 4. MODEL DEFINITIONS
# ============================================================

def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train Logistic Regression."""
    print("\n" + "=" * 50)
    print("Training: Logistic Regression")
    print("=" * 50)
    
    param_grid = {'C': [0.01, 0.1, 1, 10], 'class_weight': [None, 'balanced']}
    grid = GridSearchCV(LogisticRegression(random_state=RANDOM_STATE, max_iter=1000), 
                        param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    return evaluate_model(grid.best_estimator_, X_test, y_test, "LogisticRegression", grid.best_params_, grid.best_score_)


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest."""
    print("\n" + "=" * 50)
    print("Training: Random Forest")
    print("=" * 50)
    
    param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10, None], 'class_weight': [None, 'balanced']}
    grid = GridSearchCV(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1), 
                        param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    return evaluate_model(grid.best_estimator_, X_test, y_test, "RandomForest", grid.best_params_, grid.best_score_)


def train_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost."""
    print("\n" + "=" * 50)
    print("Training: XGBoost")
    print("=" * 50)
    
    try:
        from xgboost import XGBClassifier
        param_grid = {'n_estimators': [50, 100], 'max_depth': [3, 5], 'learning_rate': [0.01, 0.1]}
        grid = GridSearchCV(XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss', verbosity=0), 
                            param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
        grid.fit(X_train, y_train)
        return evaluate_model(grid.best_estimator_, X_test, y_test, "XGBoost", grid.best_params_, grid.best_score_)
    except ImportError:
        print(" XGBoost not installed. Skipping...")
        return None, None, None, None


def evaluate_model(model, X_test, y_test, model_name, best_params, cv_score):
    """Evaluate model and log to MLflow."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_proba)
    }
    
    print(f"   CV ROC-AUC: {cv_score:.4f}")
    print(f"   Test ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall: {metrics['recall']:.4f}")
    
    # Log to MLflow
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(best_params)
        mlflow.log_metrics(metrics)
        mlflow.log_metric("cv_roc_auc", cv_score)
        signature = infer_signature(X_test, y_proba)
        mlflow.sklearn.log_model(model, model_name, signature=signature)
    
    return model, metrics, best_params, cv_score


# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("CREDIT RISK MODEL TRAINING - TASK 4")
    print("=" * 60)
    
    # Load data
    raw_df, processed_df, pipeline = load_and_process_data()
    
    # Create proxy target
    processed_df, kmeans, scaler, high_risk_cluster = create_proxy_target(raw_df, processed_df)
    
    # Save clustering artifacts
    joblib.dump(kmeans, 'models/kmeans_cluster.pkl')
    joblib.dump(scaler, 'models/rfm_scaler.pkl')
    
    # Prepare for modeling
    X_train, X_test, y_train, y_test, feature_cols = prepare_model_data(processed_df)
    
    # Train models
    results = {}
    
    lr_model, lr_metrics, lr_params, lr_cv = train_logistic_regression(X_train, X_test, y_train, y_test)
    results['LogisticRegression'] = (lr_model, lr_metrics, lr_params, lr_cv)
    
    rf_model, rf_metrics, rf_params, rf_cv = train_random_forest(X_train, X_test, y_train, y_test)
    results['RandomForest'] = (rf_model, rf_metrics, rf_params, rf_cv)
    
    xgb_model, xgb_metrics, xgb_params, xgb_cv = train_xgboost(X_train, X_test, y_train, y_test)
    if xgb_model is not None:
        results['XGBoost'] = (xgb_model, xgb_metrics, xgb_params, xgb_cv)
    
    # Compare models
    print("\n" + "=" * 60)
    print("STEP 4: Model Comparison")
    print("=" * 60)
    
    comparison = []
    for name, (model, metrics, params, cv) in results.items():
        comparison.append({'Model': name, 'ROC-AUC': metrics['roc_auc'], 'F1': metrics['f1'], 'Precision': metrics['precision'], 'Recall': metrics['recall']})
    
    comp_df = pd.DataFrame(comparison).sort_values('ROC-AUC', ascending=False)
    print(comp_df.to_string(index=False))
    
    # Save best model
    best_name = comp_df.iloc[0]['Model']
    best_model, best_metrics, best_params, best_cv = results[best_name]
    
    joblib.dump(best_model, 'models/best_model.pkl')
    print(f"\n Best Model: {best_name}")
    print(f"   Test ROC-AUC: {best_metrics['roc_auc']:.4f}")
    print(f" Saved to models/best_model.pkl")
    
    print("\n" + "=" * 60)
    print("TASK 4 COMPLETE!")
    print("=" * 60)
    print("\nRun 'mlflow ui' to view experiment dashboard")
    
    return results


if __name__ == "__main__":
    results = main()