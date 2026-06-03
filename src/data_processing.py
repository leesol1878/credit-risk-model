"""
Data Processing Pipeline for Credit Risk Model
Complete feature engineering pipeline for Task 3
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# 1. CUSTOM TRANSFORMERS
# ============================================================

class CustomerAggregateFeatures(BaseEstimator, TransformerMixin):
    """Create customer-level aggregate features."""
    
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        df = X.copy()
        
        # Create customer-level aggregates
        customer_agg = df.groupby('CustomerId').agg({
            'Amount': ['sum', 'mean', 'count', 'std', 'min', 'max']
        }).reset_index()
        
        # Flatten column names
        customer_agg.columns = [
            'CustomerId', 'total_amount', 'avg_amount', 'transaction_count',
            'std_amount', 'min_amount', 'max_amount'
        ]
        
        # Fill NaN std with 0 (for customers with single transaction)
        customer_agg['std_amount'] = customer_agg['std_amount'].fillna(0)
        
        # Merge back
        df = df.merge(customer_agg, on='CustomerId', how='left')
        
        return df


class TimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract time-based features from TransactionStartTime."""
    
    def __init__(self, datetime_col='TransactionStartTime'):
        self.datetime_col = datetime_col
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        df = X.copy()
        
        # Convert to datetime
        df[self.datetime_col] = pd.to_datetime(df[self.datetime_col])
        
        # Extract features
        df['hour'] = df[self.datetime_col].dt.hour
        df['day_of_month'] = df[self.datetime_col].dt.day
        df['month'] = df[self.datetime_col].dt.month
        df['year'] = df[self.datetime_col].dt.year
        df['day_of_week'] = df[self.datetime_col].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        return df


class AmountFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transform Amount feature to handle skewness and negative values."""
    
    def __init__(self, amount_col='Amount'):
        self.amount_col = amount_col
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        df = X.copy()
        
        # Log transform
        df['log_amount'] = np.log1p(np.abs(df[self.amount_col]))
        
        # Flag for refunds
        df['is_refund'] = (df[self.amount_col] < 0).astype(int)
        
        # Absolute amount
        df['abs_amount'] = np.abs(df[self.amount_col])
        
        return df


class RFMFeatureCreator(BaseEstimator, TransformerMixin):
    """Create RFM features for clustering."""
    
    def __init__(self, reference_date=None):
        self.reference_date = reference_date
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        df = X.copy()
        
        if self.reference_date is None:
            if 'TransactionStartTime' in df.columns:
                self.reference_date = pd.to_datetime(df['TransactionStartTime']).max()
            else:
                self.reference_date = pd.Timestamp.now()
        
        if 'TransactionStartTime' in df.columns:
            df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
            last_transaction = df.groupby('CustomerId')['TransactionStartTime'].max()
            df['last_transaction_date'] = df['CustomerId'].map(last_transaction)
            df['recency_days'] = (self.reference_date - df['last_transaction_date']).dt.days
            df['recency_days'] = df['recency_days'].fillna(0)
        
        return df


# ============================================================
# 2. MAIN PIPELINE
# ============================================================

def create_feature_pipeline():
    """
    Create the complete feature engineering pipeline.
    """
    
    # Define columns
    categorical_cols = ['ProductCategory', 'ChannelId', 'PricingStrategy']
    numerical_cols = ['Amount', 'Value']
    
    # Numerical transformer
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical transformer
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )
    
    # Complete pipeline
    pipeline = Pipeline(steps=[
        ('time_features', TimeFeatureExtractor()),
        ('amount_features', AmountFeatureEngineer()),
        ('customer_features', CustomerAggregateFeatures()),
        ('rfm_features', RFMFeatureCreator()),
        ('preprocessor', preprocessor)
    ])
    
    return pipeline


def get_feature_names(pipeline, df_sample):
    """
    Get feature names after transformation.
    """
    feature_names = []
    
    # Time features
    time_features = ['hour', 'day_of_month', 'month', 'year', 'day_of_week', 'is_weekend']
    feature_names.extend(time_features)
    
    # Amount features
    amount_features = ['log_amount', 'is_refund', 'abs_amount']
    feature_names.extend(amount_features)
    
    # Customer features
    customer_features = ['total_amount', 'avg_amount', 'transaction_count', 
                         'std_amount', 'min_amount', 'max_amount']
    feature_names.extend(customer_features)
    
    # RFM features
    feature_names.append('recency_days')
    
    # Numerical scaled features
    feature_names.extend(['Amount_scaled', 'Value_scaled'])
    
    # Categorical one-hot features
    preprocessor = pipeline.named_steps['preprocessor']
    cat_transformer = preprocessor.named_transformers_['cat']
    categorical_cols = ['ProductCategory', 'ChannelId', 'PricingStrategy']
    
    for i, col in enumerate(categorical_cols):
        categories = cat_transformer.named_steps['onehot'].categories_[i]
        for cat in categories:
            feature_names.append(f"{col}_{cat}")
    
    return feature_names


def process_data(df, fit=True, pipeline=None):
    """
    Process raw data into model-ready format.
    """
    if fit:
        pipeline = create_feature_pipeline()
        transformed_array = pipeline.fit_transform(df)
        feature_names = get_feature_names(pipeline, df)
    else:
        if pipeline is None:
            raise ValueError("Pipeline required when fit=False")
        transformed_array = pipeline.transform(df)
        feature_names = get_feature_names(pipeline, df)
    
    processed_df = pd.DataFrame(transformed_array, columns=feature_names)
    
    return processed_df, pipeline


def save_pipeline(pipeline, filepath='models/feature_pipeline.pkl'):
    """Save pipeline to disk."""
    import joblib
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(pipeline, filepath)
    print(f"- Pipeline saved to {filepath}")


def load_pipeline(filepath='models/feature_pipeline.pkl'):
    """Load pipeline from disk."""
    import joblib
    return joblib.load(filepath)


# ============================================================
# 3. TEST THE PIPELINE
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING FEATURE ENGINEERING PIPELINE")
    print("=" * 60)
    
    # Load data
    print("\n Loading data...")
    df = pd.read_csv('data/raw/data.csv')
    print(f"   Raw data: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Process data
    print("\n Processing data (this may take 30-60 seconds)...")
    processed_df, pipeline = process_data(df, fit=True)
    print(f"   Processed data: {processed_df.shape[0]} rows, {processed_df.shape[1]} columns")
    
    # Validation
    print("\n Validation checks:")
    print(f"   No missing values: {processed_df.isnull().sum().sum() == 0}")
    print(f"   All finite values: {np.isfinite(processed_df.values).all()}")
    
    # Save pipeline
    print("\n Saving pipeline...")
    save_pipeline(pipeline)
    
    print("\n" + "=" * 60)
    print(" PIPELINE TEST SUCCESSFUL!")
    print("=" * 60)
    print(f"\n Final feature count: {processed_df.shape[1]}")
    print("\n First 5 rows of processed data:")
    print(processed_df.head())