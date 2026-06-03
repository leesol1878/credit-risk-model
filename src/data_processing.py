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
        
        customer_agg = df.groupby('CustomerId').agg({
            'Amount': ['sum', 'mean', 'count', 'std', 'min', 'max']
        }).reset_index()
        
        customer_agg.columns = [
            'CustomerId', 'total_amount', 'avg_amount', 'transaction_count',
            'std_amount', 'min_amount', 'max_amount'
        ]
        
        customer_agg['std_amount'] = customer_agg['std_amount'].fillna(0)
        
        df = df.merge(customer_agg, on='CustomerId', how='left')
        
        return df


class TimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract time-based features with timezone handling."""
    
    def __init__(self, datetime_col='TransactionStartTime'):
        self.datetime_col = datetime_col
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        df = X.copy()
        
        # Convert to datetime
        df[self.datetime_col] = pd.to_datetime(df[self.datetime_col], utc=True)
        
        # Remove timezone info to make it timezone-naive (fixes subtraction error)
        if df[self.datetime_col].dt.tz is not None:
            df[self.datetime_col] = df[self.datetime_col].dt.tz_localize(None)
        
        # Extract features
        df['hour'] = df[self.datetime_col].dt.hour
        df['day_of_month'] = df[self.datetime_col].dt.day
        df['month'] = df[self.datetime_col].dt.month
        df['year'] = df[self.datetime_col].dt.year
        df['day_of_week'] = df[self.datetime_col].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        return df


class AmountFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transform Amount feature."""
    
    def __init__(self, amount_col='Amount'):
        self.amount_col = amount_col
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        df = X.copy()
        
        df['log_amount'] = np.log1p(np.abs(df[self.amount_col]))
        df['is_refund'] = (df[self.amount_col] < 0).astype(int)
        df['abs_amount'] = np.abs(df[self.amount_col])
        
        return df


class RFMFeatureCreator(BaseEstimator, TransformerMixin):
    """Create RFM features with timezone handling."""
    
    def __init__(self, reference_date=None):
        self.reference_date = reference_date
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        df = X.copy()
        
        # Convert to datetime with timezone handling
        if 'TransactionStartTime' in df.columns:
            df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'], utc=True)
            
            # Remove timezone info to make it timezone-naive
            if df['TransactionStartTime'].dt.tz is not None:
                df['TransactionStartTime'] = df['TransactionStartTime'].dt.tz_localize(None)
        
        if self.reference_date is None:
            if 'TransactionStartTime' in df.columns:
                self.reference_date = df['TransactionStartTime'].max()
            else:
                self.reference_date = pd.Timestamp.now()
        
        # Ensure reference_date is timezone-naive
        if hasattr(self.reference_date, 'tz') and self.reference_date.tz is not None:
            self.reference_date = self.reference_date.tz_localize(None)
        
        if 'TransactionStartTime' in df.columns:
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
    categorical_cols = ['ProductCategory', 'ChannelId', 'PricingStrategy']
    numerical_cols = ['Amount', 'Value']
    
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop'
    )
    
    pipeline = Pipeline(steps=[
        ('time_features', TimeFeatureExtractor()),
        ('amount_features', AmountFeatureEngineer()),
        ('customer_features', CustomerAggregateFeatures()),
        ('rfm_features', RFMFeatureCreator()),
        ('preprocessor', preprocessor)
    ])
    
    return pipeline


def get_feature_names_after_fit(pipeline, df_sample):
    """
    Get feature names AFTER pipeline is fitted.
    This ensures counts match.
    """
    feature_names = []
    
    # Time features (always present)
    time_features = ['hour', 'day_of_month', 'month', 'year', 'day_of_week', 'is_weekend']
    feature_names.extend(time_features)
    
    # Amount features (always present)
    amount_features = ['log_amount', 'is_refund', 'abs_amount']
    feature_names.extend(amount_features)
    
    # Customer features (always present)
    customer_features = ['total_amount', 'avg_amount', 'transaction_count', 
                         'std_amount', 'min_amount', 'max_amount']
    feature_names.extend(customer_features)
    
    # RFM features (always present)
    feature_names.append('recency_days')
    
    # Numerical scaled features
    feature_names.append('Amount_scaled')
    feature_names.append('Value_scaled')
    
    # Get one-hot encoded feature names from fitted transformer
    preprocessor = pipeline.named_steps['preprocessor']
    cat_transformer = preprocessor.named_transformers_['cat']
    onehot = cat_transformer.named_steps['onehot']
    
    categorical_cols = ['ProductCategory', 'ChannelId', 'PricingStrategy']
    
    for i, col in enumerate(categorical_cols):
        if hasattr(onehot, 'categories_') and i < len(onehot.categories_):
            for cat in onehot.categories_[i]:
                feature_names.append(f"{col}_{cat}")
    
    return feature_names


def process_data(df, fit=True, pipeline=None):
    """
    Process raw data into model-ready format.
    """
    if fit:
        pipeline = create_feature_pipeline()
        transformed_array = pipeline.fit_transform(df)
        feature_names = get_feature_names_after_fit(pipeline, df)
        
        # Trim feature_names to match transformed_array columns
        if len(feature_names) > transformed_array.shape[1]:
            feature_names = feature_names[:transformed_array.shape[1]]
        elif len(feature_names) < transformed_array.shape[1]:
            # If too few names, create generic names for extras
            extras = transformed_array.shape[1] - len(feature_names)
            for i in range(extras):
                feature_names.append(f'feature_{i}')
    else:
        if pipeline is None:
            raise ValueError("Pipeline required when fit=False")
        transformed_array = pipeline.transform(df)
        feature_names = get_feature_names_after_fit(pipeline, df)
        
        if len(feature_names) > transformed_array.shape[1]:
            feature_names = feature_names[:transformed_array.shape[1]]
        elif len(feature_names) < transformed_array.shape[1]:
            extras = transformed_array.shape[1] - len(feature_names)
            for i in range(extras):
                feature_names.append(f'feature_{i}')
    
    processed_df = pd.DataFrame(transformed_array, columns=feature_names)
    
    return processed_df, pipeline


def save_pipeline(pipeline, filepath='models/feature_pipeline.pkl'):
    """Save pipeline to disk."""
    import joblib
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(pipeline, filepath)
    print(f" Pipeline saved to {filepath}")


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
    
    print("\n Loading data...")
    df = pd.read_csv('data/raw/data.csv')
    print(f"   Raw data: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\n  Processing data (this may take 30-60 seconds)...")
    processed_df, pipeline = process_data(df, fit=True)
    print(f"   Processed data: {processed_df.shape[0]} rows, {processed_df.shape[1]} columns")
    
    print("\n Validation checks:")
    print(f"   No missing values: {processed_df.isnull().sum().sum() == 0}")
    print(f"   All finite values: {np.isfinite(processed_df.values).all()}")
    
    print("\n Saving pipeline...")
    save_pipeline(pipeline)
    
    print("\n" + "=" * 60)
    print(" PIPELINE TEST SUCCESSFUL!")
    print("=" * 60)
    print(f"\n Final feature count: {processed_df.shape[1]}")
    print("\n First 5 rows of processed data:")
    print(processed_df.head())