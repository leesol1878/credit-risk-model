"""
FastAPI Application for Credit Risk Model - WORKING VERSION
Uses the trained model with proper feature engineering
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import uvicorn

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(title="Credit Risk Model API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = None
FEATURE_NAMES = None


class TransactionData(BaseModel):
    TransactionId: str
    CustomerId: str
    Amount: float
    Value: int
    ProductCategory: str
    ChannelId: str
    PricingStrategy: int
    TransactionStartTime: str


class PredictionRequest(BaseModel):
    transactions: List[TransactionData]


class PredictionResponse(BaseModel):
    customer_id: str
    risk_probability: float
    credit_score: float
    risk_category: str
    recommendation: str


def load_model():
    """Load the trained model and get feature names"""
    global MODEL, FEATURE_NAMES
    try:
        MODEL = joblib.load('models/best_model.pkl')
        print("✅ Model loaded successfully")
        
        # Get feature names from the model if available
        if hasattr(MODEL, 'feature_names_in_'):
            FEATURE_NAMES = MODEL.feature_names_in_
            print(f"✅ Model expects {len(FEATURE_NAMES)} features")
        else:
            # Define the expected features based on training
            FEATURE_NAMES = [
                'Amount_scaled', 'Value_scaled', 'log_amount', 'is_refund', 'abs_amount',
                'total_amount', 'avg_amount', 'transaction_count', 'std_amount', 'min_amount',
                'max_amount', 'recency_days', 'hour', 'day_of_month', 'month', 'year',
                'day_of_week', 'is_weekend', 'ProductCategory_airtime',
                'ProductCategory_financial_services', 'ChannelId_ChannelId_1',
                'ChannelId_ChannelId_2', 'ChannelId_ChannelId_3', 'ChannelId_ChannelId_5'
            ]
            print(f"✅ Using predefined {len(FEATURE_NAMES)} features")
        
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False


def create_features(transaction):
    """Create all 19 features from a single transaction"""
    
    amount = transaction.Amount
    value = transaction.Value
    product_category = transaction.ProductCategory
    channel_id = transaction.ChannelId
    pricing_strategy = transaction.PricingStrategy
    
    # Amount features
    log_amount = np.log1p(abs(amount))
    is_refund = 1 if amount < 0 else 0
    abs_amount = abs(amount)
    
    # Customer aggregates (for single transaction, use same values)
    total_amount = amount
    avg_amount = amount
    transaction_count = 1
    std_amount = 0
    min_amount = amount
    max_amount = amount
    recency_days = 30  # Default value
    
    # Time features (using current time if not provided)
    import datetime
    try:
        dt = pd.to_datetime(transaction.TransactionStartTime)
    except:
        dt = datetime.datetime.now()
    
    hour = dt.hour
    day_of_month = dt.day
    month = dt.month
    year = dt.year
    day_of_week = dt.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0
    
    # Scaled features (using approximate scaling)
    amount_scaled = amount / 10000  # Rough scaling
    value_scaled = value / 10000
    
    # One-hot encoded features
    cat_airtime = 1 if product_category == 'airtime' else 0
    cat_financial = 1 if product_category == 'financial_services' else 0
    
    ch_1 = 1 if channel_id == 'ChannelId_1' else 0
    ch_2 = 1 if channel_id == 'ChannelId_2' else 0
    ch_3 = 1 if channel_id == 'ChannelId_3' else 0
    ch_5 = 1 if channel_id == 'ChannelId_5' else 0
    
    # Create feature dictionary
    features = {
        'Amount_scaled': amount_scaled,
        'Value_scaled': value_scaled,
        'log_amount': log_amount,
        'is_refund': is_refund,
        'abs_amount': abs_amount,
        'total_amount': total_amount,
        'avg_amount': avg_amount,
        'transaction_count': transaction_count,
        'std_amount': std_amount,
        'min_amount': min_amount,
        'max_amount': max_amount,
        'recency_days': recency_days,
        'hour': hour,
        'day_of_month': day_of_month,
        'month': month,
        'year': year,
        'day_of_week': day_of_week,
        'is_weekend': is_weekend,
        'ProductCategory_airtime': cat_airtime,
        'ProductCategory_financial_services': cat_financial,
        'ChannelId_ChannelId_1': ch_1,
        'ChannelId_ChannelId_2': ch_2,
        'ChannelId_ChannelId_3': ch_3,
        'ChannelId_ChannelId_5': ch_5,
    }
    
    return features


def calculate_credit_score(risk_prob):
    return round(850 - (risk_prob * 550), 2)


def get_risk_category(risk_prob):
    if risk_prob < 0.3:
        return "Low"
    elif risk_prob < 0.6:
        return "Medium"
    else:
        return "High"


def get_recommendation(risk_prob):
    if risk_prob < 0.3:
        return "Approve - Full loan amount with standard terms"
    elif risk_prob < 0.6:
        return "Approve with conditions - Reduced loan amount or higher interest"
    else:
        return "Review - Manual underwriting required or decline"


@app.on_event("startup")
async def startup():
    print("\n" + "=" * 50)
    print("CREDIT RISK API STARTING")
    print("=" * 50)
    load_model()
    print("=" * 50 + "\n")


@app.get("/health")
async def health():
    return {"status": "alive", "model_loaded": MODEL is not None}


@app.get("/")
async def root():
    return {"message": "Credit Risk Model API", "status": "running"}


@app.post("/predict", response_model=List[PredictionResponse])
async def predict(request: PredictionRequest):
    if MODEL is None:
        raise HTTPException(503, "Model not loaded")
    
    try:
        responses = []
        
        for transaction in request.transactions:
            # Create features for this transaction
            features = create_features(transaction)
            
            # Create DataFrame with correct column order
            X = pd.DataFrame([features])
            
            # Ensure correct column order
            X = X[FEATURE_NAMES]
            
            # Make prediction
            risk_prob = float(MODEL.predict_proba(X)[0, 1])
            
            credit_score = calculate_credit_score(risk_prob)
            risk_category = get_risk_category(risk_prob)
            recommendation = get_recommendation(risk_prob)
            
            responses.append(PredictionResponse(
                customer_id=transaction.CustomerId,
                risk_probability=round(risk_prob, 4),
                credit_score=credit_score,
                risk_category=risk_category,
                recommendation=recommendation
            ))
        
        return responses
        
    except Exception as e:
        raise HTTPException(400, detail=f"Error: {str(e)}")


@app.get("/model/info")
async def model_info():
    return {
        "model_type": str(type(MODEL).__name__) if MODEL else "Not loaded",
        "is_fitted": MODEL is not None,
        "features_expected": len(FEATURE_NAMES) if FEATURE_NAMES else 0,
        "feature_names": FEATURE_NAMES[:10] if FEATURE_NAMES else [],  # Show first 10
        "description": "Random Forest Classifier for Credit Risk"
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)