"""
Pydantic Models for Request/Response Validation

These models ensure data validation for the API endpoints.
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional
from datetime import datetime


class TransactionInput(BaseModel):
    """Individual transaction input"""
    TransactionId: str = Field(..., description="Unique transaction ID")
    CustomerId: str = Field(..., description="Customer identifier")
    Amount: float = Field(..., description="Transaction amount")
    Value: int = Field(..., description="Absolute value")
    ProductCategory: str = Field(..., description="Product category")
    ChannelId: str = Field(..., description="Channel ID")
    PricingStrategy: int = Field(..., description="Pricing strategy")
    TransactionStartTime: str = Field(..., description="Transaction timestamp")
    
    @validator('Amount')
    def amount_not_null(cls, v):
        if v is None:
            raise ValueError('Amount cannot be null')
        return v
    
    @validator('ProductCategory')
    def valid_category(cls, v):
        valid_categories = ['financial_services', 'airtime', 'utility_bill', 
                           'data_bundles', 'tv', 'ticket', 'movies', 'transport']
        if v not in valid_categories:
            raise ValueError(f'Invalid category: {v}')
        return v


class PredictionRequest(BaseModel):
    """Request body for prediction endpoint"""
    transactions: List[TransactionInput] = Field(..., min_items=1, max_items=100)
    
    class Config:
        schema_extra = {
            "example": {
                "transactions": [
                    {
                        "TransactionId": "TXN_001",
                        "CustomerId": "CUST_12345",
                        "Amount": 5000,
                        "Value": 5000,
                        "ProductCategory": "financial_services",
                        "ChannelId": "ChannelId_3",
                        "PricingStrategy": 2,
                        "TransactionStartTime": "2018-12-15 14:30:00"
                    }
                ]
            }
        }


class PredictionResponse(BaseModel):
    """Response body for prediction endpoint"""
    customer_id: str
    risk_probability: float = Field(..., ge=0, le=1)
    credit_score: float = Field(..., ge=300, le=850)
    risk_category: str
    recommendation: str
    
    class Config:
        schema_extra = {
            "example": {
                "customer_id": "CUST_12345",
                "risk_probability": 0.234,
                "credit_score": 721,
                "risk_category": "Low",
                "recommendation": "Approve - Full loan amount with standard terms"
            }
        }