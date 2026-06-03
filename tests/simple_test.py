"""Simple test script - no pytest needed"""

import sys
import os

sys.path.insert(0, os.getcwd())

print("=" * 50)
print("RUNNING SIMPLE TESTS")
print("=" * 50)

# Test 1: Check imports
print("\n1. Testing imports...")
try:
    import pandas as pd
    import numpy as np
    print("   ✅ Pandas and NumPy imported")
except Exception as e:
    print(f"   ❌ Failed: {e}")

# Test 2: Check data_processing module
print("\n2. Testing data_processing module...")
try:
    from src.data_processing import create_feature_pipeline
    print("   ✅ create_feature_pipeline imported")
except Exception as e:
    print(f"   ❌ Failed: {e}")

# Test 3: Test DataFrame creation
print("\n3. Testing DataFrame creation...")
try:
    df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})
    assert df.shape == (3, 2)
    print("   ✅ DataFrame works")
except Exception as e:
    print(f"   ❌ Failed: {e}")

# Test 4: Test time feature logic
print("\n4. Testing time feature extraction...")
try:
    from src.data_processing import TimeFeatureExtractor
    df = pd.DataFrame({'TransactionStartTime': ['2024-01-15 14:30:00']})
    extractor = TimeFeatureExtractor()
    result = extractor.transform(df)
    assert 'hour' in result.columns
    print("   ✅ Time features work")
except Exception as e:
    print(f"   ❌ Failed: {e}")

# Test 5: Test amount feature logic
print("\n5. Testing amount feature engineering...")
try:
    from src.data_processing import AmountFeatureEngineer
    df = pd.DataFrame({'Amount': [1000, -500]})
    engineer = AmountFeatureEngineer()
    result = engineer.transform(df)
    assert 'is_refund' in result.columns
    assert result['is_refund'].iloc[0] == 0
    assert result['is_refund'].iloc[1] == 1
    print("   ✅ Amount features work")
except Exception as e:
    print(f"   ❌ Failed: {e}")

print("\n" + "=" * 50)
print("TESTS COMPLETE")
print("=" * 50)