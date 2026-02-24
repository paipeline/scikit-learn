"""Test script to reproduce RidgeClassifier unsigned integer bug #33390"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import RidgeClassifier

def test_ridge_unsigned_bug():
    """Reproduce the RidgeClassifier unsigned int bug"""
    X, y = make_classification(10, 5, random_state=42)
    
    # Test with different dtypes
    print("Testing RidgeClassifier with different y dtypes:")
    
    # Signed integers should work fine
    ridge_int64 = RidgeClassifier().fit(X, y.astype(np.int64))
    pred_int64 = ridge_int64.decision_function(X)
    print(f"Int64: {pred_int64}")
    
    # Unsigned integers cause overflow
    try:
        ridge_uint64 = RidgeClassifier().fit(X, y.astype(np.uint64))
        pred_uint64 = ridge_uint64.decision_function(X)
        print(f"UInt64: {pred_uint64}")
        
        # Check if values are reasonable (not massive)
        max_val = np.max(np.abs(pred_uint64))
        max_int64_val = np.max(np.abs(pred_int64))
        ratio = max_val / max_int64_val
        
        if ratio > 1000:
            print(f"BUG DETECTED: UInt64 values are {ratio:.1e}x larger than expected!")
            return False
        else:
            print("UInt64 values appear normal")
            return True
            
    except Exception as e:
        print(f"UInt64 raised exception: {e}")
        # An exception is also acceptable if we decide to disallow unsigned types
        return True

if __name__ == "__main__":
    success = test_ridge_unsigned_bug()
    if success:
        print("Test passed!")
    else:
        print("Test failed - bug exists!")