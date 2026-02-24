"""Test script to reproduce LabelBinarizer unsigned integer bug directly"""
import numpy as np
import sys
import os

# Add the sklearn path to import the module directly
sys.path.insert(0, '/tmp/oss-scikit-learn')

# Simple test without full sklearn build
def test_unsigned_overflow():
    """Demonstrate the unsigned integer overflow issue"""
    
    # Create a simple binary array with -1 and 1
    Y = np.array([1, -1, 1, -1, 1])
    print(f"Original Y: {Y}")
    print(f"Y dtype: {Y.dtype}")
    
    # Try casting to unsigned types
    for dtype in [np.uint64, np.uint32, np.uint16]:
        Y_cast = Y.astype(dtype)
        print(f"Cast to {dtype.__name__}: {Y_cast}")
        print(f"  Max value: {Y_cast.max()}")
        print(f"  Values where -1 should be: {Y_cast[Y == -1]}")
        print()

if __name__ == "__main__":
    test_unsigned_overflow()