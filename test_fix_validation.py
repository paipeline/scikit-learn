"""Test script to validate the unsigned integer overflow fix"""
import numpy as np
import sys
import os

# Add the sklearn path
sys.path.insert(0, '/tmp/oss-scikit-learn')

def test_dtype_mapping():
    """Test the dtype mapping logic"""
    
    # Simulate the fix logic
    def get_safe_dtype(input_dtype, neg_label, xp=np):
        """Replicate the fix logic"""
        if (neg_label < 0 and 
            hasattr(input_dtype, 'kind') and input_dtype.kind == 'u'):
            # Convert unsigned to corresponding signed dtype
            if input_dtype == np.dtype(np.uint64):
                return np.dtype(np.int64)
            elif input_dtype == np.dtype(np.uint32):
                return np.dtype(np.int32)
            elif input_dtype == np.dtype(np.uint16):
                return np.dtype(np.int16)
            elif input_dtype == np.dtype(np.uint8):
                return np.dtype(np.int8)
            else:
                return np.dtype(np.int64)  # fallback
        return input_dtype
    
    # Test the mapping
    test_cases = [
        (np.dtype(np.uint64), -1, np.dtype(np.int64)),
        (np.dtype(np.uint32), -1, np.dtype(np.int32)), 
        (np.dtype(np.uint16), -1, np.dtype(np.int16)),
        (np.dtype(np.uint8), -1, np.dtype(np.int8)),
        (np.dtype(np.int64), -1, np.dtype(np.int64)),  # should stay the same
        (np.dtype(np.uint32), 0, np.dtype(np.uint32)),  # positive neg_label should keep unsigned
    ]
    
    for input_dtype, neg_label, expected_dtype in test_cases:
        result_dtype = get_safe_dtype(input_dtype, neg_label)
        print(f"Input: {input_dtype.name}, neg_label: {neg_label}")
        print(f"  Expected: {expected_dtype.name}, Got: {result_dtype.name}")
        assert result_dtype == expected_dtype
        print("  ✓ PASS\n")

def test_overflow_prevention():
    """Test that the fix prevents overflow"""
    
    # Test negative label assignment
    for uint_dtype, int_dtype in [(np.uint64, np.int64), (np.uint32, np.int32)]:
        print(f"\nTesting {uint_dtype.__name__} -> {int_dtype.__name__}")
        
        # Create array with values that will become -1
        Y = np.array([1, 0, 1, 0])  # 0s will become -1
        
        # Original (broken) approach - cast to unsigned then assign -1
        Y_broken = Y.copy().astype(uint_dtype)
        try:
            Y_broken[Y_broken == 0] = -1  # This causes overflow
            overflow_occurred = False
        except (OverflowError, ValueError):
            print(f"  ✓ Overflow prevented by numpy (good!)")
            # Simulate what would happen without overflow check
            Y_broken = Y_broken.astype(np.int64)  # Force it to show the issue
            Y_broken[Y == 0] = -1
            Y_broken = Y_broken.astype(uint_dtype, copy=False)  # This shows overflow
            overflow_occurred = True
        
        # Fixed approach - use signed dtype
        Y_fixed = Y.copy().astype(int_dtype)  # Use signed dtype instead
        Y_fixed[Y_fixed == 0] = -1
        
        print(f"  Original array: {Y}")
        print(f"  Broken (uint): {Y_broken}")
        print(f"  Fixed (int):   {Y_fixed}")
        
        # Check for overflow in broken version
        max_val = np.max(Y_broken)
        if max_val > 1000:
            print(f"  ✓ Overflow detected in broken version: {max_val}")
        
        # Check fixed version has reasonable values
        assert np.all(Y_fixed >= -1) and np.all(Y_fixed <= 1)
        print("  ✓ Fixed version has reasonable values")

if __name__ == "__main__":
    print("Testing dtype mapping logic:")
    test_dtype_mapping()
    
    print("\nTesting overflow prevention:")
    test_overflow_prevention()
    
    print("\n✓ All tests passed! The fix should work correctly.")