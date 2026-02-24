"""
Tests for LabelBinarizer unsigned integer dtype handling fix.

This addresses issue #33390 where RidgeClassifier produces incorrect
outputs when y has unsigned integer dtype due to LabelBinarizer overflow.
"""
import numpy as np
import pytest

from sklearn.preprocessing import LabelBinarizer


class TestLabelBinarizerUnsignedFix:
    """Test LabelBinarizer handling of unsigned integer dtypes with negative labels."""

    def test_unsigned_int_with_negative_labels(self):
        """Test that unsigned int dtypes don't cause overflow with negative labels."""
        # Setup data with binary labels
        y = np.array([0, 1, 0, 1, 0])
        
        # Test all unsigned integer types
        unsigned_dtypes = [np.uint64, np.uint32, np.uint16, np.uint8]
        
        for dtype in unsigned_dtypes:
            y_uint = y.astype(dtype)
            
            # Create LabelBinarizer with negative label (default is -1)
            binarizer = LabelBinarizer(neg_label=-1, pos_label=1)
            
            # This should not produce overflow values
            Y_transformed = binarizer.fit_transform(y_uint)
            
            # Check that all values are reasonable (between -1 and 1)
            assert np.all(Y_transformed >= -1), f"Found values < -1 for {dtype.__name__}"
            assert np.all(Y_transformed <= 1), f"Found values > 1 for {dtype.__name__}"
            
            # Check that negative class is properly encoded as -1
            negative_positions = Y_transformed[y_uint == 0]
            assert np.all(negative_positions == -1), f"Negative class not -1 for {dtype.__name__}"
            
            # Check that positive class is properly encoded as 1  
            positive_positions = Y_transformed[y_uint == 1]
            assert np.all(positive_positions == 1), f"Positive class not 1 for {dtype.__name__}"

    def test_unsigned_int_multiclass_with_negative_labels(self):
        """Test multiclass case with unsigned integers and negative labels."""
        y = np.array([0, 1, 2, 0, 1, 2])
        
        for dtype in [np.uint64, np.uint32, np.uint16]:
            y_uint = y.astype(dtype)
            
            binarizer = LabelBinarizer(neg_label=-1, pos_label=1)
            Y_transformed = binarizer.fit_transform(y_uint)
            
            # Should be shape (6, 3) for 3 classes
            assert Y_transformed.shape == (6, 3)
            
            # All values should be -1 or 1
            unique_vals = np.unique(Y_transformed)
            assert len(unique_vals) <= 2, f"Too many unique values for {dtype.__name__}"
            assert -1 in unique_vals, f"Missing -1 for {dtype.__name__}"
            assert 1 in unique_vals, f"Missing 1 for {dtype.__name__}"
            
            # No overflow values
            assert np.all(Y_transformed >= -1), f"Found values < -1 for {dtype.__name__}"
            assert np.all(Y_transformed <= 1), f"Found values > 1 for {dtype.__name__}"

    def test_signed_int_unchanged(self):
        """Test that signed integer dtypes are handled as before."""
        y = np.array([0, 1, 0, 1], dtype=np.int32)
        
        binarizer = LabelBinarizer(neg_label=-1, pos_label=1)
        Y_transformed = binarizer.fit_transform(y)
        
        # Should still work correctly
        assert np.all((Y_transformed == -1) | (Y_transformed == 1))
        assert Y_transformed.dtype == np.int32

    def test_positive_neg_label_with_unsigned(self):
        """Test that unsigned dtypes work fine when neg_label is non-negative."""
        y = np.array([0, 1, 0, 1], dtype=np.uint32)
        
        # Use positive neg_label - should work fine with unsigned dtype
        binarizer = LabelBinarizer(neg_label=0, pos_label=1)
        Y_transformed = binarizer.fit_transform(y)
        
        # Should preserve original unsigned dtype since no negative values
        expected_vals = np.array([[0], [1], [0], [1]])
        assert np.array_equal(Y_transformed, expected_vals)

    def test_comparison_signed_vs_unsigned_results(self):
        """Test that results are equivalent between signed and unsigned inputs."""
        y = np.array([0, 1, 0, 1, 0])
        
        # Signed version
        binarizer_signed = LabelBinarizer(neg_label=-1, pos_label=1)
        Y_signed = binarizer_signed.fit_transform(y.astype(np.int64))
        
        # Unsigned version (should now work correctly)
        binarizer_unsigned = LabelBinarizer(neg_label=-1, pos_label=1)
        Y_unsigned = binarizer_unsigned.fit_transform(y.astype(np.uint64))
        
        # Results should be equivalent (ignoring dtype differences)
        assert np.array_equal(Y_signed, Y_unsigned), "Signed and unsigned results differ"
        
        # Both should have only -1 and 1 values
        for Y in [Y_signed, Y_unsigned]:
            unique_vals = np.unique(Y)
            assert len(unique_vals) == 2
            assert -1 in unique_vals
            assert 1 in unique_vals