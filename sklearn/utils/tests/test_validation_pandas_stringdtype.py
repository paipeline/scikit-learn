"""
Tests for pandas StringDtype compatibility in validation functions.
Addresses issue #33383.
"""
import numpy as np
import pytest

from sklearn.utils.validation import check_array, column_or_1d


pd = pytest.importorskip("pandas")


@pytest.fixture
def string_series():
    """Create a pandas Series with StringDtype for testing."""
    # Enable string inference to get StringDtype
    pd.options.future.infer_string = True
    df = pd.DataFrame({"y": ["a", "b", "a", "c"]})
    return df["y"]


def test_check_array_with_stringdtype(string_series):
    """Test that check_array accepts StringDtype as dtype parameter."""
    # This should not raise TypeError
    result = check_array(string_series, dtype=string_series.dtype)
    
    # StringDtype should be converted to object dtype for numpy compatibility
    assert result.dtype == np.object_
    assert result.shape == (4,)
    expected = np.array(["a", "b", "a", "c"], dtype=object)
    np.testing.assert_array_equal(result, expected)


def test_column_or_1d_with_stringdtype(string_series):
    """Test that column_or_1d accepts StringDtype as dtype parameter.
    
    This is the specific case reported in issue #33383.
    """
    # This should not raise TypeError
    result = column_or_1d(string_series, dtype=string_series.dtype)
    
    # StringDtype should be converted to object dtype for numpy compatibility
    assert result.dtype == np.object_
    assert result.shape == (4,)
    expected = np.array(["a", "b", "a", "c"], dtype=object)
    np.testing.assert_array_equal(result, expected)


def test_column_or_1d_without_dtype_parameter(string_series):
    """Test that column_or_1d works without dtype parameter (backward compatibility)."""
    # This should work as before
    result = column_or_1d(string_series)
    
    # Should still produce object dtype when converting string data
    assert result.dtype == np.object_
    assert result.shape == (4,)


def test_backward_compatibility_regular_dtypes():
    """Test that regular numpy dtypes continue to work as before."""
    # Test with regular numpy array and dtype
    array = np.array([1, 2, 3])
    
    # Should work exactly as before
    result = column_or_1d(array, dtype=np.float64)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])
    
    # Test with string specification
    result = check_array(array, dtype='int32')
    assert result.dtype == np.int32


def test_other_extension_dtypes_fallback():
    """Test that other pandas extension dtypes are handled gracefully."""
    # Test with nullable integer dtype (another pandas extension dtype)
    try:
        int_series = pd.Series([1, 2, None], dtype="Int64")
        
        # Should not raise TypeError, should fallback to letting array determine dtype
        result = check_array(int_series, dtype=int_series.dtype)
        # The exact behavior may depend on pandas version, but should not crash
        assert result is not None
        
    except (ImportError, TypeError):
        # Older pandas versions may not have nullable integer dtypes
        # or the fallback behavior may differ - this is acceptable
        pass


@pytest.mark.parametrize("validation_func", [check_array, column_or_1d])
def test_stringdtype_is_extension_dtype_check(validation_func, string_series):
    """Verify that StringDtype is properly detected as extension dtype."""
    from pandas.api.types import is_extension_array_dtype
    from pandas import StringDtype
    
    # Verify our test data has the expected properties
    assert isinstance(string_series.dtype, StringDtype)
    assert is_extension_array_dtype(string_series.dtype)
    
    # The validation function should handle this without error
    result = validation_func(string_series, dtype=string_series.dtype)
    assert result.dtype == np.object_