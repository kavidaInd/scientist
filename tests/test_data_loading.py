import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from src.data_loading.file_handlers import DataFileHandler
from src.data_loading.data_validation import DataValidator
from src.error_handling.exceptions import DataLoadingError, DataValidationError


class TestDataFileHandler:
    """Test data file loading functionality."""

    def setup_method(self):
        self.handler = DataFileHandler()
        self.validator = DataValidator()

    def test_load_csv_basic(self):
        """Test basic CSV loading."""
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            # Create test CSV
            csv_content = """col1,col2,col3
1,2.5,text1
2,3.7,text2
3,4.1,text3"""
            f.write(csv_content.encode('utf-8'))
            f.flush()

            df = self.handler.load_file(f.name)
            assert df.shape == (3, 3)
            assert list(df.columns) == ['col1', 'col2', 'col3']

    def test_load_csv_with_missing(self):
        """Test CSV loading with missing values."""
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            csv_content = """col1,col2,col3
1,2.5,text1
,3.7,text2
3,,text3"""
            f.write(csv_content.encode('utf-8'))
            f.flush()

            df = self.handler.load_file(f.name)
            assert df.shape == (3, 3)
            assert df['col1'].isnull().sum() == 1
            assert df['col2'].isnull().sum() == 1

    def test_file_not_found(self):
        """Test handling of non-existent file."""
        with pytest.raises(DataLoadingError):
            self.handler.load_file('nonexistent_file.csv')

    def test_unsupported_format(self):
        """Test handling of unsupported file format."""
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            f.write(b"test data")
            f.flush()

            with pytest.raises(DataLoadingError):
                self.handler.load_file(f.name)


class TestDataValidator:
    """Test data validation functionality."""

    def setup_method(self):
        self.validator = DataValidator()

    def test_validate_dataframe_basic(self):
        """Test basic DataFrame validation."""
        df = pd.DataFrame({
            'numeric': [1, 2, 3, 4, 5],
            'categorical': ['A', 'B', 'A', 'C', 'B'],
            'with_missing': [1, 2, np.nan, 4, 5]
        })

        results = self.validator.validate_dataframe(df)

        assert 'basic_info' in results
        assert 'quality_issues' in results
        assert results['basic_info']['shape'] == (5, 3)

    def test_empty_dataframe(self):
        """Test validation of empty DataFrame."""
        df = pd.DataFrame()

        with pytest.raises(DataValidationError):
            self.validator.validate_dataframe(df)

    def test_quality_report(self):
        """Test quality report generation."""
        df = pd.DataFrame({
            'col1': [1, 2, 3, 4, 5],
            'col2': [1, 1, 1, 1, 1],  # Constant column
            'col3': [1, 2, np.nan, np.nan, 5]  # Missing values
        })

        report = self.validator.get_quality_report(df)
        assert isinstance(report, str)
        assert "DATA QUALITY REPORT" in report