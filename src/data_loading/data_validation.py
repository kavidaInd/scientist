import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
import logging

from ..error_handling.exceptions import DataValidationError

logger = logging.getLogger(__name__)


class DataValidator:
    """Comprehensive data validation and quality assessment."""

    def __init__(self):
        self.quality_metrics = {}

    def validate_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform comprehensive data validation.

        Args:
            df: DataFrame to validate

        Returns:
            Dictionary with validation results
        """
        if df is None or df.empty:
            raise DataValidationError("DataFrame is None or empty")

        validation_results = {
            'basic_info': self._get_basic_info(df),
            'data_types': self._analyze_data_types(df),
            'quality_issues': self._find_quality_issues(df),
            'statistical_summary': self._get_statistical_summary(df)
        }

        return validation_results

    def _get_basic_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get basic dataset information."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        bool_cols = df.select_dtypes(include=['bool']).columns
        datetime_cols = df.select_dtypes(include=['datetime64']).columns

        # Memory usage
        numeric_memory = df[numeric_cols].memory_usage(deep=True).sum() / 1024 ** 2
        categorical_memory = df[categorical_cols].memory_usage(deep=True).sum() / 1024 ** 2
        total_memory = df.memory_usage(deep=True).sum() / 1024 ** 2

        return {
            'shape': df.shape,
            'total_memory_mb': total_memory,
            'column_types': {
                'numeric': len(numeric_cols),
                'categorical': len(categorical_cols),
                'boolean': len(bool_cols),
                'datetime': len(datetime_cols)
            },
            'memory_by_type': {
                'numeric_mb': numeric_memory,
                'categorical_mb': categorical_memory
            }
        }

    def _analyze_data_types(self, df: pd.DataFrame) -> Dict[str, List]:
        """Analyze data types and suggest optimizations."""
        type_suggestions = {}

        for col in df.columns:
            dtype = df[col].dtype
            unique_count = df[col].nunique()
            total_count = len(df[col])

            suggestions = []

            # Numeric column optimizations
            if pd.api.types.is_numeric_dtype(dtype):
                col_min = df[col].min()
                col_max = df[col].max()

                if pd.api.types.is_integer_dtype(dtype):
                    if col_min >= 0:
                        if col_max < 255:
                            suggestions.append("Convert to uint8")
                        elif col_max < 65535:
                            suggestions.append("Convert to uint16")
                    else:
                        if col_min > -128 and col_max < 127:
                            suggestions.append("Convert to int8")

            # Categorical optimization
            elif pd.api.types.is_object_dtype(dtype):
                if unique_count / total_count < 0.5:
                    suggestions.append("Convert to category")

            if suggestions:
                type_suggestions[col] = {
                    'current_dtype': str(dtype),
                    'unique_values': unique_count,
                    'suggestions': suggestions
                }

        return type_suggestions

    def _find_quality_issues(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Identify data quality issues."""
        issues = {
            'missing_values': self._analyze_missing_values(df),
            'duplicates': self._analyze_duplicates(df),
            'constant_columns': self._find_constant_columns(df),
            'outliers': self._detect_outliers(df),
            'inconsistencies': self._find_inconsistencies(df)
        }

        return issues

    def _analyze_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing values pattern."""
        missing_total = df.isnull().sum().sum()
        missing_percent = (missing_total / (df.shape[0] * df.shape[1])) * 100

        # Columns with high missingness
        high_missing_cols = [
            col for col in df.columns
            if df[col].isnull().sum() / len(df) > 0.5
        ]

        return {
            'total_missing': missing_total,
            'percent_missing': missing_percent,
            'high_missing_columns': high_missing_cols,
            'missing_by_column': df.isnull().sum().to_dict()
        }

    def _analyze_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze duplicate rows."""
        duplicate_rows = df.duplicated().sum()
        duplicate_percent = (duplicate_rows / len(df)) * 100

        return {
            'duplicate_rows': duplicate_rows,
            'duplicate_percent': duplicate_percent
        }

    def _find_constant_columns(self, df: pd.DataFrame) -> List[str]:
        """Find columns with constant values."""
        return [col for col in df.columns if df[col].nunique() == 1]

    def _detect_outliers(self, df: pd.DataFrame) -> Dict[str, List]:
        """Detect outliers in numeric columns using IQR method."""
        outliers = {}

        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_count = outlier_mask.sum()

            if outlier_count > 0:
                outliers[col] = {
                    'count': outlier_count,
                    'percent': (outlier_count / len(df)) * 100,
                    'bounds': {'lower': lower_bound, 'upper': upper_bound}
                }

        return outliers

    def _find_inconsistencies(self, df: pd.DataFrame) -> Dict[str, List]:
        """Find data inconsistencies."""
        inconsistencies = {}

        # Check for mixed data types in object columns
        for col in df.select_dtypes(include=['object']).columns:
            type_counts = df[col].apply(type).value_counts()
            if len(type_counts) > 1:
                inconsistencies[col] = {
                    'issue': 'mixed_data_types',
                    'type_counts': type_counts.to_dict()
                }

        return inconsistencies

    def _get_statistical_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate statistical summary for numeric columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) == 0:
            return {}

        stats_df = df[numeric_cols].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])

        # Additional statistics
        additional_stats = {}
        for col in numeric_cols:
            additional_stats[col] = {
                'skewness': df[col].skew(),
                'kurtosis': df[col].kurtosis(),
                'variance': df[col].var(),
                'coefficient_of_variation': df[col].std() / df[col].mean() if df[col].mean() != 0 else float('inf')
            }

        return {
            'descriptive_stats': stats_df.to_dict(),
            'additional_stats': additional_stats
        }

    def get_quality_report(self, df: pd.DataFrame) -> str:
        """Generate comprehensive quality report."""
        validation = self.validate_dataframe(df)

        report = []
        report.append("DATA QUALITY REPORT")
        report.append("=" * 50)

        # Basic info
        basic_info = validation['basic_info']
        report.append(f"Dataset: {basic_info['shape'][0]:,} rows × {basic_info['shape'][1]:,} columns")
        report.append(f"Memory: {basic_info['total_memory_mb']:.2f} MB")

        # Quality issues
        issues = validation['quality_issues']
        missing_info = issues['missing_values']

        report.append(
            f"\nMISSING VALUES: {missing_info['total_missing']:,} total ({missing_info['percent_missing']:.1f}%)")

        if missing_info['high_missing_columns']:
            report.append("Columns with >50% missing values:")
            for col in missing_info['high_missing_columns'][:5]:
                missing_pct = (missing_info['missing_by_column'][col] / len(df)) * 100
                report.append(f"  - {col}: {missing_pct:.1f}%")

        # Duplicates
        dup_info = issues['duplicates']
        report.append(f"\nDUPLICATES: {dup_info['duplicate_rows']:,} rows ({dup_info['duplicate_percent']:.1f}%)")

        # Constant columns
        constant_cols = issues['constant_columns']
        if constant_cols:
            report.append(f"\nCONSTANT COLUMNS: {len(constant_cols)}")
            for col in constant_cols[:3]:
                report.append(f"  - {col}")

        return "\n".join(report)