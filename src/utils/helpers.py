import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Union, Callable
from pathlib import Path
import inspect
import functools
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class DataHelpers:
    """Helper functions for data manipulation and validation."""

    @staticmethod
    def detect_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Detect and categorize column types.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary with column categories
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        bool_cols = df.select_dtypes(include=['bool']).columns.tolist()

        # Detect potential datetime columns from object columns
        potential_datetime = []
        for col in categorical_cols:
            try:
                # Sample some values to check if they can be parsed as dates
                sample = df[col].dropna().head(100)
                if len(sample) > 0:
                    pd.to_datetime(sample, errors='raise')
                    potential_datetime.append(col)
            except:
                continue

        return {
            'numeric': numeric_cols,
            'categorical': categorical_cols,
            'datetime': datetime_cols,
            'boolean': bool_cols,
            'potential_datetime': potential_datetime
        }

    @staticmethod
    def optimize_dataframe_memory(df: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize DataFrame memory usage by downcasting numeric types.

        Args:
            df: Input DataFrame

        Returns:
            Memory-optimized DataFrame
        """
        df_optimized = df.copy()
        initial_memory = df_optimized.memory_usage(deep=True).sum() / 1024 ** 2

        # Optimize numeric columns
        for col in df_optimized.select_dtypes(include=[np.number]).columns:
            col_min = df_optimized[col].min()
            col_max = df_optimized[col].max()

            # Downcast integers
            if pd.api.types.is_integer_dtype(df_optimized[col]):
                if col_min >= 0:
                    if col_max < 255:
                        df_optimized[col] = df_optimized[col].astype(np.uint8)
                    elif col_max < 65535:
                        df_optimized[col] = df_optimized[col].astype(np.uint16)
                    elif col_max < 4294967295:
                        df_optimized[col] = df_optimized[col].astype(np.uint32)
                else:
                    if col_min > -128 and col_max < 127:
                        df_optimized[col] = df_optimized[col].astype(np.int8)
                    elif col_min > -32768 and col_max < 32767:
                        df_optimized[col] = df_optimized[col].astype(np.int16)
                    elif col_min > -2147483648 and col_max < 2147483647:
                        df_optimized[col] = df_optimized[col].astype(np.int32)

            # Downcast floats
            elif pd.api.types.is_float_dtype(df_optimized[col]):
                df_optimized[col] = pd.to_numeric(df_optimized[col], downcast='float')

        # Optimize categorical columns
        for col in df_optimized.select_dtypes(include=['object']).columns:
            num_unique = df_optimized[col].nunique()
            num_total = len(df_optimized[col])

            if num_unique / num_total < 0.5:  # Convert if cardinality < 50%
                df_optimized[col] = df_optimized[col].astype('category')

        final_memory = df_optimized.memory_usage(deep=True).sum() / 1024 ** 2
        savings = initial_memory - final_memory

        if initial_memory > 0:
            logger.info(
                f"Memory optimization: {savings:.2f} MB saved ({savings / initial_memory * 100:.1f}% reduction)")

        return df_optimized

    @staticmethod
    def safe_numeric_conversion(series: pd.Series) -> pd.Series:
        """
        Safely convert series to numeric, handling errors gracefully.

        Args:
            series: Input series

        Returns:
            Numeric series with problematic values as NaN
        """
        original_dtype = series.dtype

        if pd.api.types.is_numeric_dtype(series):
            return series

        # Try direct conversion
        numeric_series = pd.to_numeric(series, errors='coerce')

        # Check conversion success rate
        conversion_rate = numeric_series.notna().sum() / len(numeric_series)

        if conversion_rate < 0.8:  # Low conversion rate
            logger.warning(f"Low numeric conversion rate: {conversion_rate:.1%}")

        return numeric_series

    @staticmethod
    def remove_highly_correlated_features(
            df: pd.DataFrame,
            threshold: float = 0.95
    ) -> pd.DataFrame:
        """
        Remove highly correlated features from DataFrame.

        Args:
            df: Input DataFrame
            threshold: Correlation threshold for removal

        Returns:
            DataFrame with highly correlated features removed
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) < 2:
            return df

        # Calculate correlation matrix
        corr_matrix = df[numeric_cols].corr().abs()

        # Create a mask for highly correlated features
        upper_tri = corr_matrix.where(
            np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        )

        # Find features with correlation greater than threshold
        to_drop = [
            column for column in upper_tri.columns
            if any(upper_tri[column] > threshold)
        ]

        if to_drop:
            logger.info(f"Removing {len(to_drop)} highly correlated features: {to_drop}")
            return df.drop(columns=to_drop)

        return df


class PerformanceHelpers:
    """Helper functions for performance monitoring and optimization."""

    @staticmethod
    def time_function(func: Callable) -> Callable:
        """
        Decorator to time function execution.

        Args:
            func: Function to time

        Returns:
            Wrapped function with timing
        """

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = datetime.now()
            result = func(*args, **kwargs)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            logger.debug(f"Function {func.__name__} executed in {duration:.3f} seconds")
            return result

        return wrapper

    @staticmethod
    def memory_usage_summary(df: pd.DataFrame) -> Dict[str, float]:
        """
        Get detailed memory usage summary for DataFrame.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary with memory usage details
        """
        memory_by_dtype = {}
        total_memory = df.memory_usage(deep=True).sum() / 1024 ** 2

        for dtype in ['float', 'int', 'object', 'category', 'datetime']:
            subset = df.select_dtypes(include=[dtype])
            if not subset.empty:
                memory_by_dtype[dtype] = subset.memory_usage(deep=True).sum() / 1024 ** 2

        return {
            'total_mb': total_memory,
            'by_dtype': memory_by_dtype,
            'optimization_possible': total_memory > 10  # Flag if optimization might be beneficial
        }


class ValidationHelpers:
    """Helper functions for data validation and sanity checks."""

    @staticmethod
    def validate_dataframe_structure(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate DataFrame structure and data quality.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'is_valid': True,
            'issues': [],
            'warnings': []
        }

        # Check for empty DataFrame
        if df.empty:
            validation_results['is_valid'] = False
            validation_results['issues'].append("DataFrame is empty")
            return validation_results

        # Check for duplicate column names
        if len(df.columns) != len(set(df.columns)):
            validation_results['warnings'].append("Duplicate column names detected")

        # Check for constant columns
        constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
        if constant_cols:
            validation_results['warnings'].append(f"Constant columns: {constant_cols}")

        # Check for high percentage of missing values
        high_missing_cols = [
            col for col in df.columns
            if df[col].isnull().sum() / len(df) > 0.8
        ]
        if high_missing_cols:
            validation_results['warnings'].append(f"Columns with >80% missing values: {high_missing_cols}")

        # Check for mixed data types in object columns
        for col in df.select_dtypes(include=['object']).columns:
            type_counts = df[col].apply(type).value_counts()
            if len(type_counts) > 1:
                validation_results['warnings'].append(f"Mixed data types in column '{col}'")

        return validation_results

    @staticmethod
    def check_analysis_assumptions(
            df: pd.DataFrame,
            analysis_type: str,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Check assumptions for specific analysis types.

        Args:
            df: Input DataFrame
            analysis_type: Type of analysis
            **kwargs: Analysis-specific parameters

        Returns:
            Dictionary with assumption check results
        """
        checks = {
            'assumptions_met': True,
            'violations': [],
            'recommendations': []
        }

        if analysis_type == 'linear_regression':
            # Check for multicollinearity
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr().abs()
                high_corr_pairs = []

                for i in range(len(corr_matrix.columns)):
                    for j in range(i + 1, len(corr_matrix.columns)):
                        if corr_matrix.iloc[i, j] > 0.8:
                            high_corr_pairs.append((
                                corr_matrix.columns[i],
                                corr_matrix.columns[j],
                                corr_matrix.iloc[i, j]
                            ))

                if high_corr_pairs:
                    checks['violations'].append("High multicollinearity detected")
                    checks['recommendations'].append("Consider removing correlated features or using regularization")

            # Check for sufficient sample size
            if len(df) < 30:
                checks['violations'].append("Small sample size for reliable regression")
                checks['recommendations'].append("Consider collecting more data or using Bayesian methods")

        elif analysis_type == 'clustering':
            # Check for sufficient data points
            if len(df) < 10:
                checks['assumptions_met'] = False
                checks['violations'].append("Insufficient data points for clustering")

            # Check for numeric data
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                checks['assumptions_met'] = False
                checks['violations'].append("No numeric columns available for clustering")

        elif analysis_type == 'time_series':
            # Check for datetime index
            if not pd.api.types.is_datetime64_any_dtype(df.index):
                checks['violations'].append("Index is not datetime")
                checks['recommendations'].append("Set a datetime column as index")

            # Check for regular frequency
            if hasattr(df.index, 'freq') and df.index.freq is None:
                checks['violations'].append("Time series may have irregular frequency")
                checks['recommendations'].append("Consider resampling to regular frequency")

        return checks