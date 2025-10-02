import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union
from enum import Enum
import logging

from ..error_handling.exceptions import DataValidationError
from ..utils.logging import PerformanceLogger

logger = logging.getLogger(__name__)


class MissingValueStrategy(Enum):
    DROP = "drop"
    MEAN = "mean"
    MEDIAN = "median"
    MODE = "mode"
    FORWARD_FILL = "forward_fill"
    BACKWARD_FILL = "backward_fill"
    INTERPOLATE = "interpolate"
    CUSTOM = "custom"


class DataCleaner:
    """Comprehensive data cleaning and preprocessing."""

    def __init__(self):
        self.cleaning_history = []

    def handle_missing_values(
            self,
            df: pd.DataFrame,
            strategy: MissingValueStrategy,
            columns: Optional[List[str]] = None,
            custom_value: Optional[Any] = None
    ) -> pd.DataFrame:
        """
        Handle missing values using specified strategy.

        Args:
            df: Input DataFrame
            strategy: Strategy for handling missing values
            columns: Specific columns to process (None for all)
            custom_value: Custom value for CUSTOM strategy

        Returns:
            Cleaned DataFrame
        """
        df_clean = df.copy()

        if columns is None:
            columns = df_clean.columns.tolist()

        with PerformanceLogger("missing value handling", logger):
            total_missing_before = df_clean[columns].isnull().sum().sum()

            for col in columns:
                if col not in df_clean.columns:
                    logger.warning(f"Column '{col}' not found, skipping")
                    continue

                missing_count = df_clean[col].isnull().sum()
                if missing_count == 0:
                    continue

                if strategy == MissingValueStrategy.DROP:
                    df_clean = df_clean.dropna(subset=[col])

                elif strategy == MissingValueStrategy.MEAN:
                    if pd.api.types.is_numeric_dtype(df_clean[col]):
                        df_clean[col] = df_clean[col].fillna(df_clean[col].mean())

                elif strategy == MissingValueStrategy.MEDIAN:
                    if pd.api.types.is_numeric_dtype(df_clean[col]):
                        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

                elif strategy == MissingValueStrategy.MODE:
                    mode_val = df_clean[col].mode()
                    if not mode_val.empty:
                        df_clean[col] = df_clean[col].fillna(mode_val.iloc[0])
                    elif custom_value is not None:
                        df_clean[col] = df_clean[col].fillna(custom_value)

                elif strategy == MissingValueStrategy.FORWARD_FILL:
                    df_clean[col] = df_clean[col].fillna(method='ffill')

                elif strategy == MissingValueStrategy.BACKWARD_FILL:
                    df_clean[col] = df_clean[col].fillna(method='bfill')

                elif strategy == MissingValueStrategy.INTERPOLATE:
                    if pd.api.types.is_numeric_dtype(df_clean[col]):
                        df_clean[col] = df_clean[col].interpolate()

                elif strategy == MissingValueStrategy.CUSTOM:
                    if custom_value is not None:
                        df_clean[col] = df_clean[col].fillna(custom_value)

                logger.info(f"Processed {col}: {missing_count} missing values")

            total_missing_after = df_clean[columns].isnull().sum().sum()
            logger.info(
                f"Missing values reduced from {total_missing_before} to {total_missing_after}"
            )

            # Log operation
            self.cleaning_history.append({
                'operation': 'handle_missing_values',
                'strategy': strategy.value,
                'columns': columns,
                'custom_value': custom_value,
                'missing_before': total_missing_before,
                'missing_after': total_missing_after
            })

        return df_clean

    def remove_duplicates(
            self,
            df: pd.DataFrame,
            subset: Optional[List[str]] = None,
            keep: str = 'first'
    ) -> pd.DataFrame:
        """
        Remove duplicate rows.

        Args:
            df: Input DataFrame
            subset: Columns to consider for duplication
            keep: Which duplicates to keep ('first', 'last', False)

        Returns:
            DataFrame with duplicates removed
        """
        initial_count = len(df)
        df_clean = df.drop_duplicates(subset=subset, keep=keep)
        final_count = len(df_clean)
        removed = initial_count - final_count

        logger.info(f"Removed {removed} duplicate rows")

        self.cleaning_history.append({
            'operation': 'remove_duplicates',
            'subset': subset,
            'keep': keep,
            'initial_count': initial_count,
            'final_count': final_count,
            'removed': removed
        })

        return df_clean

    def convert_data_types(
            self,
            df: pd.DataFrame,
            column_type_mapping: Dict[str, str]
    ) -> pd.DataFrame:
        """
        Convert columns to specified data types.

        Args:
            df: Input DataFrame
            column_type_mapping: Dictionary of {column: target_type}

        Returns:
            DataFrame with converted types
        """
        df_converted = df.copy()

        for column, target_type in column_type_mapping.items():
            if column not in df_converted.columns:
                logger.warning(f"Column '{column}' not found, skipping")
                continue

            original_dtype = str(df_converted[column].dtype)

            try:
                if target_type.lower() == 'numeric':
                    df_converted[column] = pd.to_numeric(
                        df_converted[column], errors='coerce'
                    )

                elif target_type.lower() == 'datetime':
                    df_converted[column] = pd.to_datetime(
                        df_converted[column], errors='coerce'
                    )

                elif target_type.lower() == 'category':
                    df_converted[column] = df_converted[column].astype('category')

                elif target_type.lower() == 'string':
                    df_converted[column] = df_converted[column].astype(str)

                new_dtype = str(df_converted[column].dtype)
                logger.info(
                    f"Converted {column} from {original_dtype} to {new_dtype}"
                )

            except Exception as e:
                logger.error(f"Failed to convert {column} to {target_type}: {str(e)}")
                raise DataValidationError(
                    f"Type conversion failed for column '{column}': {str(e)}"
                )

        return df_converted

    def remove_constant_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove columns with constant values.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with constant columns removed
        """
        constant_cols = [
            col for col in df.columns
            if df[col].nunique() <= 1
        ]

        if constant_cols:
            logger.info(f"Removing constant columns: {constant_cols}")
            df_clean = df.drop(columns=constant_cols)

            self.cleaning_history.append({
                'operation': 'remove_constant_columns',
                'removed_columns': constant_cols
            })

            return df_clean

        return df.copy()

    def standardize_text_columns(
            self,
            df: pd.DataFrame,
            columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Standardize text columns (trim, lower case, etc.).

        Args:
            df: Input DataFrame
            columns: Columns to standardize (None for all object columns)

        Returns:
            DataFrame with standardized text
        """
        df_clean = df.copy()

        if columns is None:
            columns = df_clean.select_dtypes(include=['object']).columns.tolist()

        for col in columns:
            if col in df_clean.columns and pd.api.types.is_object_dtype(df_clean[col]):
                # Trim whitespace
                df_clean[col] = df_clean[col].str.strip()
                # Convert to lowercase
                df_clean[col] = df_clean[col].str.lower()
                # Replace multiple spaces with single space
                df_clean[col] = df_clean[col].str.replace(r'\s+', ' ', regex=True)

        return df_clean

    def get_cleaning_summary(self) -> Dict[str, Any]:
        """Get summary of all cleaning operations performed."""
        return {
            'total_operations': len(self.cleaning_history),
            'operations': self.cleaning_history
        }