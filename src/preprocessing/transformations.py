import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union
from enum import Enum
import logging
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
import warnings

from ..error_handling.exceptions import DataValidationError
from ..utils.logging import PerformanceLogger

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class TransformationType(Enum):
    """Supported data transformation types."""
    LOG = "log"
    LOG1P = "log1p"
    SQRT = "sqrt"
    SQUARE = "square"
    RECIPROCAL = "reciprocal"
    STANDARD_SCALE = "standard_scale"
    MINMAX_SCALE = "minmax_scale"
    ROBUST_SCALE = "robust_scale"
    NORMALIZE = "normalize"
    BIN = "bin"
    POLYNOMIAL = "polynomial"


class DataTransformer:
    """Advanced data transformation and feature engineering."""

    def __init__(self):
        self.transformation_history = []
        self.fitted_scalers = {}

    def apply_transformation(
            self,
            df: pd.DataFrame,
            column: str,
            transformation: TransformationType,
            **kwargs
    ) -> pd.DataFrame:
        """
        Apply mathematical transformation to a column.

        Args:
            df: Input DataFrame
            column: Column to transform
            transformation: Type of transformation
            **kwargs: Additional transformation parameters

        Returns:
            Transformed DataFrame
        """
        df_transformed = df.copy()

        if column not in df_transformed.columns:
            raise DataValidationError(f"Column '{column}' not found")

        with PerformanceLogger(f"{transformation.value} transformation", logger):
            original_data = df_transformed[column].dropna()

            if transformation == TransformationType.LOG:
                if (original_data <= 0).any():
                    logger.warning("Non-positive values found. Using log1p transformation.")
                    df_transformed[column] = np.log1p(df_transformed[column])
                else:
                    df_transformed[column] = np.log(df_transformed[column])

            elif transformation == TransformationType.LOG1P:
                df_transformed[column] = np.log1p(df_transformed[column])

            elif transformation == TransformationType.SQRT:
                if (original_data < 0).any():
                    logger.warning("Negative values found. Using absolute values for sqrt.")
                    df_transformed[column] = np.sqrt(np.abs(df_transformed[column]))
                else:
                    df_transformed[column] = np.sqrt(df_transformed[column])

            elif transformation == TransformationType.SQUARE:
                df_transformed[column] = np.square(df_transformed[column])

            elif transformation == TransformationType.RECIPROCAL:
                if (original_data == 0).any():
                    logger.warning("Zero values found. Adding epsilon to avoid division by zero.")
                    epsilon = kwargs.get('epsilon', 1e-10)
                    df_transformed[column] = 1 / (df_transformed[column] + epsilon)
                else:
                    df_transformed[column] = 1 / df_transformed[column]

            elif transformation == TransformationType.STANDARD_SCALE:
                scaler = StandardScaler()
                non_null_mask = df_transformed[column].notna()
                df_transformed.loc[non_null_mask, column] = scaler.fit_transform(
                    df_transformed.loc[non_null_mask, [column]]
                ).flatten()
                self.fitted_scalers[f"{column}_standard"] = scaler

            elif transformation == TransformationType.MINMAX_SCALE:
                scaler = MinMaxScaler(feature_range=kwargs.get('feature_range', (0, 1)))
                non_null_mask = df_transformed[column].notna()
                df_transformed.loc[non_null_mask, column] = scaler.fit_transform(
                    df_transformed.loc[non_null_mask, [column]]
                ).flatten()
                self.fitted_scalers[f"{column}_minmax"] = scaler

            elif transformation == TransformationType.ROBUST_SCALE:
                scaler = RobustScaler()
                non_null_mask = df_transformed[column].notna()
                df_transformed.loc[non_null_mask, column] = scaler.fit_transform(
                    df_transformed.loc[non_null_mask, [column]]
                ).flatten()
                self.fitted_scalers[f"{column}_robust"] = scaler

            elif transformation == TransformationType.BIN:
                bins = kwargs.get('bins', 10)
                strategy = kwargs.get('strategy', 'uniform')

                if strategy == 'uniform':
                    df_transformed[f"{column}_binned"] = pd.cut(
                        df_transformed[column], bins=bins, labels=False
                    )
                elif strategy == 'quantile':
                    df_transformed[f"{column}_binned"] = pd.qcut(
                        df_transformed[column], q=bins, labels=False, duplicates='drop'
                    )

            elif transformation == TransformationType.POLYNOMIAL:
                degree = kwargs.get('degree', 2)
                for d in range(2, degree + 1):
                    df_transformed[f"{column}_poly_{d}"] = np.power(df_transformed[column], d)

            # Log transformation
            self.transformation_history.append({
                'operation': 'apply_transformation',
                'column': column,
                'transformation': transformation.value,
                'parameters': kwargs
            })

            logger.info(f"Applied {transformation.value} to {column}")

        return df_transformed

    def create_interaction_terms(
            self,
            df: pd.DataFrame,
            columns: List[str],
            interaction_type: str = 'product'
    ) -> pd.DataFrame:
        """
        Create interaction terms between columns.

        Args:
            df: Input DataFrame
            columns: Columns to create interactions for
            interaction_type: Type of interaction ('product', 'sum', 'difference')

        Returns:
            DataFrame with interaction terms
        """
        df_interactions = df.copy()

        with PerformanceLogger("creating interaction terms", logger):
            for i, col1 in enumerate(columns):
                for j, col2 in enumerate(columns):
                    if i >= j:  # Avoid duplicates and self-interactions
                        continue

                    if interaction_type == 'product':
                        df_interactions[f"{col1}_x_{col2}"] = (
                                df_interactions[col1] * df_interactions[col2]
                        )
                    elif interaction_type == 'sum':
                        df_interactions[f"{col1}_plus_{col2}"] = (
                                df_interactions[col1] + df_interactions[col2]
                        )
                    elif interaction_type == 'difference':
                        df_interactions[f"{col1}_minus_{col2}"] = (
                                df_interformed[col1] - df_interactions[col2]
                        )

            logger.info(f"Created interaction terms for {len(columns)} columns")

        return df_interactions

    def extract_date_features(
            self,
            df: pd.DataFrame,
            date_column: str
    ) -> pd.DataFrame:
        """
        Extract features from datetime columns.

        Args:
            df: Input DataFrame
            date_column: Name of the datetime column

        Returns:
            DataFrame with extracted date features
        """
        df_dates = df.copy()

        if date_column not in df_dates.columns:
            raise DataValidationError(f"Date column '{date_column}' not found")

        with PerformanceLogger("date feature extraction", logger):
            # Convert to datetime if not already
            df_dates[date_column] = pd.to_datetime(df_dates[date_column])

            # Extract temporal features
            df_dates[f"{date_column}_year"] = df_dates[date_column].dt.year
            df_dates[f"{date_column}_month"] = df_dates[date_column].dt.month
            df_dates[f"{date_column}_day"] = df_dates[date_column].dt.day
            df_dates[f"{date_column}_dayofweek"] = df_dates[date_column].dt.dayofweek
            df_dates[f"{date_column}_quarter"] = df_dates[date_column].dt.quarter
            df_dates[f"{date_column}_weekofyear"] = df_dates[date_column].dt.isocalendar().week
            df_dates[f"{date_column}_is_weekend"] = df_dates[date_column].dt.dayofweek.isin([5, 6]).astype(int)

            # Cyclical encoding for periodic features
            df_dates[f"{date_column}_month_sin"] = np.sin(2 * np.pi * df_dates[f"{date_column}_month"] / 12)
            df_dates[f"{date_column}_month_cos"] = np.cos(2 * np.pi * df_dates[f"{date_column}_month"] / 12)
            df_dates[f"{date_column}_dayofweek_sin"] = np.sin(2 * np.pi * df_dates[f"{date_column}_dayofweek"] / 7)
            df_dates[f"{date_column}_dayofweek_cos"] = np.cos(2 * np.pi * df_dates[f"{date_column}_dayofweek"] / 7)

            logger.info(f"Extracted date features from {date_column}")

        return df_dates

    def perform_pca(
            self,
            df: pd.DataFrame,
            columns: List[str],
            n_components: Optional[int] = None,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform Principal Component Analysis.

        Args:
            df: Input DataFrame
            columns: Columns to include in PCA
            n_components: Number of components to keep
            **kwargs: Additional PCA parameters

        Returns:
            Dictionary with PCA results
        """
        with PerformanceLogger("PCA analysis", logger):
            # Prepare data
            pca_data = df[columns].dropna()

            if len(pca_data) < 2:
                raise DataValidationError("Insufficient data for PCA")

            # Standardize data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(pca_data)

            # Perform PCA
            if n_components is None:
                n_components = min(len(columns), len(pca_data))

            pca = PCA(n_components=n_components, **kwargs)
            principal_components = pca.fit_transform(scaled_data)

            # Create results
            results = {
                'components': principal_components,
                'explained_variance_ratio': pca.explained_variance_ratio_,
                'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_),
                'loadings': pca.components_,
                'feature_names': columns,
                'pca_model': pca,
                'scaler': scaler
            }

            logger.info(
                f"PCA completed: {n_components} components explain "
                f"{pca.explained_variance_ratio_.sum():.1%} of variance"
            )

            return results

    def perform_clustering(
            self,
            df: pd.DataFrame,
            columns: List[str],
            method: str = 'kmeans',
            n_clusters: int = 3,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform clustering analysis.

        Args:
            df: Input DataFrame
            columns: Columns to use for clustering
            method: Clustering method ('kmeans', 'dbscan')
            n_clusters: Number of clusters (for kmeans)
            **kwargs: Additional clustering parameters

        Returns:
            Dictionary with clustering results
        """
        with PerformanceLogger(f"{method} clustering", logger):
            # Prepare data
            cluster_data = df[columns].dropna()

            if len(cluster_data) < 2:
                raise DataValidationError("Insufficient data for clustering")

            # Standardize data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)

            if method == 'kmeans':
                clusterer = KMeans(n_clusters=n_clusters, random_state=42, **kwargs)
                labels = clusterer.fit_predict(scaled_data)

                results = {
                    'labels': labels,
                    'cluster_centers': clusterer.cluster_centers_,
                    'inertia': clusterer.inertia_,
                    'model': clusterer,
                    'scaler': scaler
                }

            elif method == 'dbscan':
                clusterer = DBSCAN(**kwargs)
                labels = clusterer.fit_predict(scaled_data)

                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)

                results = {
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'n_noise': n_noise,
                    'model': clusterer,
                    'scaler': scaler
                }

            logger.info(f"Clustering completed: {len(set(labels))} clusters identified")

            return results

    def create_lag_features(
            self,
            df: pd.DataFrame,
            value_column: str,
            date_column: str,
            lags: List[int] = [1, 7, 30]
    ) -> pd.DataFrame:
        """
        Create lag features for time series data.

        Args:
            df: Input DataFrame
            value_column: Column to create lags for
            date_column: Date column for sorting
            lags: List of lag periods

        Returns:
            DataFrame with lag features
        """
        df_lags = df.copy()

        with PerformanceLogger("lag feature creation", logger):
            # Ensure datetime and sort
            df_lags[date_column] = pd.to_datetime(df_lags[date_column])
            df_lags = df_lags.sort_values(date_column)

            for lag in lags:
                df_lags[f"{value_column}_lag_{lag}"] = df_lags[value_column].shift(lag)

            # Create rolling statistics
            windows = [7, 30]  # 7-day and 30-day windows
            for window in windows:
                df_lags[f"{value_column}_rolling_mean_{window}"] = (
                    df_lags[value_column].rolling(window=window, min_periods=1).mean()
                )
                df_lags[f"{value_column}_rolling_std_{window}"] = (
                    df_lags[value_column].rolling(window=window, min_periods=1).std()
                )

            logger.info(f"Created lag features for {value_column}")

        return df_lags

    def get_transformation_summary(self) -> Dict[str, Any]:
        """Get summary of all transformations performed."""
        return {
            'total_transformations': len(self.transformation_history),
            'transformations': self.transformation_history,
            'fitted_scalers': list(self.fitted_scalers.keys())
        }