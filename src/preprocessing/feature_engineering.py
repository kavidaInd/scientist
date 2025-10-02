import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from sklearn.feature_selection import (
    SelectKBest, f_classif, f_regression, RFE, SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV
import warnings

from ..error_handling.exceptions import DataValidationError
from ..utils.logging import PerformanceLogger

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Advanced feature engineering and selection."""

    def __init__(self):
        self.feature_engineering_history = []
        self.fitted_selectors = {}

    def create_polynomial_features(
            self,
            df: pd.DataFrame,
            columns: List[str],
            degree: int = 2,
            interaction_only: bool = False
    ) -> pd.DataFrame:
        """
        Create polynomial and interaction features.

        Args:
            df: Input DataFrame
            columns: Columns to create polynomial features for
            degree: Maximum polynomial degree
            interaction_only: If True, only interaction features are created

        Returns:
            DataFrame with polynomial features
        """
        df_poly = df.copy()

        with PerformanceLogger("polynomial feature creation", logger):
            from sklearn.preprocessing import PolynomialFeatures

            # Prepare data
            poly_data = df_poly[columns].dropna()

            if len(poly_data) < 2:
                raise DataValidationError("Insufficient data for polynomial features")

            # Create polynomial features
            poly = PolynomialFeatures(
                degree=degree,
                interaction_only=interaction_only,
                include_bias=False
            )
            poly_features = poly.fit_transform(poly_data)

            # Create feature names
            feature_names = poly.get_feature_names_out(columns)

            # Add to DataFrame
            for i, name in enumerate(feature_names):
                if name not in df_poly.columns:  # Avoid duplicate original columns
                    df_poly[name] = poly_features[:, i]

            logger.info(f"Created {len(feature_names)} polynomial features")

        return df_poly

    def create_statistical_features(
            self,
            df: pd.DataFrame,
            group_columns: List[str],
            value_columns: List[str],
            aggregations: List[str] = ['mean', 'std', 'min', 'max', 'median']
    ) -> pd.DataFrame:
        """
        Create statistical aggregation features.

        Args:
            df: Input DataFrame
            group_columns: Columns to group by
            value_columns: Columns to aggregate
            aggregations: Statistical functions to apply

        Returns:
            DataFrame with statistical features
        """
        df_stats = df.copy()

        with PerformanceLogger("statistical feature creation", logger):
            # Group by specified columns and calculate aggregations
            for value_col in value_columns:
                for agg_func in aggregations:
                    # Group-level statistics
                    group_stats = df_stats.groupby(group_columns)[value_col].agg(agg_func)
                    group_stats.name = f"{value_col}_{agg_func}_by_{'_'.join(group_columns)}"

                    # Merge back to original DataFrame
                    df_stats = df_stats.merge(
                        group_stats,
                        left_on=group_columns,
                        right_index=True,
                        how='left'
                    )

                    # Create ratio to group mean
                    if agg_func == 'mean':
                        df_stats[f"{value_col}_ratio_to_group_mean"] = (
                                df_stats[value_col] / df_stats[group_stats.name]
                        )

            logger.info(f"Created statistical features for {len(value_columns)} columns")

        return df_stats

    def create_time_based_features(
            self,
            df: pd.DataFrame,
            date_column: str,
            value_columns: List[str],
            time_windows: List[int] = [7, 30, 90]
    ) -> pd.DataFrame:
        """
        Create time-based rolling features.

        Args:
            df: Input DataFrame
            date_column: Date column for sorting
            value_columns: Columns to create rolling features for
            time_windows: Rolling window sizes

        Returns:
            DataFrame with time-based features
        """
        df_time = df.copy()

        with PerformanceLogger("time-based feature creation", logger):
            # Ensure datetime and sort
            df_time[date_column] = pd.to_datetime(df_time[date_column])
            df_time = df_time.sort_values(date_column)

            for value_col in value_columns:
                for window in time_windows:
                    # Rolling statistics
                    df_time[f"{value_col}_rolling_mean_{window}"] = (
                        df_time[value_col].rolling(window=window, min_periods=1).mean()
                    )
                    df_time[f"{value_col}_rolling_std_{window}"] = (
                        df_time[value_col].rolling(window=window, min_periods=1).std()
                    )
                    df_time[f"{value_col}_rolling_min_{window}"] = (
                        df_time[value_col].rolling(window=window, min_periods=1).min()
                    )
                    df_time[f"{value_col}_rolling_max_{window}"] = (
                        df_time[value_col].rolling(window=window, min_periods=1).max()
                    )

                    # Exponential moving average
                    df_time[f"{value_col}_ema_{window}"] = (
                        df_time[value_col].ewm(span=window).mean()
                    )

                # Year-over-year changes (if we have multiple years)
                if df_time[date_column].dt.year.nunique() > 1:
                    df_time[f"{value_col}_yoy"] = df_time[value_col].pct_change(periods=365)

            logger.info(f"Created time-based features for {len(value_columns)} columns")

        return df_time

    def select_features_univariate(
            self,
            df: pd.DataFrame,
            target_column: str,
            feature_columns: List[str],
            k: int = 10,
            score_func: str = 'f_regression'
    ) -> Dict[str, Any]:
        """
        Select features using univariate statistical tests.

        Args:
            df: Input DataFrame
            target_column: Target variable column
            feature_columns: Feature columns to evaluate
            k: Number of top features to select
            score_func: Scoring function ('f_regression', 'f_classif')

        Returns:
            Dictionary with feature selection results
        """
        with PerformanceLogger("univariate feature selection", logger):
            # Prepare data
            selection_data = df[feature_columns + [target_column]].dropna()
            X = selection_data[feature_columns]
            y = selection_data[target_column]

            # Choose scoring function
            if score_func == 'f_regression':
                scorer = f_regression
            elif score_func == 'f_classif':
                scorer = f_classif
            else:
                raise DataValidationError(f"Unsupported score function: {score_func}")

            # Perform feature selection
            selector = SelectKBest(score_func=scorer, k=min(k, len(feature_columns)))
            selector.fit(X, y)

            # Get results
            feature_scores = pd.DataFrame({
                'feature': feature_columns,
                'score': selector.scores_,
                'p_value': selector.pvalues_,
                'selected': selector.get_support()
            }).sort_values('score', ascending=False)

            results = {
                'selected_features': feature_columns[selector.get_support()].tolist(),
                'feature_scores': feature_scores,
                'selector': selector
            }

            logger.info(f"Selected {len(results['selected_features'])} features using univariate selection")

            return results

    def select_features_recursive(
            self,
            df: pd.DataFrame,
            target_column: str,
            feature_columns: List[str],
            n_features_to_select: int = 10,
            estimator_type: str = 'random_forest'
    ) -> Dict[str, Any]:
        """
        Select features using recursive feature elimination.

        Args:
            df: Input DataFrame
            target_column: Target variable column
            feature_columns: Feature columns to evaluate
            n_features_to_select: Number of features to select
            estimator_type: Type of estimator to use

        Returns:
            Dictionary with feature selection results
        """
        with PerformanceLogger("recursive feature elimination", logger):
            # Prepare data
            selection_data = df[feature_columns + [target_column]].dropna()
            X = selection_data[feature_columns]
            y = selection_data[target_column]

            # Choose estimator
            if estimator_type == 'random_forest':
                if y.nunique() > 10:  # Regression
                    estimator = RandomForestRegressor(n_estimators=100, random_state=42)
                else:  # Classification
                    estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            elif estimator_type == 'lasso':
                estimator = LassoCV(cv=5, random_state=42)
            else:
                raise DataValidationError(f"Unsupported estimator: {estimator_type}")

            # Perform RFE
            selector = RFE(
                estimator=estimator,
                n_features_to_select=min(n_features_to_select, len(feature_columns))
            )
            selector.fit(X, y)

            # Get results
            feature_ranking = pd.DataFrame({
                'feature': feature_columns,
                'ranking': selector.ranking_,
                'selected': selector.support_
            }).sort_values('ranking')

            results = {
                'selected_features': feature_columns[selector.support_].tolist(),
                'feature_ranking': feature_ranking,
                'selector': selector
            }

            logger.info(f"Selected {len(results['selected_features'])} features using RFE")

            return results

    def select_features_importance(
            self,
            df: pd.DataFrame,
            target_column: str,
            feature_columns: List[str],
            threshold: str = 'median'
    ) -> Dict[str, Any]:
        """
        Select features based on importance from tree-based model.

        Args:
            df: Input DataFrame
            target_column: Target variable column
            feature_columns: Feature columns to evaluate
            threshold: Importance threshold ('median', 'mean', or float)

        Returns:
            Dictionary with feature selection results
        """
        with PerformanceLogger("feature importance selection", logger):
            # Prepare data
            selection_data = df[feature_columns + [target_column]].dropna()
            X = selection_data[feature_columns]
            y = selection_data[target_column]

            # Choose estimator based on problem type
            if y.nunique() > 10:  # Regression
                estimator = RandomForestRegressor(n_estimators=100, random_state=42)
            else:  # Classification
                estimator = RandomForestClassifier(n_estimators=100, random_state=42)

            # Fit model
            estimator.fit(X, y)

            # Perform feature selection based on importance
            selector = SelectFromModel(estimator, threshold=threshold)
            selector.fit(X, y)

            # Get feature importances
            importances = pd.DataFrame({
                'feature': feature_columns,
                'importance': estimator.feature_importances_,
                'selected': selector.get_support()
            }).sort_values('importance', ascending=False)

            results = {
                'selected_features': feature_columns[selector.get_support()].tolist(),
                'feature_importances': importances,
                'estimator': estimator,
                'selector': selector
            }

            logger.info(f"Selected {len(results['selected_features'])} features based on importance")

            return results

    def create_target_encoding(
            self,
            df: pd.DataFrame,
            categorical_columns: List[str],
            target_column: str,
            smoothing: float = 10
    ) -> pd.DataFrame:
        """
        Create target-encoded features for categorical variables.

        Args:
            df: Input DataFrame
            categorical_columns: Categorical columns to encode
            target_column: Target variable for encoding
            smoothing: Smoothing parameter to reduce overfitting

        Returns:
            DataFrame with target-encoded features
        """
        df_encoded = df.copy()

        with PerformanceLogger("target encoding", logger):
            global_mean = df_encoded[target_column].mean()

            for col in categorical_columns:
                if col not in df_encoded.columns:
                    continue

                # Calculate target means by category
                category_stats = df_encoded.groupby(col)[target_column].agg(['count', 'mean'])

                # Apply smoothing
                category_stats['encoded'] = (
                        (category_stats['count'] * category_stats['mean'] + smoothing * global_mean) /
                        (category_stats['count'] + smoothing)
                )

                # Map encoded values back to DataFrame
                encoding_map = category_stats['encoded'].to_dict()
                df_encoded[f"{col}_target_encoded"] = df_encoded[col].map(encoding_map)

                # Fill missing encodings with global mean
                df_encoded[f"{col}_target_encoded"].fillna(global_mean, inplace=True)

            logger.info(f"Created target encoding for {len(categorical_columns)} columns")

        return df_encoded

    def create_frequency_encoding(
            self,
            df: pd.DataFrame,
            categorical_columns: List[str]
    ) -> pd.DataFrame:
        """
        Create frequency encoding for categorical variables.

        Args:
            df: Input DataFrame
            categorical_columns: Categorical columns to encode

        Returns:
            DataFrame with frequency-encoded features
        """
        df_freq = df.copy()

        with PerformanceLogger("frequency encoding", logger):
            for col in categorical_columns:
                if col not in df_freq.columns:
                    continue

                # Calculate frequency of each category
                freq_encoding = df_freq[col].value_counts(normalize=True)

                # Map frequencies back to DataFrame
                df_freq[f"{col}_freq_encoded"] = df_freq[col].map(freq_encoding)

                # Fill missing frequencies with 0
                df_freq[f"{col}_freq_encoded"].fillna(0, inplace=True)

            logger.info(f"Created frequency encoding for {len(categorical_columns)} columns")

        return df_freq

    def get_feature_engineering_summary(self) -> Dict[str, Any]:
        """Get summary of all feature engineering operations."""
        return {
            'total_operations': len(self.feature_engineering_history),
            'operations': self.feature_engineering_history,
            'fitted_selectors': list(self.fitted_selectors.keys())
        }