import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from scipy import stats
from scipy.stats import (
    ttest_ind, mannwhitneyu, f_oneway, kruskal,
    pearsonr, spearmanr, kendalltau, shapiro,
    jarque_bera, levene, chi2_contingency
)
import statsmodels.api as sm
from statsmodels.formula.api import ols, logit
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import logging

from ..error_handling.exceptions import AnalysisError
from ..utils.logging import PerformanceLogger
from ..error_handling.exceptions import handle_analysis_exception

logger = logging.getLogger(__name__)


class StatisticalAnalyzer:
    """Comprehensive statistical analysis toolkit."""

    def __init__(self):
        self.analysis_history = []

    @handle_analysis_exception
    def descriptive_statistics(
            self,
            df: pd.DataFrame,
            columns: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate comprehensive descriptive statistics.

        Args:
            df: Input DataFrame
            columns: Specific columns to analyze (None for all numeric)

        Returns:
            Dictionary with statistics for each column
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        results = {}

        with PerformanceLogger("descriptive statistics", logger):
            for col in columns:
                if col not in df.columns:
                    continue

                data = df[col].dropna()
                if len(data) == 0:
                    continue

                results[col] = {
                    'n': len(data),
                    'missing': df[col].isnull().sum(),
                    'mean': float(data.mean()),
                    'median': float(data.median()),
                    'std': float(data.std()),
                    'min': float(data.min()),
                    'max': float(data.max()),
                    'q1': float(data.quantile(0.25)),
                    'q3': float(data.quantile(0.75)),
                    'iqr': float(data.quantile(0.75) - data.quantile(0.25)),
                    'skewness': float(data.skew()),
                    'kurtosis': float(data.kurtosis()),
                    'variance': float(data.var()),
                    'cv': float(data.std() / data.mean()) if data.mean() != 0 else float('inf')
                }

        return results

    @handle_analysis_exception
    def normality_tests(
            self,
            df: pd.DataFrame,
            columns: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Perform normality tests (Shapiro-Wilk, Jarque-Bera).

        Args:
            df: Input DataFrame
            columns: Columns to test (None for all numeric)

        Returns:
            Dictionary with test results
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        results = {}

        for col in columns:
            if col not in df.columns:
                continue

            data = df[col].dropna()
            if len(data) < 3:
                continue

            # Shapiro-Wilk test (for n < 5000)
            if len(data) <= 5000:
                shapiro_stat, shapiro_p = shapiro(data)
            else:
                shapiro_stat, shapiro_p = np.nan, np.nan

            # Jarque-Bera test
            jb_stat, jb_p = jarque_bera(data)

            results[col] = {
                'shapiro_wilk_statistic': shapiro_stat,
                'shapiro_wilk_p': shapiro_p,
                'jarque_bera_statistic': jb_stat,
                'jarque_bera_p': jb_p,
                'is_normal_shapiro': shapiro_p > 0.05 if not np.isnan(shapiro_p) else None,
                'is_normal_jb': jb_p > 0.05
            }

        return results

    @handle_analysis_exception
    def correlation_analysis(
            self,
            df: pd.DataFrame,
            method: str = 'pearson'
    ) -> Dict[str, Any]:
        """
        Perform comprehensive correlation analysis.

        Args:
            df: Input DataFrame
            method: Correlation method ('pearson', 'spearman', 'kendall')

        Returns:
            Dictionary with correlation results
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) < 2:
            raise AnalysisError("Need at least 2 numeric columns for correlation analysis")

        with PerformanceLogger(f"{method} correlation analysis", logger):
            # Correlation matrix
            corr_matrix = df[numeric_cols].corr(method=method)

            # Find significant correlations
            significant_correlations = []
            p_values_matrix = pd.DataFrame(
                np.eye(len(numeric_cols)),
                columns=numeric_cols,
                index=numeric_cols
            )

            for i, col1 in enumerate(numeric_cols):
                for j, col2 in enumerate(numeric_cols):
                    if i >= j:
                        continue

                    data1 = df[col1].dropna()
                    data2 = df[col2].dropna()

                    # Align indices
                    common_idx = data1.index.intersection(data2.index)
                    if len(common_idx) < 3:
                        continue

                    data1_aligned = data1.loc[common_idx]
                    data2_aligned = data2.loc[common_idx]

                    # Calculate p-value based on method
                    if method == 'pearson':
                        _, p_value = pearsonr(data1_aligned, data2_aligned)
                    elif method == 'spearman':
                        _, p_value = spearmanr(data1_aligned, data2_aligned)
                    elif method == 'kendall':
                        _, p_value = kendalltau(data1_aligned, data2_aligned)

                    p_values_matrix.loc[col1, col2] = p_value
                    p_values_matrix.loc[col2, col1] = p_value

                    if abs(corr_matrix.loc[col1, col2]) > 0.5 and p_value < 0.05:
                        significant_correlations.append({
                            'variable1': col1,
                            'variable2': col2,
                            'correlation': corr_matrix.loc[col1, col2],
                            'p_value': p_value
                        })

            return {
                'correlation_matrix': corr_matrix,
                'p_values_matrix': p_values_matrix,
                'significant_correlations': significant_correlations,
                'method': method
            }

    @handle_analysis_exception
    def hypothesis_testing(
            self,
            df: pd.DataFrame,
            group_col: str,
            value_col: str,
            test_type: str = 't_test'
    ) -> Dict[str, Any]:
        """
        Perform hypothesis testing between groups.

        Args:
            df: Input DataFrame
            group_col: Column defining groups
            value_col: Column with values to test
            test_type: Type of test ('t_test', 'mannwhitney', 'anova', 'kruskal')

        Returns:
            Dictionary with test results
        """
        # Filter and prepare data
        test_data = df[[group_col, value_col]].dropna()
        groups = test_data[group_col].unique()

        if len(groups) < 2:
            raise AnalysisError("Need at least 2 groups for hypothesis testing")

        group_data = [
            test_data[test_data[group_col] == group][value_col].values
            for group in groups
        ]

        with PerformanceLogger(f"{test_type} hypothesis test", logger):
            if test_type == 't_test' and len(groups) == 2:
                # Independent t-test
                stat, p_value = ttest_ind(group_data[0], group_data[1], equal_var=False)
                test_name = "Welch's t-test"

            elif test_type == 'mannwhitney' and len(groups) == 2:
                # Mann-Whitney U test
                stat, p_value = mannwhitneyu(group_data[0], group_data[1])
                test_name = "Mann-Whitney U test"

            elif test_type == 'anova' and len(groups) >= 2:
                # One-way ANOVA
                stat, p_value = f_oneway(*group_data)
                test_name = "One-way ANOVA"

            elif test_type == 'kruskal' and len(groups) >= 2:
                # Kruskal-Wallis test
                stat, p_value = kruskal(*group_data)
                test_name = "Kruskal-Wallis test"

            else:
                raise AnalysisError(f"Unsupported test type: {test_type}")

            # Calculate effect sizes
            effect_size = self._calculate_effect_size(group_data, test_type)

            return {
                'test_name': test_name,
                'statistic': stat,
                'p_value': p_value,
                'significant': p_value < 0.05,
                'effect_size': effect_size,
                'groups': groups.tolist(),
                'group_sizes': [len(data) for data in group_data],
                'group_means': [float(np.mean(data)) for data in group_data]
            }

    def _calculate_effect_size(
            self,
            group_data: List[np.ndarray],
            test_type: str
    ) -> float:
        """Calculate appropriate effect size for the test."""
        if test_type in ['t_test', 'mannwhitney'] and len(group_data) == 2:
            # Cohen's d for two groups
            mean1, mean2 = np.mean(group_data[0]), np.mean(group_data[1])
            std1, std2 = np.std(group_data[0], ddof=1), np.std(group_data[1], ddof=1)
            pooled_std = np.sqrt((std1 ** 2 + std2 ** 2) / 2)
            return abs(mean1 - mean2) / pooled_std if pooled_std != 0 else 0

        elif test_type == 'anova' and len(group_data) >= 2:
            # Eta squared for ANOVA
            all_data = np.concatenate(group_data)
            grand_mean = np.mean(all_data)

            ss_between = sum(len(group) * (np.mean(group) - grand_mean) ** 2 for group in group_data)
            ss_total = np.sum((all_data - grand_mean) ** 2)

            return ss_between / ss_total if ss_total != 0 else 0

        return 0.0

    @handle_analysis_exception
    def linear_regression(
            self,
            df: pd.DataFrame,
            dependent_var: str,
            independent_vars: List[str]
    ) -> Dict[str, Any]:
        """
        Perform linear regression analysis.

        Args:
            df: Input DataFrame
            dependent_var: Dependent variable
            independent_vars: Independent variables

        Returns:
            Dictionary with regression results
        """
        # Prepare data
        regression_data = df[[dependent_var] + independent_vars].dropna()

        if len(regression_data) < len(independent_vars) + 1:
            raise AnalysisError("Insufficient data for regression")

        X = regression_data[independent_vars]
        y = regression_data[dependent_var]

        # Add constant for intercept
        X = sm.add_constant(X)

        with PerformanceLogger("linear regression", logger):
            model = sm.OLS(y, X).fit()

            return {
                'model_summary': model.summary2().tables[1],
                'rsquared': model.rsquared,
                'rsquared_adj': model.rsquared_adj,
                'f_statistic': model.fvalue,
                'f_pvalue': model.f_pvalue,
                'aic': model.aic,
                'bic': model.bic,
                'coefficients': model.params.to_dict(),
                'p_values': model.pvalues.to_dict(),
                'confidence_intervals': model.conf_int().to_dict(),
                'residuals': model.resid.tolist(),
                'fitted_values': model.fittedvalues.tolist()
            }

    @handle_analysis_exception
    def time_series_analysis(
            self,
            df: pd.DataFrame,
            value_col: str,
            date_col: str,
            freq: str = 'D'
    ) -> Dict[str, Any]:
        """
        Perform time series analysis.

        Args:
            df: Input DataFrame
            value_col: Column with time series values
            date_col: Column with dates
            freq: Time series frequency

        Returns:
            Dictionary with time series analysis results
        """
        # Prepare time series data
        ts_data = df[[date_col, value_col]].copy()
        ts_data[date_col] = pd.to_datetime(ts_data[date_col])
        ts_data = ts_data.set_index(date_col).sort_index()

        # Resample to specified frequency
        ts_resampled = ts_data[value_col].resample(freq).mean()

        # Remove NaN values from resampling
        ts_clean = ts_resampled.dropna()

        if len(ts_clean) < 2:
            raise AnalysisError("Insufficient time series data")

        with PerformanceLogger("time series analysis", logger):
            # Basic decomposition
            decomposition = sm.tsa.seasonal_decompose(
                ts_clean,
                model='additive',
                period=min(365, len(ts_clean) // 2)
            )

            # Stationarity test (ADF)
            adf_result = sm.tsa.adfuller(ts_clean)

            # Autocorrelation
            acf = sm.tsa.acf(ts_clean, nlags=min(40, len(ts_clean) // 4))
            pacf = sm.tsa.pacf(ts_clean, nlags=min(40, len(ts_clean) // 4))

            return {
                'time_series': ts_clean,
                'decomposition': {
                    'trend': decomposition.trend,
                    'seasonal': decomposition.seasonal,
                    'residual': decomposition.resid
                },
                'stationarity_test': {
                    'adf_statistic': adf_result[0],
                    'p_value': adf_result[1],
                    'critical_values': adf_result[4],
                    'is_stationary': adf_result[1] < 0.05
                },
                'autocorrelation': {
                    'acf': acf,
                    'pacf': pacf
                },
                'basic_stats': {
                    'mean': float(ts_clean.mean()),
                    'std': float(ts_clean.std()),
                    'trend_strength': 1 - (decomposition.resid.var() / ts_clean.var())
                }
            }