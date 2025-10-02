import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.analysis.statistical import StatisticalAnalyzer
from src.analysis.regression import RegressionAnalyzer
from src.analysis.clustering import ClusteringAnalyzer
from src.analysis.time_series import TimeSeriesAnalyzer
from src.error_handling.exceptions import AnalysisError


class TestStatisticalAnalyzer:
    """Test statistical analysis functionality."""

    def setup_method(self):
        self.analyzer = StatisticalAnalyzer()

        # Create test data
        np.random.seed(42)
        self.test_df = pd.DataFrame({
            'numeric1': np.random.normal(100, 15, 100),
            'numeric2': np.random.normal(50, 10, 100),
            'numeric3': np.random.normal(0, 1, 100),
            'category': np.random.choice(['A', 'B', 'C'], 100),
            'group': np.random.choice(['X', 'Y'], 100)
        })

    def test_descriptive_statistics(self):
        """Test descriptive statistics calculation."""
        results = self.analyzer.descriptive_statistics(self.test_df)

        assert 'numeric1' in results
        assert 'numeric2' in results
        assert 'numeric3' in results

        # Check required statistics
        for var_stats in results.values():
            assert 'mean' in var_stats
            assert 'std' in var_stats
            assert 'min' in var_stats
            assert 'max' in var_stats
            assert 'n' in var_stats

    def test_descriptive_statistics_specific_columns(self):
        """Test descriptive statistics with specific columns."""
        columns = ['numeric1', 'numeric2']
        results = self.analyzer.descriptive_statistics(self.test_df, columns=columns)

        assert set(results.keys()) == set(columns)
        assert 'numeric3' not in results

    def test_correlation_analysis(self):
        """Test correlation analysis."""
        results = self.analyzer.correlation_analysis(self.test_df, method='pearson')

        assert 'correlation_matrix' in results
        assert 'p_values_matrix' in results
        assert 'method' in results
        assert 'significant_correlations' in results

        # Check correlation matrix shape
        corr_matrix = results['correlation_matrix']
        numeric_cols = self.test_df.select_dtypes(include=[np.number]).columns
        assert corr_matrix.shape == (len(numeric_cols), len(numeric_cols))

    def test_hypothesis_testing_ttest(self):
        """Test hypothesis testing with t-test."""
        results = self.analyzer.hypothesis_testing(
            self.test_df,
            group_col='group',
            value_col='numeric1',
            test_type='t_test'
        )

        assert 'test_name' in results
        assert 'statistic' in results
        assert 'p_value' in results
        assert 'significant' in results
        assert 'effect_size' in results

    def test_hypothesis_testing_anova(self):
        """Test hypothesis testing with ANOVA."""
        results = self.analyzer.hypothesis_testing(
            self.test_df,
            group_col='category',
            value_col='numeric1',
            test_type='anova'
        )

        assert 'test_name' in results
        assert 'statistic' in results
        assert 'p_value' in results
        assert 'significant' in results


class TestRegressionAnalyzer:
    """Test regression analysis functionality."""

    def setup_method(self):
        self.analyzer = RegressionAnalyzer()

        # Create test data with linear relationship
        np.random.seed(42)
        n_samples = 100
        self.test_df = pd.DataFrame({
            'x1': np.random.normal(0, 1, n_samples),
            'x2': np.random.normal(0, 1, n_samples),
            'y': 2 * np.random.normal(0, 1, n_samples) + 3 * np.random.normal(0, 1, n_samples) + np.random.normal(0,
                                                                                                                  0.1,
                                                                                                                  n_samples)
        })

    def test_linear_regression_ols(self):
        """Test OLS linear regression."""
        results = self.analyzer.linear_regression(
            self.test_df,
            dependent_var='y',
            independent_vars=['x1', 'x2'],
            method='ols'
        )

        assert 'method' in results
        assert 'coefficients' in results
        assert 'rsquared' in results
        assert 'p_values' in results

        # Check coefficients
        coefs = results['coefficients']
        assert 'const' in coefs or 'intercept' in coefs
        assert 'x1' in coefs
        assert 'x2' in coefs

    def test_multiple_regression_compare(self):
        """Test multiple regression method comparison."""
        results = self.analyzer.multiple_regression_compare(
            self.test_df,
            dependent_var='y',
            independent_vars=['x1', 'x2'],
            methods=['ols', 'ridge']
        )

        assert 'ols' in results
        assert 'ridge' in results
        assert 'best_model' in results

        # Check metrics for each method
        for method_results in results.values():
            if isinstance(method_results, dict) and 'metrics' in method_results:
                assert 'train_r2' in method_results['metrics']
                assert 'test_r2' in method_results['metrics']


class TestClusteringAnalyzer:
    """Test clustering analysis functionality."""

    def setup_method(self):
        self.analyzer = ClusteringAnalyzer()

        # Create test data with clear clusters
        np.random.seed(42)
        n_samples = 100

        # Two clear clusters
        cluster1 = np.random.normal(0, 0.5, (n_samples // 2, 2))
        cluster2 = np.random.normal(3, 0.5, (n_samples // 2, 2))

        self.test_data = np.vstack([cluster1, cluster2])
        self.test_df = pd.DataFrame(self.test_data, columns=['x', 'y'])

    def test_kmeans_clustering(self):
        """Test K-means clustering."""
        results = self.analyzer.kmeans_clustering(
            self.test_df,
            columns=['x', 'y'],
            n_clusters=2
        )

        assert 'method' in results
        assert 'n_clusters' in results
        assert 'labels' in results
        assert 'metrics' in results

        # Check that we have two clusters
        unique_labels = np.unique(results['labels'])
        assert len(unique_labels) == 2

    def test_find_optimal_clusters(self):
        """Test optimal cluster finding."""
        results = self.analyzer.find_optimal_clusters(
            self.test_df,
            columns=['x', 'y'],
            method='kmeans',
            max_clusters=5
        )

        assert 'method' in results
        assert 'metrics_df' in results
        assert 'optimal_clusters' in results
        assert 'recommendation' in results

        # Should recommend 2 clusters for our test data
        assert results['optimal_clusters'] == 2


class TestTimeSeriesAnalyzer:
    """Test time series analysis functionality."""

    def setup_method(self):
        self.analyzer = TimeSeriesAnalyzer()

        # Create test time series data
        dates = pd.date_range(start='2020-01-01', end='2021-12-31', freq='D')
        np.random.seed(42)

        # Create time series with trend and seasonality
        trend = np.linspace(0, 10, len(dates))
        seasonal = 5 * np.sin(2 * np.pi * np.arange(len(dates)) / 365)
        noise = np.random.normal(0, 0.5, len(dates))

        values = trend + seasonal + noise

        self.test_df = pd.DataFrame({
            'date': dates,
            'value': values
        })

    def test_prepare_time_series(self):
        """Test time series preparation."""
        ts = self.analyzer.prepare_time_series(
            self.test_df,
            date_column='date',
            value_column='value',
            freq='D'
        )

        assert isinstance(ts, pd.Series)
        assert len(ts) > 0
        assert pd.api.types.is_datetime64_any_dtype(ts.index)

    def test_decompose_time_series(self):
        """Test time series decomposition."""
        ts = self.analyzer.prepare_time_series(
            self.test_df,
            date_column='date',
            value_column='value'
        )

        results = self.analyzer.decompose_time_series(ts, period=365)

        assert 'observed' in results
        assert 'trend' in results
        assert 'seasonal' in results
        assert 'residual' in results
        assert 'metrics' in results

        # Check that all components have the same length
        components = [results['observed'], results['trend'], results['seasonal'], results['residual']]
        lengths = [len(comp.dropna()) for comp in components]
        assert all(length == lengths[0] for length in lengths)

    def test_stationarity_tests(self):
        """Test stationarity tests."""
        ts = self.analyzer.prepare_time_series(
            self.test_df,
            date_column='date',
            value_column='value'
        )

        results = self.analyzer.stationarity_tests(ts)

        assert 'adf_test' in results
        assert 'kpss_test' in results
        assert 'overall_stationarity' in results

        # Check ADF test results
        adf_results = results['adf_test']
        assert 'statistic' in adf_results
        assert 'p_value' in adf_results
        assert 'is_stationary' in adf_results