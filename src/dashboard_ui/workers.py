import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import traceback
import logging
from PyQt6.QtCore import QThread, pyqtSignal, QMutex

from ..data_loading.file_handlers import DataFileHandler
from ..data_loading.data_validation import DataValidator
from ..preprocessing.cleaning import DataCleaner
from ..preprocessing.transformations import DataTransformer
from ..analysis.statistical import StatisticalAnalyzer
from ..analysis.regression import RegressionAnalyzer
from ..analysis.clustering import ClusteringAnalyzer
from ..analysis.time_series import TimeSeriesAnalyzer
from ..visualization.plots import PublicationPlotter
from ..visualization.export import ReportExporter
from ..error_handling.exceptions import (
    ResearchAnalyzerError, DataLoadingError, AnalysisError,
    VisualizationError, ExportError
)

logger = logging.getLogger(__name__)


class BaseWorker(QThread):
    """Base worker thread with common functionality."""

    # Common signals
    progress_updated = pyqtSignal(int)
    message_updated = pyqtSignal(str)
    task_finished = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    warning_issued = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._is_cancelled = False
        self.mutex = QMutex()

    def cancel(self):
        """Cancel the worker thread safely."""
        self.mutex.lock()
        self._is_cancelled = True
        self.mutex.unlock()

    def is_cancelled(self):
        """Check if worker has been cancelled."""
        self.mutex.lock()
        cancelled = self._is_cancelled
        self.mutex.unlock()
        return cancelled

    def safe_emit_progress(self, value: int):
        """Safely emit progress signal."""
        if not self.is_cancelled():
            self.progress_updated.emit(value)

    def safe_emit_message(self, message: str):
        """Safely emit message signal."""
        if not self.is_cancelled():
            self.message_updated.emit(message)

    def safe_emit_result(self, result):
        """Safely emit result signal."""
        if not self.is_cancelled():
            self.task_finished.emit(result)

    def safe_emit_error(self, error_msg: str):
        """Safely emit error signal."""
        if not self.is_cancelled():
            self.error_occurred.emit(error_msg)

    def safe_emit_warning(self, warning_msg: str):
        """Safely emit warning signal."""
        if not self.is_cancelled():
            self.warning_issued.emit(warning_msg)


class DataLoadWorker(BaseWorker):
    """Worker for loading data files in background."""

    def __init__(self, file_path: str, file_type: str = 'auto'):
        super().__init__()
        self.file_path = file_path
        self.file_type = file_type
        self.data_handler = DataFileHandler()

    def run(self):
        """Execute the data loading task."""
        try:
            self.safe_emit_message(f"Loading file: {Path(self.file_path).name}")
            self.safe_emit_progress(10)

            # Load the data file with explicit file type
            df = self.data_handler.load_file(self.file_path, file_type=self.file_type)

            if df is None or df.empty:
                raise DataLoadingError("Loaded DataFrame is empty")

            if self.is_cancelled():
                self.safe_emit_message("Data loading cancelled")
                return

            self.safe_emit_progress(70)
            self.safe_emit_message("Validating data...")

            # Validate the loaded data
            validator = DataValidator()
            validation_results = validator.validate_dataframe(df)

            if self.is_cancelled():
                self.safe_emit_message("Data validation cancelled")
                return

            self.safe_emit_progress(90)
            self.safe_emit_message("Finalizing...")

            # Prepare results
            results = {
                'dataframe': df,
                'validation_results': validation_results,
                'file_path': self.file_path,
                'file_type': Path(self.file_path).suffix.lower()
            }

            self.safe_emit_progress(100)
            self.safe_emit_message(f"Data loaded successfully: {df.shape[0]:,} rows, {df.shape[1]:,} columns")
            self.safe_emit_result(results)

        except DataLoadingError as e:
            error_msg = f"Data loading error: {str(e)}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

        except Exception as e:
            error_msg = f"Unexpected error during data loading: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)


class DataProcessingWorker(BaseWorker):
    """Worker for data processing operations."""

    def __init__(self, df: pd.DataFrame, operation: str, **kwargs):
        super().__init__()
        self.df = df.copy()
        self.operation = operation
        self.kwargs = kwargs
        self.data_cleaner = DataCleaner()
        self.data_transformer = DataTransformer()

    def run(self):
        """Execute the data processing task."""
        try:
            self.safe_emit_message(f"Starting {self.operation} operation...")
            self.safe_emit_progress(10)

            result_df = None

            if self.operation == 'handle_missing_values':
                result_df = self.handle_missing_values()

            elif self.operation == 'convert_data_types':
                result_df = self.convert_data_types()

            elif self.operation == 'apply_transformation':
                result_df = self.apply_transformation()

            elif self.operation == 'remove_duplicates':
                result_df = self.remove_duplicates()

            elif self.operation == 'optimize_memory':
                result_df = self.optimize_memory()

            elif self.operation == 'extract_date_features':
                result_df = self.extract_date_features()

            elif self.operation == 'remove_constant_columns':
                result_df = self.remove_constant_columns()

            else:
                raise ValueError(f"Unknown operation: {self.operation}")

            if self.is_cancelled():
                self.safe_emit_message("Data processing cancelled")
                return

            self.safe_emit_progress(90)

            # Prepare results
            results = {
                'dataframe': result_df,
                'operation': self.operation,
                'parameters': self.kwargs
            }

            self.safe_emit_progress(100)
            self.safe_emit_message(f"Data processing completed: {self.operation}")
            self.safe_emit_result(results)

        except Exception as e:
            error_msg = f"Data processing error: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

    def handle_missing_values(self) -> pd.DataFrame:
        """Handle missing values operation."""
        method = self.kwargs.get('method')
        columns = self.kwargs.get('columns')
        custom_value = self.kwargs.get('custom_value')

        self.safe_emit_message(f"Handling missing values using {method}...")
        self.safe_emit_progress(30)

        return self.data_cleaner.handle_missing_values(
            self.df, method, columns=columns, custom_value=custom_value
        )

    def convert_data_types(self) -> pd.DataFrame:
        """Convert data types operation."""
        column_type_mapping = self.kwargs.get('column_type_mapping', {})

        self.safe_emit_message("Converting data types...")
        self.safe_emit_progress(30)

        return self.data_cleaner.convert_data_types(self.df, column_type_mapping)

    def apply_transformation(self) -> pd.DataFrame:
        """Apply data transformation operation."""
        column = self.kwargs.get('column')
        transformation = self.kwargs.get('transformation')
        parameters = self.kwargs.get('parameters', {})

        self.safe_emit_message(f"Applying {transformation} to {column}...")
        self.safe_emit_progress(30)

        return self.data_transformer.apply_transformation(
            self.df, column, transformation, **parameters
        )

    def remove_duplicates(self) -> pd.DataFrame:
        """Remove duplicates operation."""
        self.safe_emit_message("Removing duplicate rows...")
        self.safe_emit_progress(50)

        return self.data_cleaner.remove_duplicates(self.df)

    def optimize_memory(self) -> pd.DataFrame:
        """Optimize memory usage operation."""
        self.safe_emit_message("Optimizing memory usage...")
        self.safe_emit_progress(30)

        from ..utils.helpers import DataHelpers
        return DataHelpers.optimize_dataframe_memory(self.df)

    def extract_date_features(self) -> pd.DataFrame:
        """Extract date features operation."""
        date_column = self.kwargs.get('date_column')

        self.safe_emit_message(f"Extracting features from {date_column}...")
        self.safe_emit_progress(40)

        return self.data_transformer.extract_date_features(self.df, date_column)

    def remove_constant_columns(self) -> pd.DataFrame:
        """Remove constant columns operation."""
        self.safe_emit_message("Removing constant columns...")
        self.safe_emit_progress(50)

        return self.data_cleaner.remove_constant_columns(self.df)


class StatisticalAnalysisWorker(BaseWorker):
    """Worker for statistical analysis operations."""

    def __init__(self, df: pd.DataFrame, analysis_type: str, **kwargs):
        super().__init__()
        self.df = df.copy()
        self.analysis_type = analysis_type
        self.kwargs = kwargs
        self.analyzer = StatisticalAnalyzer()

    def run(self):
        """Execute the statistical analysis task."""
        try:
            self.safe_emit_message(f"Starting {self.analysis_type} analysis...")
            self.safe_emit_progress(10)

            results = None

            if self.analysis_type == 'descriptive_statistics':
                results = self.descriptive_statistics()

            elif self.analysis_type == 'correlation_analysis':
                results = self.correlation_analysis()

            elif self.analysis_type == 'normality_tests':
                results = self.normality_tests()

            elif self.analysis_type == 'hypothesis_testing':
                results = self.hypothesis_testing()

            elif self.analysis_type == 'linear_regression':
                results = self.linear_regression()

            elif self.analysis_type == 'time_series_analysis':
                results = self.time_series_analysis()

            else:
                raise ValueError(f"Unknown analysis type: {self.analysis_type}")

            if self.is_cancelled():
                self.safe_emit_message("Analysis cancelled")
                return

            self.safe_emit_progress(90)

            # Add metadata to results
            if results and isinstance(results, dict):
                results['analysis_type'] = self.analysis_type
                results['timestamp'] = pd.Timestamp.now()

            self.safe_emit_progress(100)
            self.safe_emit_message(f"Analysis completed: {self.analysis_type}")
            self.safe_emit_result(results)

        except AnalysisError as e:
            error_msg = f"Analysis error: {str(e)}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

        except Exception as e:
            error_msg = f"Unexpected error during analysis: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

    def descriptive_statistics(self) -> Dict[str, Any]:
        """Perform descriptive statistics analysis."""
        columns = self.kwargs.get('columns')

        self.safe_emit_message("Calculating descriptive statistics...")
        self.safe_emit_progress(40)

        return self.analyzer.descriptive_statistics(self.df, columns=columns)

    def correlation_analysis(self) -> Dict[str, Any]:
        """Perform correlation analysis."""
        method = self.kwargs.get('method', 'pearson')

        self.safe_emit_message(f"Calculating {method} correlations...")
        self.safe_emit_progress(30)

        return self.analyzer.correlation_analysis(self.df, method=method)

    def normality_tests(self) -> Dict[str, Any]:
        """Perform normality tests."""
        columns = self.kwargs.get('columns')

        self.safe_emit_message("Performing normality tests...")
        self.safe_emit_progress(50)

        return self.analyzer.normality_tests(self.df, columns=columns)

    def hypothesis_testing(self) -> Dict[str, Any]:
        """Perform hypothesis testing."""
        group_col = self.kwargs.get('group_col')
        value_col = self.kwargs.get('value_col')
        test_type = self.kwargs.get('test_type', 't_test')

        self.safe_emit_message(f"Performing {test_type}...")
        self.safe_emit_progress(60)

        return self.analyzer.hypothesis_testing(
            self.df, group_col, value_col, test_type=test_type
        )

    def linear_regression(self) -> Dict[str, Any]:
        """Perform linear regression."""
        dependent_var = self.kwargs.get('dependent_var')
        independent_vars = self.kwargs.get('independent_vars')
        method = self.kwargs.get('method', 'ols')

        self.safe_emit_message("Performing linear regression...")
        self.safe_emit_progress(40)

        return self.analyzer.linear_regression(
            self.df, dependent_var, independent_vars, method=method
        )

    def time_series_analysis(self) -> Dict[str, Any]:
        """Perform time series analysis."""
        value_col = self.kwargs.get('value_col')
        date_col = self.kwargs.get('date_col')
        freq = self.kwargs.get('freq', 'D')

        self.safe_emit_message("Performing time series analysis...")
        self.safe_emit_progress(30)

        return self.analyzer.time_series_analysis(
            self.df, value_col, date_col, freq=freq
        )


class AdvancedAnalysisWorker(BaseWorker):
    """Worker for advanced analysis operations (clustering, regression, etc.)."""

    def __init__(self, df: pd.DataFrame, analysis_type: str, **kwargs):
        super().__init__()
        self.df = df.copy()
        self.analysis_type = analysis_type
        self.kwargs = kwargs

        # Initialize appropriate analyzers
        self.regression_analyzer = RegressionAnalyzer()
        self.clustering_analyzer = ClusteringAnalyzer()
        self.time_series_analyzer = TimeSeriesAnalyzer()

    def run(self):
        """Execute the advanced analysis task."""
        try:
            self.safe_emit_message(f"Starting {self.analysis_type} analysis...")
            self.safe_emit_progress(10)

            results = None

            if self.analysis_type == 'multiple_regression_compare':
                results = self.multiple_regression_compare()

            elif self.analysis_type == 'polynomial_regression':
                results = self.polynomial_regression()

            elif self.analysis_type == 'kmeans_clustering':
                results = self.kmeans_clustering()

            elif self.analysis_type == 'dbscan_clustering':
                results = self.dbscan_clustering()

            elif self.analysis_type == 'hierarchical_clustering':
                results = self.hierarchical_clustering()

            elif self.analysis_type == 'gaussian_mixture':
                results = self.gaussian_mixture()

            elif self.analysis_type == 'find_optimal_clusters':
                results = self.find_optimal_clusters()

            elif self.analysis_type == 'arima_forecasting':
                results = self.arima_forecasting()

            elif self.analysis_type == 'exponential_smoothing':
                results = self.exponential_smoothing()

            else:
                raise ValueError(f"Unknown advanced analysis type: {self.analysis_type}")

            if self.is_cancelled():
                self.safe_emit_message("Analysis cancelled")
                return

            self.safe_emit_progress(90)

            # Add metadata to results
            if results and isinstance(results, dict):
                results['analysis_type'] = self.analysis_type
                results['timestamp'] = pd.Timestamp.now()

            self.safe_emit_progress(100)
            self.safe_emit_message(f"Advanced analysis completed: {self.analysis_type}")
            self.safe_emit_result(results)

        except AnalysisError as e:
            error_msg = f"Advanced analysis error: {str(e)}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

        except Exception as e:
            error_msg = f"Unexpected error during advanced analysis: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

    def multiple_regression_compare(self) -> Dict[str, Any]:
        """Compare multiple regression methods."""
        dependent_var = self.kwargs.get('dependent_var')
        independent_vars = self.kwargs.get('independent_vars')
        methods = self.kwargs.get('methods', ['ols', 'ridge', 'lasso'])

        self.safe_emit_message("Comparing regression methods...")
        self.safe_emit_progress(30)

        return self.regression_analyzer.multiple_regression_compare(
            self.df, dependent_var, independent_vars, methods=methods
        )

    def polynomial_regression(self) -> Dict[str, Any]:
        """Perform polynomial regression."""
        dependent_var = self.kwargs.get('dependent_var')
        independent_var = self.kwargs.get('independent_var')
        degree = self.kwargs.get('degree', 2)

        self.safe_emit_message("Performing polynomial regression...")
        self.safe_emit_progress(50)

        return self.regression_analyzer.polynomial_regression(
            self.df, dependent_var, independent_var, degree=degree
        )

    def kmeans_clustering(self) -> Dict[str, Any]:
        """Perform K-means clustering."""
        columns = self.kwargs.get('columns')
        n_clusters = self.kwargs.get('n_clusters', 3)

        self.safe_emit_message("Performing K-means clustering...")
        self.safe_emit_progress(40)

        return self.clustering_analyzer.kmeans_clustering(
            self.df, columns, n_clusters=n_clusters
        )

    def dbscan_clustering(self) -> Dict[str, Any]:
        """Perform DBSCAN clustering."""
        columns = self.kwargs.get('columns')
        eps = self.kwargs.get('eps', 0.5)
        min_samples = self.kwargs.get('min_samples', 5)

        self.safe_emit_message("Performing DBSCAN clustering...")
        self.safe_emit_progress(50)

        return self.clustering_analyzer.dbscan_clustering(
            self.df, columns, eps=eps, min_samples=min_samples
        )

    def hierarchical_clustering(self) -> Dict[str, Any]:
        """Perform hierarchical clustering."""
        columns = self.kwargs.get('columns')
        n_clusters = self.kwargs.get('n_clusters', 3)
        linkage_method = self.kwargs.get('linkage_method', 'ward')

        self.safe_emit_message("Performing hierarchical clustering...")
        self.safe_emit_progress(60)

        return self.clustering_analyzer.hierarchical_clustering(
            self.df, columns, n_clusters=n_clusters, linkage_method=linkage_method
        )

    def gaussian_mixture(self) -> Dict[str, Any]:
        """Perform Gaussian mixture model clustering."""
        columns = self.kwargs.get('columns')
        n_components = self.kwargs.get('n_components', 3)

        self.safe_emit_message("Performing Gaussian mixture clustering...")
        self.safe_emit_progress(50)

        return self.clustering_analyzer.gaussian_mixture(
            self.df, columns, n_components=n_components
        )

    def find_optimal_clusters(self) -> Dict[str, Any]:
        """Find optimal number of clusters."""
        columns = self.kwargs.get('columns')
        method = self.kwargs.get('method', 'kmeans')
        max_clusters = self.kwargs.get('max_clusters', 10)

        self.safe_emit_message("Finding optimal number of clusters...")
        self.safe_emit_progress(30)

        return self.clustering_analyzer.find_optimal_clusters(
            self.df, columns, method=method, max_clusters=max_clusters
        )

    def arima_forecasting(self) -> Dict[str, Any]:
        """Perform ARIMA forecasting."""
        ts_data = self.kwargs.get('ts_data')
        order = self.kwargs.get('order', (1, 0, 0))
        forecast_steps = self.kwargs.get('forecast_steps', 10)

        self.safe_emit_message("Performing ARIMA forecasting...")
        self.safe_emit_progress(40)

        return self.time_series_analyzer.arima_forecasting(
            ts_data, order=order, forecast_steps=forecast_steps
        )

    def exponential_smoothing(self) -> Dict[str, Any]:
        """Perform exponential smoothing forecasting."""
        ts_data = self.kwargs.get('ts_data')
        trend = self.kwargs.get('trend')
        seasonal = self.kwargs.get('seasonal')
        seasonal_periods = self.kwargs.get('seasonal_periods')
        forecast_steps = self.kwargs.get('forecast_steps', 10)

        self.safe_emit_message("Performing exponential smoothing...")
        self.safe_emit_progress(50)

        return self.time_series_analyzer.exponential_smoothing(
            ts_data, trend=trend, seasonal=seasonal,
            seasonal_periods=seasonal_periods, forecast_steps=forecast_steps
        )


class VisualizationWorker(BaseWorker):
    """Worker for creating visualizations in background."""

    def __init__(self, df: pd.DataFrame, plot_type: str, **kwargs):
        super().__init__()
        self.df = df.copy()
        self.plot_type = plot_type
        self.kwargs = kwargs
        self.plotter = PublicationPlotter()

    def run(self):
        """Execute the visualization task."""
        try:
            self.safe_emit_message(f"Creating {self.plot_type} plot...")
            self.safe_emit_progress(20)

            fig = None

            if self.plot_type == 'correlation_heatmap':
                fig = self.create_correlation_heatmap()

            elif self.plot_type == 'distribution_plot':
                fig = self.create_distribution_plot()

            elif self.plot_type == 'scatter_plot':
                fig = self.create_scatter_plot()

            elif self.plot_type == 'time_series_plot':
                fig = self.create_time_series_plot()

            else:
                raise ValueError(f"Unknown plot type: {self.plot_type}")

            if self.is_cancelled():
                self.safe_emit_message("Visualization cancelled")
                return

            self.safe_emit_progress(80)

            # Prepare results
            results = {
                'figure': fig,
                'plot_type': self.plot_type,
                'parameters': self.kwargs
            }

            self.safe_emit_progress(100)
            self.safe_emit_message(f"Visualization completed: {self.plot_type}")
            self.safe_emit_result(results)

        except VisualizationError as e:
            error_msg = f"Visualization error: {str(e)}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

        except Exception as e:
            error_msg = f"Unexpected error during visualization: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

    def create_correlation_heatmap(self):
        """Create correlation heatmap."""
        method = self.kwargs.get('method', 'pearson')
        interactive = self.kwargs.get('interactive', False)

        self.safe_emit_progress(50)
        return self.plotter.create_correlation_heatmap(
            self.df, method=method, interactive=interactive
        )

    def create_distribution_plot(self):
        """Create distribution plot."""
        column = self.kwargs.get('column')
        plot_type = self.kwargs.get('distribution_type', 'histogram')
        hue = self.kwargs.get('hue')
        interactive = self.kwargs.get('interactive', False)

        self.safe_emit_progress(50)
        return self.plotter.create_distribution_plot(
            self.df, column, hue, plot_type, interactive=interactive
        )

    def create_scatter_plot(self):
        """Create scatter plot."""
        x_col = self.kwargs.get('x_col')
        y_col = self.kwargs.get('y_col')
        hue = self.kwargs.get('hue')
        interactive = self.kwargs.get('interactive', False)

        self.safe_emit_progress(50)
        return self.plotter.create_scatter_plot(
            self.df, x_col, y_col, hue, interactive=interactive
        )

    def create_time_series_plot(self):
        """Create time series plot."""
        date_col = self.kwargs.get('date_col')
        value_col = self.kwargs.get('value_col')
        hue = self.kwargs.get('hue')
        interactive = self.kwargs.get('interactive', False)

        self.safe_emit_progress(50)
        return self.plotter.create_time_series_plot(
            self.df, date_col, value_col, hue, interactive=interactive
        )


class ReportGenerationWorker(BaseWorker):
    """Worker for generating reports in background."""

    def __init__(self, content: Dict[str, Any], output_format: str, output_path: Path):
        super().__init__()
        self.content = content
        self.output_format = output_format
        self.output_path = output_path
        self.exporter = ReportExporter()

    def run(self):
        """Execute the report generation task."""
        try:
            self.safe_emit_message(f"Generating {self.output_format} report...")
            self.safe_emit_progress(10)

            output_file = None

            if self.output_format == 'pdf':
                output_file = self.generate_pdf_report()

            elif self.output_format == 'excel':
                output_file = self.generate_excel_report()

            elif self.output_format == 'word':
                output_file = self.generate_word_report()

            else:
                raise ValueError(f"Unsupported output format: {self.output_format}")

            if self.is_cancelled():
                self.safe_emit_message("Report generation cancelled")
                return

            self.safe_emit_progress(90)

            results = {
                'output_file': output_file,
                'format': self.output_format,
                'content_summary': {
                    'sections': list(self.content.keys()),
                    'total_size': len(str(self.content))
                }
            }

            self.safe_emit_progress(100)
            self.safe_emit_message(f"Report generated successfully: {output_file}")
            self.safe_emit_result(results)

        except ExportError as e:
            error_msg = f"Report generation error: {str(e)}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

        except Exception as e:
            error_msg = f"Unexpected error during report generation: {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.safe_emit_error(error_msg)

    def generate_pdf_report(self) -> Path:
        """Generate PDF report."""
        title = self.content.get('title', 'Research Analysis Report')
        author = self.content.get('author', 'Research Data Analyzer')

        self.safe_emit_progress(30)
        return self.exporter.export_to_pdf(
            self.content, self.output_path, title=title, author=author
        )

    def generate_excel_report(self) -> Path:
        """Generate Excel report."""
        self.safe_emit_progress(40)
        return self.exporter.export_to_excel(self.content, self.output_path)

    def generate_word_report(self) -> Path:
        """Generate Word report."""
        title = self.content.get('title', 'Research Analysis Report')

        self.safe_emit_progress(40)
        return self.exporter.export_to_word(
            self.content, self.output_path, title=title
        )