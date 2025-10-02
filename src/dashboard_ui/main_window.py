import sys
from typing import Optional, Dict, Any, List
from pathlib import Path
import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QAbstractTableModel, QModelIndex, QTimer
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QTabWidget, QSplitter, QStatusBar, QProgressBar, QMessageBox,
    QFileDialog, QToolBar, QLabel, QComboBox, QPushButton, QTableView,
    QMenu, QDialog, QDialogButtonBox, QFormLayout, QCheckBox, QLineEdit,
    QGroupBox, QTextEdit
)

from src.dashboard_ui.widgets import DataOverviewWidget, DataCleaningWidget, VisualizationWidget
from .workers import (
    DataLoadWorker, DataProcessingWorker, StatisticalAnalysisWorker,
    AdvancedAnalysisWorker, VisualizationWorker, ReportGenerationWorker
)
from ..data_loading.data_validation import DataValidator
from ..data_loading.file_handlers import DataFileHandler
from ..utils.config import ConfigManager
from ..utils.logging import setup_logging

logger = setup_logging()


class PandasTableModel(QAbstractTableModel):
    """Table model for displaying pandas DataFrames in QTableView."""

    def __init__(self, data: pd.DataFrame):
        super().__init__()
        self._data = data

    def rowCount(self, parent: QModelIndex = None) -> int:
        return self._data.shape[0]

    def columnCount(self, parent: QModelIndex = None) -> int:
        return self._data.shape[1]

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None

        value = self._data.iloc[index.row(), index.column()]

        if role == Qt.ItemDataRole.DisplayRole:
            if pd.isna(value):
                return "NaN"
            if isinstance(value, (int, np.integer)):
                return f"{value:,}"
            if isinstance(value, (float, np.floating)):
                return f"{value:.4f}"
            if isinstance(value, (pd.Timestamp, np.datetime64)):
                return str(value)[:19]  # Show only date and time
            return str(value)

        elif role == Qt.ItemDataRole.TextAlignmentRole:
            if pd.api.types.is_numeric_dtype(self._data.iloc[:, index.column()]):
                return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            else:
                return Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

        elif role == Qt.ItemDataRole.ToolTipRole:
            return f"Row: {index.row()}, Col: {index.column()}\nValue: {self.data(index, Qt.ItemDataRole.DisplayRole)}"

        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Horizontal:
                return str(self._data.columns[section])
            if orientation == Qt.Orientation.Vertical:
                return str(self._data.index[section])
        return None


class AnalysisSetupDialog(QDialog):
    """Dialog for setting up analysis parameters."""

    def __init__(self, analysis_type: str, available_columns: List[str], parent=None):
        super().__init__(parent)
        self.analysis_type = analysis_type
        self.available_columns = available_columns
        self.setWindowTitle(f"Setup {analysis_type}")
        self.setModal(True)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Analysis description
        desc_group = QGroupBox("Analysis Description")
        desc_layout = QVBoxLayout()
        description_label = QLabel(self.get_analysis_description())
        description_label.setWordWrap(True)
        desc_layout.addWidget(description_label)
        desc_group.setLayout(desc_layout)
        layout.addWidget(desc_group)

        # Parameters
        params_group = QGroupBox("Analysis Parameters")
        self.params_layout = QFormLayout()

        if self.analysis_type == "Descriptive Statistics":
            self.setup_descriptive_stats_ui()
        elif self.analysis_type == "Correlation Analysis":
            self.setup_correlation_ui()
        elif self.analysis_type == "Hypothesis Testing":
            self.setup_hypothesis_ui()
        elif self.analysis_type == "Linear Regression":
            self.setup_regression_ui()
        elif self.analysis_type == "Clustering Analysis":
            self.setup_clustering_ui()

        params_group.setLayout(self.params_layout)
        layout.addWidget(params_group)

        # Buttons
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.setLayout(layout)
        self.resize(500, 400)

    def get_analysis_description(self) -> str:
        """Get description for the analysis type."""
        descriptions = {
            "Descriptive Statistics": "Calculate comprehensive descriptive statistics including mean, median, standard deviation, quartiles, and more for numeric variables.",
            "Correlation Analysis": "Analyze relationships between numeric variables using Pearson, Spearman, or Kendall correlation methods.",
            "Hypothesis Testing": "Perform statistical tests to compare groups (t-tests, ANOVA) or assess relationships.",
            "Linear Regression": "Build linear regression models to understand relationships between variables and make predictions.",
            "Clustering Analysis": "Group similar data points together using algorithms like K-means, DBSCAN, or hierarchical clustering."
        }
        return descriptions.get(self.analysis_type, "Statistical analysis")

    def setup_descriptive_stats_ui(self):
        """Setup UI for descriptive statistics."""
        self.vars_list = QComboBox()
        self.vars_list.addItem("All Numeric Columns")
        self.vars_list.addItem("Select Specific Columns...")
        self.vars_list.addItems(self.available_columns)
        self.params_layout.addRow("Variables:", self.vars_list)

    def setup_correlation_ui(self):
        """Setup UI for correlation analysis."""
        self.corr_method = QComboBox()
        self.corr_method.addItems(["Pearson", "Spearman", "Kendall"])
        self.params_layout.addRow("Method:", self.corr_method)

    def setup_hypothesis_ui(self):
        """Setup UI for hypothesis testing."""
        # Test type
        self.test_type = QComboBox()
        self.test_type.addItems(["T-Test", "Mann-Whitney U", "ANOVA", "Kruskal-Wallis"])
        self.params_layout.addRow("Test Type:", self.test_type)

        # Dependent variable
        self.dep_var = QComboBox()
        self.dep_var.addItem("Select Variable...")
        numeric_cols = [col for col in self.available_columns if col != "Select Variable..."]
        self.dep_var.addItems(numeric_cols)
        self.params_layout.addRow("Dependent Variable:", self.dep_var)

        # Group variable
        self.group_var = QComboBox()
        self.group_var.addItem("Select Group Variable...")
        self.group_var.addItems(self.available_columns)
        self.params_layout.addRow("Group Variable:", self.group_var)

    def setup_regression_ui(self):
        """Setup UI for linear regression."""
        # Dependent variable
        self.dep_var = QComboBox()
        self.dep_var.addItem("Select Dependent Variable...")
        self.dep_var.addItems(self.available_columns)
        self.params_layout.addRow("Dependent Variable:", self.dep_var)

        # Independent variables
        self.indep_vars = QComboBox()
        self.indep_vars.addItem("Select Independent Variables...")
        self.indep_vars.addItems(self.available_columns)
        self.indep_vars.setEditable(False)
        self.params_layout.addRow("Independent Variables:", self.indep_vars)

    def setup_clustering_ui(self):
        """Setup UI for clustering analysis."""
        # Clustering method
        self.cluster_method = QComboBox()
        self.cluster_method.addItems(["K-means", "DBSCAN", "Hierarchical", "Gaussian Mixture"])
        self.params_layout.addRow("Method:", self.cluster_method)

        # Number of clusters (for K-means)
        self.n_clusters = QComboBox()
        self.n_clusters.addItems(["2", "3", "4", "5", "6", "7", "8"])
        self.n_clusters.setCurrentText("3")
        self.params_layout.addRow("Number of Clusters:", self.n_clusters)

        # Variables for clustering
        self.cluster_vars = QComboBox()
        self.cluster_vars.addItem("Select Variables...")
        numeric_cols = [col for col in self.available_columns if col != "Select Variables..."]
        self.cluster_vars.addItems(numeric_cols)
        self.params_layout.addRow("Variables:", self.cluster_vars)

    def get_parameters(self) -> Dict[str, Any]:
        """Get the analysis parameters from the dialog."""
        params = {'analysis_type': self.analysis_type}

        if self.analysis_type == "Descriptive Statistics":
            params['variables'] = self.vars_list.currentText()

        elif self.analysis_type == "Correlation Analysis":
            params['method'] = self.corr_method.currentText().lower()

        elif self.analysis_type == "Hypothesis Testing":
            params['test_type'] = self.test_type.currentText()
            params['dependent_var'] = self.dep_var.currentText()
            params['group_var'] = self.group_var.currentText()

        elif self.analysis_type == "Linear Regression":
            params['dependent_var'] = self.dep_var.currentText()
            params['independent_vars'] = [self.indep_vars.currentText()]

        elif self.analysis_type == "Clustering Analysis":
            params['method'] = self.cluster_method.currentText().lower().replace(' ', '_')
            params['n_clusters'] = int(self.n_clusters.currentText())
            params['variables'] = [self.cluster_vars.currentText()]

        return params


class ReportGenerationDialog(QDialog):
    """Dialog for configuring report generation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generate Analysis Report")
        self.setModal(True)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Report information
        info_group = QGroupBox("Report Information")
        info_layout = QFormLayout()

        self.report_title = QLineEdit("Research Data Analysis Report")
        info_layout.addRow("Report Title:", self.report_title)

        self.author = QLineEdit("Research Data Analyzer")
        info_layout.addRow("Author:", self.author)

        info_group.setLayout(info_layout)
        layout.addWidget(info_group)

        # Content selection
        content_group = QGroupBox("Content to Include")
        content_layout = QVBoxLayout()

        self.include_overview = QCheckBox("Dataset Overview")
        self.include_overview.setChecked(True)
        content_layout.addWidget(self.include_overview)

        self.include_cleaning = QCheckBox("Data Cleaning Summary")
        self.include_cleaning.setChecked(True)
        content_layout.addWidget(self.include_cleaning)

        self.include_analysis = QCheckBox("Statistical Analysis Results")
        self.include_analysis.setChecked(True)
        content_layout.addWidget(self.include_analysis)

        self.include_visualizations = QCheckBox("Visualizations")
        self.include_visualizations.setChecked(True)
        content_layout.addWidget(self.include_visualizations)

        content_group.setLayout(content_layout)
        layout.addWidget(content_group)

        # Output format
        format_group = QGroupBox("Output Format")
        format_layout = QVBoxLayout()

        self.format_combo = QComboBox()
        self.format_combo.addItems(["PDF Document", "Excel Workbook", "Word Document"])
        format_layout.addWidget(self.format_combo)

        format_group.setLayout(format_layout)
        layout.addWidget(format_group)

        # Buttons
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.setLayout(layout)
        self.resize(400, 400)

    def get_report_options(self) -> Dict[str, Any]:
        """Get report generation options."""
        return {
            'title': self.report_title.text(),
            'author': self.author.text(),
            'include_overview': self.include_overview.isChecked(),
            'include_cleaning': self.include_cleaning.isChecked(),
            'include_analysis': self.include_analysis.isChecked(),
            'include_visualizations': self.include_visualizations.isChecked(),
            'format': self.format_combo.currentText()
        }


class ResearchAnalyzerMainWindow(QMainWindow):
    """Main application window for Research Data Analyzer."""

    # Signals for cross-thread communication
    data_loaded = pyqtSignal(pd.DataFrame)
    analysis_completed = pyqtSignal(dict)
    visualization_created = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.current_data: Optional[pd.DataFrame] = None
        self.current_worker: Optional[QThread] = None
        self.analysis_results: Dict[str, Any] = {}
        self.visualizations: Dict[str, Any] = {}

        # Initialize components
        self.data_handler = DataFileHandler()
        self.data_validator = DataValidator()
        self.config_manager = ConfigManager()

        self.init_ui()
        self.setup_connections()
        self.load_settings()

        logger.info("Research Analyzer application started")

    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("Research Data Analyzer v3.0 - Professional Edition")
        self.setGeometry(100, 100, 1400, 900)

        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Create toolbar
        self.create_toolbar()

        # Create main splitter
        main_splitter = QSplitter(Qt.Orientation.Vertical)

        # Data table view (top)
        self.data_table_view = QTableView()
        self.data_table_view.setSortingEnabled(True)
        self.data_table_view.setAlternatingRowColors(True)
        self.data_table_view.horizontalHeader().setStretchLastSection(True)
        main_splitter.addWidget(self.data_table_view)

        # Tab widget for analysis modules (bottom)
        self.main_tabs = QTabWidget()
        self.setup_analysis_tabs()
        main_splitter.addWidget(self.main_tabs)

        # Set splitter proportions (40% table, 60% tabs)
        main_splitter.setSizes([400, 600])

        main_layout.addWidget(main_splitter)

        # Create status bar
        self.create_statusbar()

        # Apply styles
        self.apply_styles()

    def create_toolbar(self):
        """Create the main toolbar."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        # File actions
        self.load_action = QAction("📁 Load Data", self)
        self.load_action.setShortcut("Ctrl+O")
        self.load_action.triggered.connect(self.load_data)
        toolbar.addAction(self.load_action)

        self.save_action = QAction("💾 Save Data", self)
        self.save_action.setShortcut("Ctrl+S")
        self.save_action.triggered.connect(self.save_data)
        self.save_action.setEnabled(False)
        toolbar.addAction(self.save_action)

        toolbar.addSeparator()

        # Analysis actions
        self.analyze_action = QAction("📊 Run Analysis", self)
        self.analyze_action.setShortcut("Ctrl+R")
        self.analyze_action.triggered.connect(self.show_analysis_dialog)
        self.analyze_action.setEnabled(False)
        toolbar.addAction(self.analyze_action)

        self.report_action = QAction("📄 Generate Report", self)
        self.report_action.triggered.connect(self.generate_report)
        self.report_action.setEnabled(False)
        toolbar.addAction(self.report_action)

        toolbar.addSeparator()

        # View actions
        self.overview_action = QAction("📋 Overview", self)
        self.overview_action.triggered.connect(lambda: self.main_tabs.setCurrentIndex(0))
        toolbar.addAction(self.overview_action)

        self.cleaning_action = QAction("🧹 Cleaning", self)
        self.cleaning_action.triggered.connect(lambda: self.main_tabs.setCurrentIndex(1))
        toolbar.addAction(self.cleaning_action)

        self.viz_action = QAction("📈 Visualizations", self)
        self.viz_action.triggered.connect(lambda: self.main_tabs.setCurrentIndex(2))
        toolbar.addAction(self.viz_action)

        toolbar.addSeparator()

        # Memory usage display
        self.memory_label = QLabel("Memory: --")
        self.memory_label.setStyleSheet("QLabel { background-color: #f0f0f0; padding: 2px; border: 1px solid #ccc; }")
        toolbar.addWidget(self.memory_label)

    def setup_analysis_tabs(self):
        """Setup the main analysis tabs."""
        # Data Overview Tab
        self.overview_widget = DataOverviewWidget(self)
        self.main_tabs.addTab(self.overview_widget, "📊 Overview")

        # Data Cleaning Tab
        self.cleaning_widget = DataCleaningWidget(self)
        self.main_tabs.addTab(self.cleaning_widget, "🧹 Data Cleaning")

        # Visualization Tab
        self.visualization_widget = VisualizationWidget(self)
        self.main_tabs.addTab(self.visualization_widget, "📈 Visualizations")

        # Analysis Results Tab
        self.results_widget = self.create_results_widget()
        self.main_tabs.addTab(self.results_widget, "📋 Analysis Results")

    def create_results_widget(self) -> QWidget:
        """Create the analysis results widget."""
        widget = QWidget()
        layout = QVBoxLayout()

        # Results display area
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(QFont("Courier", 9))
        layout.addWidget(self.results_text)

        # Export results button
        self.export_results_btn = QPushButton("Export Results")
        self.export_results_btn.clicked.connect(self.export_analysis_results)
        self.export_results_btn.setEnabled(False)
        layout.addWidget(self.export_results_btn)

        widget.setLayout(layout)
        return widget

    def create_statusbar(self):
        """Create the status bar."""
        self.status_bar = QStatusBar()

        # Status label
        self.status_label = QLabel("Ready to load data")
        self.status_bar.addWidget(self.status_label)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(200)
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

        # Row count label
        self.row_count_label = QLabel("Rows: 0")
        self.status_bar.addPermanentWidget(self.row_count_label)

        # Column count label
        self.column_count_label = QLabel("Columns: 0")
        self.status_bar.addPermanentWidget(self.column_count_label)

        self.setStatusBar(self.status_bar)

    def apply_styles(self):
        """Apply application styles."""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QTabWidget::pane {
                border: 1px solid #c0c0c0;
                background-color: white;
            }
            QTabBar::tab {
                background-color: #e0e0e0;
                padding: 8px 12px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: white;
                border-bottom: 2px solid #0078d7;
            }
            QGroupBox {
                font-weight: bold;
                border: 1px solid #c0c0c0;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
        """)

    def setup_connections(self):
        """Setup signal connections."""
        # Connect worker signals
        self.data_loaded.connect(self.on_data_loaded)
        self.analysis_completed.connect(self.on_analysis_completed)
        self.visualization_created.connect(self.on_visualization_created)

        # Setup memory update timer
        self.memory_timer = QTimer()
        self.memory_timer.timeout.connect(self.update_memory_display)
        self.memory_timer.start(3000)  # Update every 3 seconds

    def load_settings(self):
        """Load application settings."""
        self.config_manager.load_config()

        # Apply UI configuration
        ui_config = self.config_manager.ui_config
        self.resize(ui_config.window_width, ui_config.window_height)

    def save_settings(self):
        """Save application settings."""
        self.config_manager.save_config()

    def load_data(self):
        """Load data file using background worker."""
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Operation Running", "Please wait for the current operation to finish.")
            return

        file_path, selected_filter = QFileDialog.getOpenFileName(
            self,
            "Open Data File",
            "",
            "Data Files (*.csv *.xlsx *.xls *.parquet *.feather);;All Files (*)"
        )

        if file_path:
            logger.info(f"Loading file: {file_path}")
            # Extract file type from path
            file_type = Path(file_path).suffix.lower()
            self.start_worker('data_loading', file_path, file_type)


    def save_data(self):
        """Save current data to file."""
        if self.current_data is None:
            QMessageBox.warning(self, "No Data", "No data loaded to save.")
            return

        file_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Data",
            "data_export.csv",
            "CSV Files (*.csv);;Excel Files (*.xlsx);;Parquet Files (*.parquet)"
        )

        if file_path:
            try:
                if file_path.endswith('.csv'):
                    self.current_data.to_csv(file_path, index=False)
                elif file_path.endswith('.xlsx'):
                    self.current_data.to_excel(file_path, index=False)
                elif file_path.endswith('.parquet'):
                    self.current_data.to_parquet(file_path, index=False)

                QMessageBox.information(self, "Success", f"Data saved to:\n{file_path}")

            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"Failed to save data: {str(e)}")

    def show_analysis_dialog(self):
        """Show analysis setup dialog."""
        if self.current_data is None:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        available_columns = self.current_data.columns.tolist()

        dialog = AnalysisSetupDialog("Descriptive Statistics", available_columns, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            params = dialog.get_parameters()
            self.run_analysis(params)

    def run_analysis(self, params: Dict[str, Any]):
        """Run analysis with given parameters."""
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Operation Running", "Please wait for the current operation to finish.")
            return

        analysis_type = params.get('analysis_type')
        worker_type = self.get_worker_type(analysis_type)

        self.start_worker(worker_type, self.current_data, **params)

    def get_worker_type(self, analysis_type: str) -> str:
        """Get worker type for analysis type."""
        worker_map = {
            "Descriptive Statistics": "statistical_analysis",
            "Correlation Analysis": "statistical_analysis",
            "Hypothesis Testing": "statistical_analysis",
            "Linear Regression": "statistical_analysis",
            "Clustering Analysis": "advanced_analysis"
        }
        return worker_map.get(analysis_type, "statistical_analysis")

    def start_worker(self, worker_type: str, *args, **kwargs):
        """Start a background worker."""
        if self.current_worker and self.current_worker.isRunning():
            self.current_worker.cancel()
            self.current_worker.wait(1000)

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        if worker_type == 'data_loading':
            self.current_worker = DataLoadWorker(*args, **kwargs)
            self.current_worker.task_finished.connect(self.on_data_load_finished)

        elif worker_type == 'data_processing':
            self.current_worker = DataProcessingWorker(*args, **kwargs)
            self.current_worker.task_finished.connect(self.on_data_processing_finished)

        elif worker_type == 'statistical_analysis':
            self.current_worker = StatisticalAnalysisWorker(*args, **kwargs)
            self.current_worker.task_finished.connect(self.on_analysis_finished)

        elif worker_type == 'advanced_analysis':
            self.current_worker = AdvancedAnalysisWorker(*args, **kwargs)
            self.current_worker.task_finished.connect(self.on_analysis_finished)

        elif worker_type == 'visualization':
            self.current_worker = VisualizationWorker(*args, **kwargs)
            self.current_worker.task_finished.connect(self.on_visualization_finished)

        elif worker_type == 'report_generation':
            self.current_worker = ReportGenerationWorker(*args, **kwargs)
            self.current_worker.task_finished.connect(self.on_report_generated)

        # Connect common signals
        if self.current_worker:
            self.current_worker.progress_updated.connect(self.progress_bar.setValue)
            self.current_worker.message_updated.connect(self.status_label.setText)
            self.current_worker.error_occurred.connect(self.on_worker_error)
            self.current_worker.warning_issued.connect(self.on_worker_warning)

            self.current_worker.start()

    def on_data_load_finished(self, results: Dict[str, Any]):
        """Handle data loading completion."""
        self.current_data = results['dataframe']
        self.data_loaded.emit(self.current_data)
        self.worker_finished("Data loaded successfully")

    def on_data_processing_finished(self, results: Dict[str, Any]):
        """Handle data processing completion."""
        self.current_data = results['dataframe']
        self.update_data_views()
        self.worker_finished("Data processing completed")

    def on_analysis_finished(self, results: Dict[str, Any]):
        """Handle analysis completion."""
        analysis_type = results.get('analysis_type', 'Unknown')
        self.analysis_results[analysis_type] = results
        self.analysis_completed.emit(results)
        self.worker_finished(f"Analysis completed: {analysis_type}")

    def on_visualization_finished(self, results: Dict[str, Any]):
        """Handle visualization completion."""
        plot_type = results.get('plot_type', 'Unknown')
        self.visualizations[plot_type] = results
        self.visualization_created.emit(results)
        self.worker_finished(f"Visualization created: {plot_type}")

    def on_report_generated(self, results: Dict[str, Any]):
        """Handle report generation completion."""
        output_file = results.get('output_file')
        self.worker_finished(f"Report generated: {output_file}")
        QMessageBox.information(self, "Report Generated", f"Report successfully saved to:\n{output_file}")

    def on_worker_error(self, error_msg: str):
        """Handle worker errors."""
        self.worker_finished("Operation failed")
        QMessageBox.critical(self, "Error", error_msg)
        logger.error(f"Worker error: {error_msg}")

    def on_worker_warning(self, warning_msg: str):
        """Handle worker warnings."""
        QMessageBox.warning(self, "Warning", warning_msg)
        logger.warning(f"Worker warning: {warning_msg}")

    def worker_finished(self, message: str):
        """Cleanup after worker finishes."""
        self.progress_bar.setVisible(False)
        self.status_label.setText(message)
        self.current_worker = None

    def on_data_loaded(self, df: pd.DataFrame):
        """Handle data loaded signal."""
        self.update_data_views()
        self.save_action.setEnabled(True)
        self.analyze_action.setEnabled(True)
        self.report_action.setEnabled(True)

        # Update memory display
        self.update_memory_display()

    def on_analysis_completed(self, results: Dict[str, Any]):
        """Handle analysis completed signal."""
        # Display results in results tab
        self.display_analysis_results(results)
        self.export_results_btn.setEnabled(True)

        # Switch to results tab
        self.main_tabs.setCurrentIndex(3)

    def on_visualization_created(self, results: Dict[str, Any]):
        """Handle visualization created signal."""
        # Visualization widget handles its own updates
        pass

    def update_data_views(self):
        """Update all data-dependent views."""
        if self.current_data is None:
            self.clear_data_views()
            return

        # Update data table
        model = PandasTableModel(self.current_data)
        self.data_table_view.setModel(model)

        # Update overview widget
        self.overview_widget.update_data(self.current_data)

        # Update cleaning widget columns
        self.cleaning_widget.update_columns(self.current_data)

        # Update visualization widget columns
        self.visualization_widget.update_columns(self.current_data)

        # Update status bar counts
        self.update_status_counts()

    def clear_data_views(self):
        """Clear all data views."""
        self.data_table_view.setModel(None)
        self.overview_widget.update_data(None)
        self.cleaning_widget.update_columns(pd.DataFrame())
        self.visualization_widget.update_columns(pd.DataFrame())
        self.status_label.setText("No data loaded")
        self.row_count_label.setText("Rows: 0")
        self.column_count_label.setText("Columns: 0")
        self.memory_label.setText("Memory: --")

    def update_status_counts(self):
        """Update row and column counts in status bar."""
        if self.current_data is not None:
            rows = self.current_data.shape[0]
            cols = self.current_data.shape[1]
            self.row_count_label.setText(f"Rows: {rows:,}")
            self.column_count_label.setText(f"Columns: {cols:,}")

    def update_memory_display(self):
        """Update memory usage display."""
        if self.current_data is not None:
            memory_mb = self.current_data.memory_usage(deep=True).sum() / 1024 ** 2
            self.memory_label.setText(f"Memory: {memory_mb:.1f} MB")

    def display_analysis_results(self, results: Dict[str, Any]):
        """Display analysis results in the results tab."""
        analysis_type = results.get('analysis_type', 'Unknown Analysis')

        result_text = f"=== {analysis_type.upper()} RESULTS ===\n"
        result_text += f"Generated: {results.get('timestamp', 'Unknown')}\n\n"

        if analysis_type == 'descriptive_statistics':
            result_text += self.format_descriptive_results(results)
        elif analysis_type == 'correlation_analysis':
            result_text += self.format_correlation_results(results)
        elif 'regression' in analysis_type:
            result_text += self.format_regression_results(results)
        else:
            result_text += str(results)

        self.results_text.setText(result_text)

    def format_descriptive_results(self, results: Dict[str, Any]) -> str:
        """Format descriptive statistics results."""
        formatted = ""
        for var, stats in results.items():
            if var in ['analysis_type', 'timestamp']:
                continue
            formatted += f"Variable: {var}\n"
            formatted += f"  N: {stats.get('n', 'N/A'):,}\n"
            formatted += f"  Mean: {stats.get('mean', 'N/A'):.4f}\n"
            formatted += f"  Std: {stats.get('std', 'N/A'):.4f}\n"
            formatted += f"  Min: {stats.get('min', 'N/A'):.4f}\n"
            formatted += f"  Max: {stats.get('max', 'N/A'):.4f}\n"
            formatted += f"  Median: {stats.get('median', 'N/A'):.4f}\n\n"
        return formatted

    def format_correlation_results(self, results: Dict[str, Any]) -> str:
        """Format correlation analysis results."""
        formatted = f"Correlation Method: {results.get('method', 'N/A')}\n\n"

        if 'significant_correlations' in results:
            sig_corrs = results['significant_correlations']
            formatted += f"Significant Correlations (p < 0.05): {len(sig_corrs)}\n"
            for corr in sig_corrs[:10]:  # Show first 10
                formatted += f"  {corr['variable1']} - {corr['variable2']}: {corr['correlation']:.3f} (p={corr['p_value']:.3e})\n"

        return formatted

    def format_regression_results(self, results: Dict[str, Any]) -> str:
        """Format regression analysis results."""
        formatted = f"Regression Type: {results.get('method', 'N/A')}\n"

        if 'rsquared' in results:
            formatted += f"R-squared: {results['rsquared']:.4f}\n"
        if 'coefficients' in results:
            formatted += "\nCoefficients:\n"
            for var, coef in results['coefficients'].items():
                formatted += f"  {var}: {coef:.4f}\n"

        return formatted

    def export_analysis_results(self):
        """Export analysis results to file."""
        if not self.analysis_results:
            QMessageBox.warning(self, "No Results", "No analysis results to export.")
            return

        file_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Analysis Results",
            "analysis_results.txt",
            "Text Files (*.txt);;CSV Files (*.csv)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.results_text.toPlainText())
                QMessageBox.information(self, "Success", f"Results exported to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export results: {str(e)}")

    def generate_report(self):
        """Generate comprehensive analysis report."""
        if self.current_data is None:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        dialog = ReportGenerationDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            options = dialog.get_report_options()
            self.prepare_and_generate_report(options)

    def prepare_and_generate_report(self, options: Dict[str, Any]):
        """Prepare content and generate the report."""
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Operation Running", "Please wait for the current operation to finish.")
            return

        # Collect all available data for the report
        report_data = {
            'dataframe': self.current_data,
            'analysis_results': self.analysis_results,
            'visualizations': self.visualizations,
            'options': options
        }

        # Add overview statistics if available
        if hasattr(self.overview_widget, 'get_summary_stats'):
            report_data['overview_stats'] = self.overview_widget.get_summary_stats()

        # Add cleaning information if available
        if hasattr(self.cleaning_widget, 'get_cleaning_summary'):
            report_data['cleaning_summary'] = self.cleaning_widget.get_cleaning_summary()

        self.start_worker('report_generation', report_data)

    def closeEvent(self, event):
        """Handle application close event."""
        # Stop any running workers
        if self.current_worker and self.current_worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Operation Running",
                "A background operation is still running. Are you sure you want to quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.No:
                event.ignore()
                return

            self.current_worker.cancel()
            self.current_worker.wait(2000)  # Wait up to 2 seconds

        # Save settings
        self.save_settings()

        # Clean up resources
        self.cleanup_resources()

        logger.info("Research Analyzer application closed")
        event.accept()

    def cleanup_resources(self):
        """Clean up application resources."""
        # Clear large data structures
        self.current_data = None
        self.analysis_results.clear()
        self.visualizations.clear()

        # Stop timers
        if hasattr(self, 'memory_timer'):
            self.memory_timer.stop()

    def show_about_dialog(self):
        """Show about dialog."""
        about_text = """
                <h2>Research Data Analyzer v3.0</h2>
                <p><b>Professional Edition</b></p>
                <p>A comprehensive tool for statistical analysis and visualization of research data.</p>
                <p>Features include:</p>
                <ul>
                    <li>Multi-format data loading (CSV, Excel, Parquet, Feather)</li>
                    <li>Interactive data cleaning and preprocessing</li>
                    <li>Advanced statistical analysis</li>
                    <li>Professional data visualization</li>
                    <li>Automated report generation</li>
                </ul>
                <p>Built with PyQt6 and pandas for robust, professional-grade data analysis.</p>
                """

        QMessageBox.about(self, "About Research Data Analyzer", about_text)

    def show_help(self):
        """Show help documentation."""
        help_text = """
                <h3>Research Data Analyzer - Quick Start Guide</h3>

                <h4>1. Loading Data</h4>
                <ul>
                    <li>Use <b>File → Load Data</b> or click the 📁 button</li>
                    <li>Supported formats: CSV, Excel (.xlsx, .xls), Parquet, Feather</li>
                    <li>Data is automatically validated and previewed</li>
                </ul>

                <h4>2. Data Overview</h4>
                <ul>
                    <li>View dataset structure and basic statistics</li>
                    <li>Check data types and missing values</li>
                    <li>Identify potential data quality issues</li>
                </ul>

                <h4>3. Data Cleaning</h4>
                <ul>
                    <li>Handle missing values (remove, impute)</li>
                    <li>Fix data type issues</li>
                    <li>Remove duplicates and outliers</li>
                    <li>Standardize and normalize data</li>
                </ul>

                <h4>4. Statistical Analysis</h4>
                <ul>
                    <li>Descriptive statistics</li>
                    <li>Correlation analysis</li>
                    <li>Hypothesis testing</li>
                    <li>Regression analysis</li>
                    <li>Clustering analysis</li>
                </ul>

                <h4>5. Visualization</h4>
                <ul>
                    <li>Create various plot types (scatter, line, bar, histogram, etc.)</li>
                    <li>Customize appearance and styling</li>
                    <li>Export visualizations as images</li>
                </ul>

                <h4>6. Report Generation</h4>
                <ul>
                    <li>Generate comprehensive analysis reports</li>
                    <li>Multiple output formats (PDF, Excel, Word)</li>
                    <li>Customizable content and styling</li>
                </ul>

                <p><i>For detailed documentation, please refer to the user manual.</i></p>
                """

        dialog = QDialog(self)
        dialog.setWindowTitle("Help - Research Data Analyzer")
        dialog.resize(600, 500)

        layout = QVBoxLayout()

        # Help text area
        text_edit = QTextEdit()
        text_edit.setHtml(help_text)
        text_edit.setReadOnly(True)
        layout.addWidget(text_edit)

        # Close button
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)

        dialog.setLayout(layout)
        dialog.exec()

    def create_context_menu(self, position):
        """Create context menu for data table."""
        if self.current_data is None:
            return

        menu = QMenu(self)

        # Copy action
        copy_action = QAction("Copy Selected Data", self)
        copy_action.triggered.connect(self.copy_table_selection)
        menu.addAction(copy_action)

        # Export selection action
        export_action = QAction("Export Selection...", self)
        export_action.triggered.connect(self.export_table_selection)
        menu.addAction(export_action)

        menu.addSeparator()

        # Quick analysis actions
        if self.data_table_view.selectionModel().hasSelection():
            stats_action = QAction("Quick Stats for Selection", self)
            stats_action.triggered.connect(self.quick_stats_selection)
            menu.addAction(stats_action)

        menu.exec(self.data_table_view.mapToGlobal(position))

    def copy_table_selection(self):
        """Copy selected table data to clipboard."""
        selection = self.data_table_view.selectionModel().selection()
        if not selection.isEmpty():
            model = self.data_table_view.model()
            rows = set()
            cols = set()

            for index in selection.indexes():
                rows.add(index.row())
                cols.add(index.column())

            # Get data as tab-separated values
            data_lines = []
            for row in sorted(rows):
                row_data = []
                for col in sorted(cols):
                    index = model.index(row, col)
                    row_data.append(model.data(index))
                data_lines.append("\t".join(map(str, row_data)))

            QApplication.clipboard().setText("\n".join(data_lines))

    def export_table_selection(self):
        """Export selected table data to file."""
        selection = self.data_table_view.selectionModel().selection()
        if not selection.isEmpty():
            file_path, selected_filter = QFileDialog.getSaveFileName(
                self,
                "Export Selection",
                "table_selection.csv",
                "CSV Files (*.csv);;Excel Files (*.xlsx);;Text Files (*.txt)"
            )

            if file_path:
                try:
                    model = self.data_table_view.model()
                    rows = set()
                    cols = set()

                    for index in selection.indexes():
                        rows.add(index.row())
                        cols.add(index.column())

                    # Create DataFrame from selection
                    selected_data = []
                    for row in sorted(rows):
                        row_data = {}
                        for col in sorted(cols):
                            index = model.index(row, col)
                            header = model.headerData(col, Qt.Orientation.Horizontal)
                            row_data[header] = model.data(index)
                        selected_data.append(row_data)

                    df = pd.DataFrame(selected_data)

                    if file_path.endswith('.csv'):
                        df.to_csv(file_path, index=False)
                    elif file_path.endswith('.xlsx'):
                        df.to_excel(file_path, index=False)
                    else:
                        df.to_csv(file_path, sep='\t', index=False)

                    QMessageBox.information(self, "Success", f"Selection exported to:\n{file_path}")

                except Exception as e:
                    QMessageBox.critical(self, "Export Error", f"Failed to export selection: {str(e)}")

    def quick_stats_selection(self):
        """Show quick statistics for selected data."""
        selection = self.data_table_view.selectionModel().selection()
        if not selection.isEmpty():
            model = self.data_table_view.model()
            numeric_values = []

            for index in selection.indexes():
                value = model.data(index, Qt.ItemDataRole.DisplayRole)
                try:
                    numeric_value = float(value.replace(',', ''))
                    numeric_values.append(numeric_value)
                except (ValueError, AttributeError):
                    continue

            if numeric_values:
                stats_df = pd.Series(numeric_values).describe()
                stats_text = "Quick Statistics for Selection:\n\n"
                stats_text += f"Count: {stats_df['count']:,}\n"
                stats_text += f"Mean: {stats_df['mean']:.4f}\n"
                stats_text += f"Std: {stats_df['std']:.4f}\n"
                stats_text += f"Min: {stats_df['min']:.4f}\n"
                stats_text += f"25%: {stats_df['25%']:.4f}\n"
                stats_text += f"50%: {stats_df['50%']:.4f}\n"
                stats_text += f"75%: {stats_df['75%']:.4f}\n"
                stats_text += f"Max: {stats_df['max']:.4f}\n"

                QMessageBox.information(self, "Quick Statistics", stats_text)
            else:
                QMessageBox.information(self, "Quick Statistics", "No numeric values in selection.")

    def toggle_fullscreen(self):
        """Toggle fullscreen mode."""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def keyPressEvent(self, event):
        """Handle key press events."""
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key.Key_F1:
            self.show_help()
        elif event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_Q:
            self.close()
        else:
            super().keyPressEvent(event)

    def showEvent(self, event):
        """Handle show event."""
        super().showEvent(event)
        logger.debug("Main window shown")

    def hideEvent(self, event):
        """Handle hide event."""
        super().hideEvent(event)
        logger.debug("Main window hidden")


def main():
    """Main application entry point."""
    # Create application instance
    app = QApplication(sys.argv)
    app.setApplicationName("Research Data Analyzer")
    app.setApplicationVersion("3.0.0")
    app.setOrganizationName("Research Analytics")

    # Set application style
    app.setStyle('Fusion')

    # Create and show main window
    window = ResearchAnalyzerMainWindow()
    window.show()

    # Execute application
    try:
        return app.exec()
    except Exception as e:
        logger.critical(f"Application crashed: {str(e)}", exc_info=True)
        QMessageBox.critical(
            None,
            "Fatal Error",
            f"The application encountered a fatal error and must close:\n\n{str(e)}\n\nPlease check the log file for details."
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())