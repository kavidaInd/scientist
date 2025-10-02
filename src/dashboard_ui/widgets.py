import logging
from typing import Dict, Any

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit, QSpinBox,
    QCheckBox, QGroupBox,
    QTabWidget, QScrollArea, QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QFileDialog
)

from ..data_loading.data_validation import DataValidator
from ..preprocessing.cleaning import DataCleaner, MissingValueStrategy
from ..preprocessing.transformations import DataTransformer, TransformationType
from ..utils.helpers import DataHelpers
from ..visualization.plots import PublicationPlotter

logger = logging.getLogger(__name__)


class DataOverviewWidget(QWidget):
    """Widget for displaying dataset overview and summary statistics."""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.data_validator = DataValidator()
        self.init_ui()

    def init_ui(self):
        """Initialize the user interface."""
        layout = QVBoxLayout()

        # Create scroll area for large content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)

        # Dataset Overview Group
        overview_group = QGroupBox("Dataset Overview")
        overview_layout = QVBoxLayout()
        self.overview_text = QTextEdit()
        self.overview_text.setMaximumHeight(200)
        self.overview_text.setReadOnly(True)
        self.overview_text.setFont(QFont("Courier", 9))
        overview_layout.addWidget(self.overview_text)
        overview_group.setLayout(overview_layout)
        content_layout.addWidget(overview_group)

        # Data Quality Group
        quality_group = QGroupBox("Data Quality Report")
        quality_layout = QVBoxLayout()
        self.quality_text = QTextEdit()
        self.quality_text.setMaximumHeight(200)
        self.quality_text.setReadOnly(True)
        self.quality_text.setFont(QFont("Courier", 9))
        quality_layout.addWidget(self.quality_text)
        quality_group.setLayout(quality_layout)
        content_layout.addWidget(quality_group)

        # Summary Statistics Group
        stats_group = QGroupBox("Summary Statistics")
        stats_layout = QVBoxLayout()
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setFont(QFont("Courier", 9))
        stats_layout.addWidget(self.stats_text)
        stats_group.setLayout(stats_layout)
        content_layout.addWidget(stats_group)

        # Column Information Group
        columns_group = QGroupBox("Column Information")
        columns_layout = QVBoxLayout()
        self.columns_table = QTableWidget()
        self.columns_table.setColumnCount(5)
        self.columns_table.setHorizontalHeaderLabels([
            "Column", "Data Type", "Missing", "Unique", "Sample"
        ])
        columns_layout.addWidget(self.columns_table)
        columns_group.setLayout(columns_layout)
        content_layout.addWidget(columns_group)

        content_layout.addStretch()
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)
        self.setLayout(layout)

    def update_data(self, df: pd.DataFrame):
        """Update widget with new data."""
        if df is None or df.empty:
            self.clear_display()
            return

        try:
            # Basic overview
            self.update_overview(df)

            # Quality report
            self.update_quality_report(df)

            # Summary statistics
            self.update_summary_stats(df)

            # Column information
            self.update_column_info(df)

        except Exception as e:
            logger.error(f"Error updating data overview: {str(e)}")
            self.overview_text.setText(f"Error: {str(e)}")

    def update_overview(self, df: pd.DataFrame):
        """Update dataset overview information."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        datetime_cols = df.select_dtypes(include=['datetime64']).columns

        # Memory usage
        total_memory = df.memory_usage(deep=True).sum() / 1024 ** 2
        numeric_memory = df[numeric_cols].memory_usage(deep=True).sum() / 1024 ** 2
        categorical_memory = df[categorical_cols].memory_usage(deep=True).sum() / 1024 ** 2

        overview_text = f"""
Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]:,} columns

Column Types:
- Numeric:      {len(numeric_cols):>3} ({numeric_memory:>6.1f} MB)
- Categorical:  {len(categorical_cols):>3} ({categorical_memory:>6.1f} MB)
- DateTime:     {len(datetime_cols):>3}

Total Memory: {total_memory:.2f} MB

First 5 Columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}
"""
        self.overview_text.setText(overview_text.strip())

    def update_quality_report(self, df: pd.DataFrame):
        """Update data quality report."""
        quality_report = self.data_validator.get_quality_report(df)
        self.quality_text.setText(quality_report)

    def update_summary_stats(self, df: pd.DataFrame):
        """Update summary statistics."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) > 0:
            stats_df = df[numeric_cols].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(4)
            stats_text = stats_df.to_string()
        else:
            stats_text = "No numeric columns for statistical summary"

        self.stats_text.setText(stats_text)

    def update_column_info(self, df: pd.DataFrame):
        """Update column information table."""
        self.columns_table.setRowCount(len(df.columns))

        for i, col in enumerate(df.columns):
            # Column name
            self.columns_table.setItem(i, 0, QTableWidgetItem(str(col)))

            # Data type
            dtype = str(df[col].dtype)
            self.columns_table.setItem(i, 1, QTableWidgetItem(dtype))

            # Missing values
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            missing_text = f"{missing_count:,} ({missing_pct:.1f}%)"
            self.columns_table.setItem(i, 2, QTableWidgetItem(missing_text))

            # Unique values
            unique_count = df[col].nunique()
            self.columns_table.setItem(i, 3, QTableWidgetItem(f"{unique_count:,}"))

            # Sample value
            sample_val = df[col].iloc[0] if len(df) > 0 else "N/A"
            sample_text = str(sample_val)[:50]  # Limit length
            self.columns_table.setItem(i, 4, QTableWidgetItem(sample_text))

        # Resize columns to content
        self.columns_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

    def clear_display(self):
        """Clear all displays."""
        self.overview_text.clear()
        self.quality_text.clear()
        self.stats_text.clear()
        self.columns_table.setRowCount(0)


class DataCleaningWidget(QWidget):
    """Widget for data cleaning operations."""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.data_cleaner = DataCleaner()
        self.data_transformer = DataTransformer()
        self.init_ui()

    def init_ui(self):
        """Initialize the user interface."""
        layout = QVBoxLayout()

        # Create tab widget for different cleaning operations
        self.tabs = QTabWidget()

        # Missing Values Tab
        self.missing_tab = self.create_missing_values_tab()
        self.tabs.addTab(self.missing_tab, "Missing Values")

        # Data Types Tab
        self.types_tab = self.create_data_types_tab()
        self.tabs.addTab(self.types_tab, "Data Types")

        # Transformations Tab
        self.transform_tab = self.create_transformations_tab()
        self.tabs.addTab(self.transform_tab, "Transformations")

        # Utilities Tab
        self.utils_tab = self.create_utilities_tab()
        self.tabs.addTab(self.utils_tab, "Utilities")

        layout.addWidget(self.tabs)
        self.setLayout(layout)

    def create_missing_values_tab(self) -> QWidget:
        """Create missing values handling tab."""
        widget = QWidget()
        layout = QVBoxLayout()

        # Column selection
        col_group = QGroupBox("Column Selection")
        col_layout = QHBoxLayout()
        self.missing_col_combo = QComboBox()
        self.missing_col_combo.addItem("All Columns")
        self.missing_col_combo.addItem("Select Specific Columns...")
        col_layout.addWidget(QLabel("Columns:"))
        col_layout.addWidget(self.missing_col_combo)
        col_group.setLayout(col_layout)
        layout.addWidget(col_group)

        # Method selection
        method_group = QGroupBox("Handling Method")
        method_layout = QFormLayout()

        self.missing_method_combo = QComboBox()
        self.missing_method_combo.addItems([
            "Drop Rows", "Fill with Mean", "Fill with Median",
            "Fill with Mode", "Fill with Custom Value",
            "Forward Fill", "Backward Fill", "Interpolate"
        ])
        method_layout.addRow("Method:", self.missing_method_combo)

        self.custom_value_input = QLineEdit()
        self.custom_value_input.setPlaceholderText("Enter custom value...")
        self.custom_value_input.setEnabled(False)
        method_layout.addRow("Custom Value:", self.custom_value_input)

        # Connect signal to enable/disable custom value input
        self.missing_method_combo.currentTextChanged.connect(
            lambda text: self.custom_value_input.setEnabled("Custom" in text)
        )

        method_group.setLayout(method_layout)
        layout.addWidget(method_group)

        # Action buttons
        button_layout = QHBoxLayout()
        self.preview_missing_btn = QPushButton("Preview")
        self.preview_missing_btn.clicked.connect(self.preview_missing_handling)
        button_layout.addWidget(self.preview_missing_btn)

        self.apply_missing_btn = QPushButton("Apply")
        self.apply_missing_btn.clicked.connect(self.apply_missing_handling)
        button_layout.addWidget(self.apply_missing_btn)

        layout.addLayout(button_layout)
        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_data_types_tab(self) -> QWidget:
        """Create data type conversion tab."""
        widget = QWidget()
        layout = QVBoxLayout()

        # Column selection
        col_group = QGroupBox("Column Selection")
        col_layout = QFormLayout()
        self.type_col_combo = QComboBox()
        col_layout.addRow("Column:", self.type_col_combo)
        col_group.setLayout(col_layout)
        layout.addWidget(col_group)

        # Target type selection
        type_group = QGroupBox("Target Type")
        type_layout = QFormLayout()

        self.target_type_combo = QComboBox()
        self.target_type_combo.addItems([
            "Numeric", "DateTime", "Category", "String"
        ])
        type_layout.addRow("Convert To:", self.target_type_combo)

        type_group.setLayout(type_layout)
        layout.addWidget(type_group)

        # Action buttons
        button_layout = QHBoxLayout()
        self.preview_type_btn = QPushButton("Preview")
        self.preview_type_btn.clicked.connect(self.preview_type_conversion)
        button_layout.addWidget(self.preview_type_btn)

        self.apply_type_btn = QPushButton("Apply")
        self.apply_type_btn.clicked.connect(self.apply_type_conversion)
        button_layout.addWidget(self.apply_type_btn)

        layout.addLayout(button_layout)
        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_transformations_tab(self) -> QWidget:
        """Create data transformations tab."""
        widget = QWidget()
        layout = QVBoxLayout()

        # Column selection
        col_group = QGroupBox("Column Selection")
        col_layout = QFormLayout()
        self.transform_col_combo = QComboBox()
        col_layout.addRow("Numeric Column:", self.transform_col_combo)
        col_group.setLayout(col_layout)
        layout.addWidget(col_group)

        # Transformation selection
        transform_group = QGroupBox("Transformation")
        transform_layout = QFormLayout()

        self.transform_method_combo = QComboBox()
        self.transform_method_combo.addItems([
            "Log Transformation", "Log1p Transformation", "Square Root",
            "Square", "Z-Score Normalization", "Min-Max Scaling",
            "Robust Scaling", "Binning"
        ])
        transform_layout.addRow("Method:", self.transform_method_combo)

        # Parameters for specific transformations
        self.bins_spinbox = QSpinBox()
        self.bins_spinbox.setRange(2, 100)
        self.bins_spinbox.setValue(10)
        self.bins_spinbox.setEnabled(False)
        transform_layout.addRow("Number of Bins:", self.bins_spinbox)

        # Connect signal to enable/disable parameters
        self.transform_method_combo.currentTextChanged.connect(
            lambda text: self.bins_spinbox.setEnabled("Binning" in text)
        )

        transform_group.setLayout(transform_layout)
        layout.addWidget(transform_group)

        # Action buttons
        button_layout = QHBoxLayout()
        self.preview_transform_btn = QPushButton("Preview")
        self.preview_transform_btn.clicked.connect(self.preview_transformation)
        button_layout.addWidget(self.preview_transform_btn)

        self.apply_transform_btn = QPushButton("Apply")
        self.apply_transform_btn.clicked.connect(self.apply_transformation)
        button_layout.addWidget(self.apply_transform_btn)

        layout.addLayout(button_layout)
        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def create_utilities_tab(self) -> QWidget:
        """Create utilities tab."""
        widget = QWidget()
        layout = QVBoxLayout()

        # Utility operations group
        utils_group = QGroupBox("Utility Operations")
        utils_layout = QVBoxLayout()

        self.remove_duplicates_btn = QPushButton("Remove Duplicate Rows")
        self.remove_duplicates_btn.clicked.connect(self.remove_duplicates)
        utils_layout.addWidget(self.remove_duplicates_btn)

        self.optimize_memory_btn = QPushButton("Optimize Memory Usage")
        self.optimize_memory_btn.clicked.connect(self.optimize_memory)
        utils_layout.addWidget(self.optimize_memory_btn)

        self.extract_dates_btn = QPushButton("Extract Date Features")
        self.extract_dates_btn.clicked.connect(self.extract_date_features)
        utils_layout.addWidget(self.extract_dates_btn)

        self.remove_constants_btn = QPushButton("Remove Constant Columns")
        self.remove_constants_btn.clicked.connect(self.remove_constant_columns)
        utils_layout.addWidget(self.remove_constants_btn)

        utils_group.setLayout(utils_layout)
        layout.addWidget(utils_group)

        # Cleaning history group
        history_group = QGroupBox("Cleaning History")
        history_layout = QVBoxLayout()
        self.cleaning_history_text = QTextEdit()
        self.cleaning_history_text.setReadOnly(True)
        self.cleaning_history_text.setMaximumHeight(200)
        history_layout.addWidget(self.cleaning_history_text)
        history_group.setLayout(history_layout)
        layout.addWidget(history_group)

        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def update_columns(self, df: pd.DataFrame):
        """Update column combo boxes with current data columns."""
        if df is None or df.empty:
            return

        columns = df.columns.tolist()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Update missing values column combo
        self.missing_col_combo.clear()
        self.missing_col_combo.addItem("All Columns")
        self.missing_col_combo.addItem("Select Specific Columns...")
        self.missing_col_combo.addItems(columns)

        # Update type conversion column combo
        self.type_col_combo.clear()
        self.type_col_combo.addItems(columns)

        # Update transformations column combo (numeric only)
        self.transform_col_combo.clear()
        self.transform_col_combo.addItems(numeric_cols)

    def preview_missing_handling(self):
        """Preview missing value handling results."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        # Implementation for preview functionality
        QMessageBox.information(self, "Preview", "Preview functionality to be implemented.")

    def apply_missing_handling(self):
        """Apply missing value handling."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        try:
            # Get parameters
            col_selection = self.missing_col_combo.currentText()
            method_str = self.missing_method_combo.currentText()
            custom_value = self.custom_value_input.text() if self.custom_value_input.isEnabled() else None

            # Map method string to enum
            method_map = {
                "Drop Rows": MissingValueStrategy.DROP,
                "Fill with Mean": MissingValueStrategy.MEAN,
                "Fill with Median": MissingValueStrategy.MEDIAN,
                "Fill with Mode": MissingValueStrategy.MODE,
                "Fill with Custom Value": MissingValueStrategy.CUSTOM,
                "Forward Fill": MissingValueStrategy.FORWARD_FILL,
                "Backward Fill": MissingValueStrategy.BACKWARD_FILL,
                "Interpolate": MissingValueStrategy.INTERPOLATE
            }

            method = method_map.get(method_str)
            if not method:
                raise ValueError(f"Unknown method: {method_str}")

            # Determine columns
            columns = None if col_selection == "All Columns" else [col_selection]

            # Apply cleaning
            cleaned_df = self.data_cleaner.handle_missing_values(
                self.main_window.current_data,
                method,
                columns=columns,
                custom_value=custom_value
            )

            # Update main data
            self.main_window.current_data = cleaned_df
            self.main_window.update_data_views()

            # Update cleaning history
            self.update_cleaning_history()

            QMessageBox.information(self, "Success", "Missing values handled successfully.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to handle missing values: {str(e)}")

    def preview_type_conversion(self):
        """Preview type conversion results."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        QMessageBox.information(self, "Preview", "Preview functionality to be implemented.")

    def apply_type_conversion(self):
        """Apply data type conversion."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        try:
            column = self.type_col_combo.currentText()
            target_type = self.target_type_combo.currentText().lower()

            if not column:
                raise ValueError("Please select a column.")

            # Create type mapping
            type_mapping = {column: target_type}

            # Apply conversion
            converted_df = self.data_cleaner.convert_data_types(
                self.main_window.current_data,
                type_mapping
            )

            # Update main data
            self.main_window.current_data = converted_df
            self.main_window.update_data_views()

            # Update cleaning history
            self.update_cleaning_history()

            QMessageBox.information(self, "Success", "Data type converted successfully.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to convert data type: {str(e)}")

    def preview_transformation(self):
        """Preview transformation results."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        QMessageBox.information(self, "Preview", "Preview functionality to be implemented.")

    def apply_transformation(self):
        """Apply data transformation."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        try:
            column = self.transform_col_combo.currentText()
            method_str = self.transform_method_combo.currentText()

            if not column:
                raise ValueError("Please select a column.")

            # Map method string to enum
            method_map = {
                "Log Transformation": TransformationType.LOG,
                "Log1p Transformation": TransformationType.LOG1P,
                "Square Root": TransformationType.SQRT,
                "Square": TransformationType.SQUARE,
                "Z-Score Normalization": TransformationType.STANDARD_SCALE,
                "Min-Max Scaling": TransformationType.MINMAX_SCALE,
                "Robust Scaling": TransformationType.ROBUST_SCALE,
                "Binning": TransformationType.BIN
            }

            transformation = method_map.get(method_str)
            if not transformation:
                raise ValueError(f"Unknown transformation: {method_str}")

            # Prepare kwargs
            kwargs = {}
            if transformation == TransformationType.BIN:
                kwargs['bins'] = self.bins_spinbox.value()

            # Apply transformation
            transformed_df = self.data_transformer.apply_transformation(
                self.main_window.current_data,
                column,
                transformation,
                **kwargs
            )

            # Update main data
            self.main_window.current_data = transformed_df
            self.main_window.update_data_views()

            # Update cleaning history
            self.update_cleaning_history()

            QMessageBox.information(self, "Success", "Transformation applied successfully.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to apply transformation: {str(e)}")

    def remove_duplicates(self):
        """Remove duplicate rows."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        try:
            cleaned_df = self.data_cleaner.remove_duplicates(self.main_window.current_data)
            self.main_window.current_data = cleaned_df
            self.main_window.update_data_views()
            self.update_cleaning_history()
            QMessageBox.information(self, "Success", "Duplicate rows removed successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to remove duplicates: {str(e)}")

    def optimize_memory(self):
        """Optimize memory usage."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        try:
            optimized_df = DataHelpers.optimize_dataframe_memory(self.main_window.current_data)
            self.main_window.current_data = optimized_df
            self.main_window.update_data_views()
            self.update_cleaning_history()
            QMessageBox.information(self, "Success", "Memory optimization completed successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to optimize memory: {str(e)}")

    def extract_date_features(self):
        """Extract features from datetime columns."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        # Find datetime columns
        datetime_cols = self.main_window.current_data.select_dtypes(include=['datetime64']).columns

        if len(datetime_cols) == 0:
            QMessageBox.information(self, "Info", "No datetime columns found.")
            return

        # For now, use first datetime column
        date_column = datetime_cols[0]

        try:
            transformed_df = self.data_transformer.extract_date_features(
                self.main_window.current_data,
                date_column
            )
            self.main_window.current_data = transformed_df
            self.main_window.update_data_views()
            self.update_cleaning_history()
            QMessageBox.information(self, "Success", f"Date features extracted from {date_column}.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to extract date features: {str(e)}")

    def remove_constant_columns(self):
        """Remove constant columns."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        try:
            cleaned_df = self.data_cleaner.remove_constant_columns(self.main_window.current_data)

            if len(cleaned_df.columns) < len(self.main_window.current_data.columns):
                self.main_window.current_data = cleaned_df
                self.main_window.update_data_views()
                self.update_cleaning_history()
                QMessageBox.information(self, "Success", "Constant columns removed successfully.")
            else:
                QMessageBox.information(self, "Info", "No constant columns found.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to remove constant columns: {str(e)}")

    def update_cleaning_history(self):
        """Update cleaning history display."""
        summary = self.data_cleaner.get_cleaning_summary()

        history_text = "Cleaning Operations:\n"
        history_text += "=" * 50 + "\n"

        for operation in summary.get('operations', []):
            history_text += f"- {operation.get('operation', 'Unknown')}\n"
            if 'columns' in operation:
                history_text += f"  Columns: {operation['columns']}\n"
            if 'strategy' in operation:
                history_text += f"  Strategy: {operation['strategy']}\n"
            history_text += "\n"

        self.cleaning_history_text.setText(history_text)


class VisualizationWidget(QWidget):
    """Widget for creating and managing visualizations."""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.plotter = PublicationPlotter()
        self.current_plots = {}
        self.init_ui()

    def init_ui(self):
        """Initialize the user interface."""
        main_layout = QHBoxLayout()

        # Left panel - controls
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel)

        # Right panel - plot display
        plot_panel = self.create_plot_panel()
        main_layout.addWidget(plot_panel)

        self.setLayout(main_layout)

    def create_control_panel(self) -> QWidget:
        """Create the control panel for plot configuration."""
        panel = QWidget()
        panel.setMaximumWidth(400)
        layout = QVBoxLayout()

        # Plot type selection
        type_group = QGroupBox("Plot Type")
        type_layout = QFormLayout()

        self.plot_type_combo = QComboBox()
        self.plot_type_combo.addItems([
            "Histogram", "Density Plot", "Scatter Plot", "Box Plot",
            "Violin Plot", "Line Plot", "Bar Plot", "Count Plot",
            "Correlation Heatmap", "Pair Plot", "Time Series"
        ])
        self.plot_type_combo.currentTextChanged.connect(self.update_plot_controls)
        type_layout.addRow("Plot Type:", self.plot_type_combo)

        type_group.setLayout(type_layout)
        layout.addWidget(type_group)

        # Dynamic controls area
        self.dynamic_controls_widget = QWidget()
        self.dynamic_controls_layout = QVBoxLayout()
        self.dynamic_controls_widget.setLayout(self.dynamic_controls_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.dynamic_controls_widget)
        scroll.setMaximumHeight(400)
        layout.addWidget(scroll)

        # Plot actions
        actions_group = QGroupBox("Plot Actions")
        actions_layout = QVBoxLayout()

        self.create_plot_btn = QPushButton("Create Plot")
        self.create_plot_btn.clicked.connect(self.create_plot)
        actions_layout.addWidget(self.create_plot_btn)

        self.save_plot_btn = QPushButton("Save Plot")
        self.save_plot_btn.clicked.connect(self.save_plot)
        self.save_plot_btn.setEnabled(False)
        actions_layout.addWidget(self.save_plot_btn)

        self.clear_plots_btn = QPushButton("Clear All Plots")
        self.clear_plots_btn.clicked.connect(self.clear_plots)
        actions_layout.addWidget(self.clear_plots_btn)

        actions_group.setLayout(actions_layout)
        layout.addWidget(actions_group)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def create_plot_panel(self) -> QWidget:
        """Create the plot display panel."""
        panel = QWidget()
        layout = QVBoxLayout()

        # Plot management
        management_group = QGroupBox("Plot Management")
        management_layout = QHBoxLayout()

        self.plot_selector_combo = QComboBox()
        self.plot_selector_combo.currentTextChanged.connect(self.display_selected_plot)
        management_layout.addWidget(QLabel("Current Plot:"))
        management_layout.addWidget(self.plot_selector_combo)

        management_layout.addStretch()
        management_group.setLayout(management_layout)
        layout.addWidget(management_group)

        # Plot display area
        self.plot_display_label = QLabel("No plot generated")
        self.plot_display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_display_label.setStyleSheet("QLabel { color: gray; font-style: italic; }")
        layout.addWidget(self.plot_display_label)

        # Plot info area
        self.plot_info_text = QTextEdit()
        self.plot_info_text.setMaximumHeight(150)
        self.plot_info_text.setReadOnly(True)
        layout.addWidget(self.plot_info_text)

        panel.setLayout(layout)
        return panel

    def update_plot_controls(self, plot_type: str):
        """Update dynamic controls based on selected plot type."""
        # Clear existing controls
        while self.dynamic_controls_layout.count():
            child = self.dynamic_controls_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        if not self.main_window.current_data:
            no_data_label = QLabel("No data loaded. Please load data first.")
            no_data_label.setStyleSheet("QLabel { color: red; font-weight: bold; }")
            self.dynamic_controls_layout.addWidget(no_data_label)
            return

        controls_group = QGroupBox(f"{plot_type} Parameters")
        controls_layout = QFormLayout()

        df = self.main_window.current_data
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        if plot_type in ["Histogram", "Density Plot"]:
            # Variable selection
            var_combo = QComboBox()
            var_combo.addItem("Select Variable...")
            var_combo.addItems(numeric_cols)
            controls_layout.addRow("Variable:", var_combo)

            # Grouping option
            group_check = QCheckBox("Group by category")
            controls_layout.addRow(group_check)

            group_combo = QComboBox()
            group_combo.addItem("Select Group Variable...")
            group_combo.addItems(categorical_cols)
            group_combo.setEnabled(False)
            group_check.toggled.connect(group_combo.setEnabled)
            controls_layout.addRow("Group By:", group_combo)

            # Bins for histogram
            if plot_type == "Histogram":
                bins_spin = QSpinBox()
                bins_spin.setRange(5, 100)
                bins_spin.setValue(20)
                controls_layout.addRow("Number of Bins:", bins_spin)

        elif plot_type == "Scatter Plot":
            # X and Y variables
            x_combo = QComboBox()
            x_combo.addItem("Select X Variable...")
            x_combo.addItems(numeric_cols)
            controls_layout.addRow("X Variable:", x_combo)

            y_combo = QComboBox()
            y_combo.addItem("Select Y Variable...")
            y_combo.addItems(numeric_cols)
            controls_layout.addRow("Y Variable:", y_combo)

            # Color option
            color_check = QCheckBox("Color by category")
            controls_layout.addRow(color_check)

            color_combo = QComboBox()
            color_combo.addItem("Select Color Variable...")
            color_combo.addItems(categorical_cols)
            color_combo.setEnabled(False)
            color_check.toggled.connect(color_combo.setEnabled)
            controls_layout.addRow("Color By:", color_combo)

        elif plot_type in ["Box Plot", "Violin Plot"]:
            # Numeric variable
            value_combo = QComboBox()
            value_combo.addItem("Select Numeric Variable...")
            value_combo.addItems(numeric_cols)
            controls_layout.addRow("Numeric Variable:", value_combo)

            # Category variable
            category_combo = QComboBox()
            category_combo.addItem("Select Category Variable...")
            category_combo.addItems(categorical_cols)
            controls_layout.addRow("Category Variable:", category_combo)

        elif plot_type == "Correlation Heatmap":
            # Correlation method
            method_combo = QComboBox()
            method_combo.addItems(["Pearson", "Spearman", "Kendall"])
            controls_layout.addRow("Method:", method_combo)

            # Annotation option
            annot_check = QCheckBox("Show correlation values")
            annot_check.setChecked(True)
            controls_layout.addRow(annot_check)

        elif plot_type == "Time Series":
            # Date variable
            date_combo = QComboBox()
            date_combo.addItem("Select Date Variable...")
            datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
            if datetime_cols:
                date_combo.addItems(datetime_cols)
            else:
                date_combo.setEnabled(False)
            controls_layout.addRow("Date Variable:", date_combo)

            # Value variable
            value_combo = QComboBox()
            value_combo.addItem("Select Value Variable...")
            value_combo.addItems(numeric_cols)
            controls_layout.addRow("Value Variable:", value_combo)

        controls_group.setLayout(controls_layout)
        self.dynamic_controls_layout.addWidget(controls_group)

    def create_plot(self):
        """Create the selected plot."""
        if not self.main_window.current_data:
            QMessageBox.warning(self, "No Data", "Please load data first.")
            return

        plot_type = self.plot_type_combo.currentText()

        try:
            # Get plot parameters from dynamic controls
            params = self.get_plot_parameters()

            # Create plot based on type
            if plot_type in ["Histogram", "Density Plot"]:
                fig = self.create_distribution_plot(plot_type, params)
            elif plot_type == "Scatter Plot":
                fig = self.create_scatter_plot(params)
            elif plot_type in ["Box Plot", "Violin Plot"]:
                fig = self.create_categorical_plot(plot_type, params)
            elif plot_type == "Correlation Heatmap":
                fig = self.create_correlation_heatmap(params)
            elif plot_type == "Time Series":
                fig = self.create_time_series_plot(params)
            else:
                QMessageBox.warning(self, "Not Implemented", f"Plot type '{plot_type}' not yet implemented.")
                return

            # Store plot
            plot_name = f"{plot_type}_{len(self.current_plots) + 1}"
            self.current_plots[plot_name] = fig

            # Update plot selector
            self.plot_selector_combo.addItem(plot_name)
            self.plot_selector_combo.setCurrentText(plot_name)

            # Enable save button
            self.save_plot_btn.setEnabled(True)

            # Display plot info
            self.display_plot_info(plot_name, fig)

            QMessageBox.information(self, "Success", f"Plot '{plot_name}' created successfully.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to create plot: {str(e)}")

    def get_plot_parameters(self) -> Dict[str, Any]:
        """Extract plot parameters from dynamic controls."""
        params = {}

        if self.dynamic_controls_layout.count() > 0:
            group_box = self.dynamic_controls_layout.itemAt(0).widget()
            if group_box:
                form_layout = group_box.layout()
                if form_layout:
                    for i in range(form_layout.rowCount()):
                        label_item = form_layout.itemAt(i, QFormLayout.ItemRole.LabelRole)
                        field_item = form_layout.itemAt(i, QFormLayout.ItemRole.FieldRole)

                        if label_item and field_item:
                            label_widget = label_item.widget()
                            field_widget = field_item.widget()

                            if label_widget and field_widget:
                                label_text = label_widget.text().replace(':', '')
                                params[label_text] = self.get_widget_value(field_widget)

        return params

    def get_widget_value(self, widget):
        """Get value from different widget types."""
        if isinstance(widget, QComboBox):
            return widget.currentText()
        elif isinstance(widget, QCheckBox):
            return widget.isChecked()
        elif isinstance(widget, QSpinBox):
            return widget.value()
        elif isinstance(widget, QLineEdit):
            return widget.text()
        else:
            return None

    def create_distribution_plot(self, plot_type: str, params: Dict[str, Any]):
        """Create distribution plot (histogram or density)."""
        variable = params.get('Variable')
        group_by = params.get('Group By') if params.get('Group by category') else None

        if not variable or variable == "Select Variable...":
            raise ValueError("Please select a variable.")

        df = self.main_window.current_data

        if plot_type == "Histogram":
            bins = params.get('Number of Bins', 20)
            fig = self.plotter.create_distribution_plot(
                df, variable, group_by, 'histogram', interactive=False
            )
        else:  # Density Plot
            fig = self.plotter.create_distribution_plot(
                df, variable, group_by, 'density', interactive=False
            )

        return fig

    def create_scatter_plot(self, params: Dict[str, Any]):
        """Create scatter plot."""
        x_var = params.get('X Variable')
        y_var = params.get('Y Variable')
        color_by = params.get('Color By') if params.get('Color by category') else None

        if not x_var or x_var == "Select X Variable..." or not y_var or y_var == "Select Y Variable...":
            raise ValueError("Please select both X and Y variables.")

        df = self.main_window.current_data
        fig = self.plotter.create_scatter_plot(df, x_var, y_var, color_by, interactive=False)
        return fig

    def create_categorical_plot(self, plot_type: str, params: Dict[str, Any]):
        """Create categorical plot (box or violin)."""
        value_var = params.get('Numeric Variable')
        category_var = params.get('Category Variable')

        if not value_var or value_var == "Select Numeric Variable..." or not category_var or category_var == "Select Category Variable...":
            raise ValueError("Please select both numeric and category variables.")

        df = self.main_window.current_data

        if plot_type == "Box Plot":
            # Use the plotter's distribution plot with box type
            fig = self.plotter.create_distribution_plot(
                df, value_var, category_var, 'violin', interactive=False
            )  # Note: Using violin as base, would need proper box plot method
        else:  # Violin Plot
            fig = self.plotter.create_distribution_plot(
                df, value_var, category_var, 'violin', interactive=False
            )

        return fig

    def create_correlation_heatmap(self, params: Dict[str, Any]):
        """Create correlation heatmap."""
        method = params.get('Method', 'Pearson').lower()
        show_annot = params.get('Show correlation values', True)

        df = self.main_window.current_data
        fig = self.plotter.create_correlation_heatmap(df, method, interactive=False)
        return fig

    def create_time_series_plot(self, params: Dict[str, Any]):
        """Create time series plot."""
        date_var = params.get('Date Variable')
        value_var = params.get('Value Variable')

        if not date_var or date_var == "Select Date Variable..." or not value_var or value_var == "Select Value Variable...":
            raise ValueError("Please select both date and value variables.")

        df = self.main_window.current_data
        fig = self.plotter.create_time_series_plot(df, date_var, value_var, interactive=False)
        return fig

    def display_selected_plot(self, plot_name: str):
        """Display the selected plot."""
        if plot_name in self.current_plots:
            fig = self.current_plots[plot_name]
            self.display_plot_info(plot_name, fig)
        else:
            self.plot_display_label.setText("No plot selected")
            self.plot_info_text.clear()

    def display_plot_info(self, plot_name: str, fig):
        """Display information about the current plot."""
        self.plot_display_label.setText(f"Displaying: {plot_name}")

        info_text = f"Plot: {plot_name}\n"
        info_text += f"Type: {self.plot_type_combo.currentText()}\n"
        info_text += f"Created: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        # Add plot-specific information
        if hasattr(fig, 'axes'):
            info_text += f"Number of subplots: {len(fig.axes)}\n"

        self.plot_info_text.setText(info_text)

    def save_plot(self):
        """Save the current plot to file."""
        current_plot = self.plot_selector_combo.currentText()

        if current_plot not in self.current_plots:
            QMessageBox.warning(self, "No Plot", "Please select a plot to save.")
            return

        file_path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Plot", f"{current_plot}.png",
            "PNG Files (*.png);;PDF Files (*.pdf);;SVG Files (*.svg)"
        )

        if file_path:
            try:
                fig = self.current_plots[current_plot]
                fig.savefig(file_path, dpi=300, bbox_inches='tight')
                QMessageBox.information(self, "Success", f"Plot saved to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save plot: {str(e)}")

    def clear_plots(self):
        """Clear all plots."""
        self.current_plots.clear()
        self.plot_selector_combo.clear()
        self.plot_display_label.setText("No plot generated")
        self.plot_info_text.clear()
        self.save_plot_btn.setEnabled(False)

    def update_columns(self, df: pd.DataFrame):
        """Update column lists when new data is loaded."""
        self.clear_plots()
        self.update_plot_controls(self.plot_type_combo.currentText())