import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import traceback
from scipy import stats
from scipy.stats import ttest_ind, mannwhitneyu, f_oneway, kruskal, pearsonr, spearmanr, kendalltau, shapiro, \
    jarque_bera, levene
import statsmodels.api as sm
from statsmodels.formula.api import ols, logit
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt

# --- START OF FIX for ModuleNotFoundError and PyQt6/Matplotlib Mismatch ---
try:
    matplotlib.use('QtAgg')
    from matplotlib.backends.backend_qt6agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt6agg import NavigationToolbar2QT as NavigationToolbar
except (ImportError, ValueError):
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
# --- END OF FIX ---

from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
import gc
import psutil
import logging
from typing import Dict, List, Optional, Any, Union
import tempfile
import warnings

warnings.filterwarnings('ignore')

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTableView, QLabel, QComboBox, QLineEdit,
    QTextEdit, QTabWidget, QListWidget, QListWidgetItem,
    QCheckBox, QSpinBox, QDoubleSpinBox, QGroupBox,
    QFileDialog, QMessageBox, QProgressBar, QSplitter,
    QHeaderView, QFormLayout, QScrollArea, QFrame,
    QProgressDialog, QToolBar, QStatusBar, QToolButton,
    QStackedWidget, QSizePolicy, QDialog, QDialogButtonBox, QStyle,
    QGridLayout, QRadioButton, QButtonGroup, QMenu
)
from PyQt6.QtCore import Qt, QAbstractTableModel, QSortFilterProxyModel, QThread, pyqtSignal, QTimer, QLocale, QMutex, \
    QModelIndex
from PyQt6.QtGui import QAction, QIcon, QFont, QPalette, QColor, QGuiApplication, QPainter
from PyQt6.QtPrintSupport import QPrintDialog, QPrinter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('research_analyzer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# ENHANCED BACKGROUND WORKER THREADS
# =============================================================================

class BaseWorker(QThread):
    """Base worker thread with common functionality"""
    progress = pyqtSignal(int)
    message = pyqtSignal(str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    warning = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._is_cancelled = False
        self.mutex = QMutex()

    def cancel(self):
        """Thread-safe cancellation"""
        self.mutex.lock()
        self._is_cancelled = True
        self.mutex.unlock()

    def is_cancelled(self):
        """Thread-safe cancellation check"""
        self.mutex.lock()
        cancelled = self._is_cancelled
        self.mutex.unlock()
        return cancelled

    def safe_emit_progress(self, value: int):
        """Safely emit progress signal"""
        if not self.is_cancelled():
            self.progress.emit(value)

    def safe_emit_message(self, message: str):
        """Safely emit message signal"""
        if not self.is_cancelled():
            self.message.emit(message)


class DataLoadWorker(BaseWorker):
    """Enhanced worker thread for loading data files"""

    def __init__(self, file_path: str, file_type: str):
        super().__init__()
        self.file_path = file_path
        self.file_type = file_type

    def run(self):
        try:
            self.safe_emit_message(f"Loading {self.file_type.upper()} file...")

            if self.file_type == "csv":
                df = self._load_csv()
            elif self.file_type == "excel":
                df = self._load_excel()
            else:
                raise ValueError(f"Unsupported file type: {self.file_type}")

            if self.is_cancelled():
                self.safe_emit_message("Loading cancelled")
                return

            self.safe_emit_progress(100)
            self.safe_emit_message(f"Data loaded successfully! ({df.shape[0]:,} rows, {df.shape[1]:,} columns)")
            self.finished.emit(df)

        except Exception as e:
            error_msg = f"Error loading file: {type(e).__name__} - {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.error.emit(error_msg)

    def _load_csv(self) -> pd.DataFrame:
        """Enhanced CSV loading with better error handling and progress tracking"""
        chunks = []
        total_size = os.path.getsize(self.file_path)

        if total_size == 0:
            raise ValueError("File is empty or zero size")

        # Try different encodings
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1', 'utf-16']
        reader = None

        for encoding in encodings:
            try:
                self.safe_emit_message(f"Trying encoding: {encoding}")
                # First, try to detect delimiter
                with open(self.file_path, 'r', encoding=encoding) as f:
                    first_line = f.readline()
                    # Use pandas CSV sniffer
                    try:
                        sniffer = pd.io.parsers.csv.Sniffer()
                        delimiter = sniffer.sniff(first_line).delimiter
                    except:
                        delimiter = ','  # Fallback to comma

                reader = pd.read_csv(
                    self.file_path,
                    chunksize=10000,
                    encoding=encoding,
                    on_bad_lines='skip',
                    low_memory=False,
                    delimiter=delimiter,
                    skipinitialspace=True
                )
                self.safe_emit_message(f"Successfully loaded with {encoding} encoding")
                break
            except (UnicodeDecodeError, Exception) as e:
                self.safe_emit_message(f"Failed with {encoding}: {str(e)}")
                continue

        if reader is None:
            raise Exception("Could not read CSV file with any supported encoding")

        total_rows = 0
        chunk_count = 0
        for chunk in reader:
            if self.is_cancelled():
                return pd.DataFrame()

            chunks.append(chunk)
            total_rows += len(chunk)
            chunk_count += 1

            # Calculate progress based on file size estimation
            if total_size > 0:
                progress = min(90, int((chunk_count * 10000) / total_size * 100))
                self.safe_emit_progress(progress)

            if chunk_count % 10 == 0:  # Update message every 10 chunks
                self.safe_emit_message(f"Loaded {total_rows:,} rows...")

        self.safe_emit_message("Combining chunks...")
        df = pd.concat(chunks, ignore_index=True, sort=False)

        # Clean column names
        df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('[^\\w_]', '', regex=True)

        return df

    def _load_excel(self) -> pd.DataFrame:
        """Enhanced Excel loading with sheet selection"""
        try:
            # Get sheet names
            excel_file = pd.ExcelFile(self.file_path)
            sheet_names = excel_file.sheet_names

            if len(sheet_names) > 1:
                self.safe_emit_message(f"Multiple sheets found: {', '.join(sheet_names)}")
                # For now, use first sheet. In production, you might want to let user choose
                self.safe_emit_message(f"Using first sheet: {sheet_names[0]}")

            df = pd.read_excel(self.file_path, sheet_name=sheet_names[0])
            self.safe_emit_progress(100)

            # Clean column names
            df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('[^\\w_]', '', regex=True)

            return df

        except Exception as e:
            raise Exception(f"Failed to read Excel file: {str(e)}")


class DataProcessingWorker(BaseWorker):
    """Enhanced worker thread for data processing operations"""

    def __init__(self, df: pd.DataFrame, operation: str, **kwargs):
        super().__init__()
        self.df = df.copy()
        self.operation = operation
        self.kwargs = kwargs

    def run(self):
        try:
            operation_map = {
                "handle_missing": self._handle_missing_values,
                "transform": self._apply_transformation,
                "filter": self._apply_filter,
                "convert_type": self._convert_type,
                "optimize_memory": self._optimize_memory,
                "remove_duplicates": self._remove_duplicates,
                "rename_columns": self._rename_columns,
                "extract_features": self._extract_features
            }

            if self.operation in operation_map:
                operation_map[self.operation]()
            else:
                raise ValueError(f"Unknown operation: {self.operation}")

            if self.is_cancelled():
                self.safe_emit_message("Operation cancelled")
                return

            self.safe_emit_progress(100)
            self.safe_emit_message("Operation completed successfully!")
            self.finished.emit(self.df)

        except Exception as e:
            error_msg = f"Error in data processing: {type(e).__name__} - {str(e)}"
            logger.error(error_msg)
            self.error.emit(error_msg)

    def _handle_missing_values(self):
        """Enhanced missing value handling"""
        method = self.kwargs.get('method', 'drop')
        columns = self.kwargs.get('columns', [])
        custom_value = self.kwargs.get('custom_value')

        if not columns:
            columns = self.df.columns.tolist()

        self.safe_emit_message(f"Handling missing values using {method}...")

        total_missing_before = self.df[columns].isnull().sum().sum()

        for i, col in enumerate(columns):
            if self.is_cancelled():
                return

            if col in self.df.columns:
                missing_count = self.df[col].isnull().sum()
                if missing_count == 0:
                    continue

                if method == "drop":
                    self.df = self.df.dropna(subset=[col])
                elif method == "mean" and pd.api.types.is_numeric_dtype(self.df[col]):
                    self.df[col] = self.df[col].fillna(self.df[col].mean())
                elif method == "median" and pd.api.types.is_numeric_dtype(self.df[col]):
                    self.df[col] = self.df[col].fillna(self.df[col].median())
                elif method == "mode":
                    mode_val = self.df[col].mode()
                    self.df[col] = self.df[col].fillna(mode_val[0] if not mode_val.empty else custom_value)
                elif method == "custom":
                    self.df[col] = self.df[col].fillna(custom_value)
                elif method == "forward_fill":
                    self.df[col] = self.df[col].fillna(method='ffill')
                elif method == "backward_fill":
                    self.df[col] = self.df[col].fillna(method='bfill')
                elif method == "interpolate" and pd.api.types.is_numeric_dtype(self.df[col]):
                    self.df[col] = self.df[col].interpolate()

                self.safe_emit_message(f"Processed {col}: {missing_count} missing values handled")

            progress = int((i + 1) * 100 / len(columns))
            self.safe_emit_progress(progress)

        total_missing_after = self.df[columns].isnull().sum().sum()
        self.safe_emit_message(f"Missing values reduced from {total_missing_before} to {total_missing_after}")

    def _apply_transformation(self):
        """Enhanced data transformation"""
        transformation = self.kwargs.get('transformation')
        column = self.kwargs.get('column')

        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found in dataframe")

        self.safe_emit_message(f"Applying {transformation} to {column}...")

        # Convert to numeric, coercing errors
        original_non_na = self.df[column].notna().sum()
        self.df[column] = pd.to_numeric(self.df[column], errors='coerce')
        new_non_na = self.df[column].notna().sum()

        if new_non_na < original_non_na:
            converted_count = original_non_na - new_non_na
            self.warning.emit(f"Warning: {converted_count} non-numeric values converted to NaN in column '{column}'")

        # Remove rows where transformation would fail
        rows_before = len(self.df)
        self.df = self.df.dropna(subset=[column])
        rows_after = len(self.df)

        if rows_before > rows_after:
            self.safe_emit_message(f"Removed {rows_before - rows_after} rows with NaN values")

        if transformation == "log":
            if (self.df[column] <= 0).any():
                self.warning.emit("Warning: Non-positive values found. Using log1p transformation.")
                self.df[column] = np.log1p(self.df[column])
            else:
                self.df[column] = np.log(self.df[column])
        elif transformation == "log1p":
            self.df[column] = np.log1p(self.df[column])
        elif transformation == "sqrt":
            if (self.df[column] < 0).any():
                self.warning.emit("Warning: Negative values found. Using absolute values for sqrt.")
                self.df[column] = np.sqrt(np.abs(self.df[column]))
            else:
                self.df[column] = np.sqrt(self.df[column])
        elif transformation == "square":
            self.df[column] = np.square(self.df[column])
        elif transformation == "normalize":
            mean = self.df[column].mean()
            std = self.df[column].std()
            if std == 0:
                self.warning.emit("Warning: Standard deviation is zero. Column may be constant.")
                self.df[column] = 0
            else:
                self.df[column] = (self.df[column] - mean) / std
        elif transformation == "scale":
            min_val = self.df[column].min()
            max_val = self.df[column].max()
            if max_val == min_val:
                self.warning.emit("Warning: Min and max are equal. Column may be constant.")
                self.df[column] = 0
            else:
                self.df[column] = (self.df[column] - min_val) / (max_val - min_val)
        elif transformation == "standardize":
            mean = self.df[column].mean()
            std = self.df[column].std()
            if std == 0:
                self.df[column] = 0
            else:
                self.df[column] = (self.df[column] - mean) / std
        elif transformation == "robust_scale":
            # Implement robust scaling without sklearn dependency
            median = self.df[column].median()
            q75, q25 = np.percentile(self.df[column], [75, 25])
            iqr = q75 - q25
            if iqr == 0:
                self.df[column] = 0
            else:
                self.df[column] = (self.df[column] - median) / iqr

        self.safe_emit_message(f"Successfully applied {transformation} to {column}")

    def _apply_filter(self):
        """Enhanced filtering"""
        filter_conditions = self.kwargs.get('conditions', [])

        if not filter_conditions:
            self.safe_emit_message("No filter conditions provided")
            return

        rows_before = len(self.df)
        mask = pd.Series([True] * len(self.df))

        for condition in filter_conditions:
            col = condition.get('column')
            operator = condition.get('operator')
            value = condition.get('value')

            if col not in self.df.columns:
                self.warning.emit(f"Warning: Column '{col}' not found for filtering")
                continue

            try:
                if operator == "equals":
                    mask &= (self.df[col] == value)
                elif operator == "not_equals":
                    mask &= (self.df[col] != value)
                elif operator == "greater":
                    mask &= (self.df[col] > float(value))
                elif operator == "less":
                    mask &= (self.df[col] < float(value))
                elif operator == "greater_equal":
                    mask &= (self.df[col] >= float(value))
                elif operator == "less_equal":
                    mask &= (self.df[col] <= float(value))
                elif operator == "contains":
                    mask &= self.df[col].astype(str).str.contains(str(value), case=False, na=False)
                elif operator == "starts_with":
                    mask &= self.df[col].astype(str).str.startswith(str(value), na=False)
                elif operator == "ends_with":
                    mask &= self.df[col].astype(str).str.endswith(str(value), na=False)
            except Exception as e:
                self.warning.emit(f"Warning: Could not apply filter on '{col}': {str(e)}")

        self.df = self.df[mask]
        rows_after = len(self.df)

        self.safe_emit_message(f"Filter applied: {rows_before - rows_after} rows removed, {rows_after} rows remaining")

    def _convert_type(self):
        """Enhanced type conversion"""
        column = self.kwargs.get('column')
        target_type = self.kwargs.get('target_type')

        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found")

        self.safe_emit_message(f"Converting {column} to {target_type}...")

        try:
            if target_type == "numeric":
                original_dtype = self.df[column].dtype
                self.df[column] = pd.to_numeric(self.df[column], errors='coerce')
                new_dtype = self.df[column].dtype
                self.safe_emit_message(f"Converted from {original_dtype} to {new_dtype}")

            elif target_type == "datetime":
                self.df[column] = pd.to_datetime(self.df[column], errors='coerce', infer_datetime_format=True)
                # Extract datetime components
                self.df[f"{column}_year"] = self.df[column].dt.year
                self.df[f"{column}_month"] = self.df[column].dt.month
                self.df[f"{column}_day"] = self.df[column].dt.day
                self.safe_emit_message("Added year, month, day components")

            elif target_type == "category":
                self.df[column] = self.df[column].astype('category')
                category_count = self.df[column].nunique()
                self.safe_emit_message(f"Converted to category with {category_count} unique values")

            elif target_type == "string":
                self.df[column] = self.df[column].astype(str)

            self.safe_emit_message(f"Successfully converted {column} to {target_type}")

        except Exception as e:
            raise ValueError(f"Failed to convert column '{column}' to {target_type}: {str(e)}")

    def _optimize_memory(self):
        """Enhanced memory optimization"""
        self.safe_emit_message("Optimizing memory usage...")

        initial_memory = self.df.memory_usage(deep=True).sum() / 1024 ** 2

        # Optimize numeric columns
        for col in self.df.select_dtypes(include=[np.number]).columns:
            if self.is_cancelled():
                return

            col_min = self.df[col].min()
            col_max = self.df[col].max()

            if pd.api.types.is_integer_dtype(self.df[col]):
                if col_min >= 0:
                    if col_max < 255:
                        self.df[col] = self.df[col].astype(np.uint8)
                    elif col_max < 65535:
                        self.df[col] = self.df[col].astype(np.uint16)
                    elif col_max < 4294967295:
                        self.df[col] = self.df[col].astype(np.uint32)
                else:
                    if col_min > -128 and col_max < 127:
                        self.df[col] = self.df[col].astype(np.int8)
                    elif col_min > -32768 and col_max < 32767:
                        self.df[col] = self.df[col].astype(np.int16)
                    elif col_min > -2147483648 and col_max < 2147483647:
                        self.df[col] = self.df[col].astype(np.int32)
            elif pd.api.types.is_float_dtype(self.df[col]):
                self.df[col] = pd.to_numeric(self.df[col], downcast='float')

        # Optimize categorical columns
        for col in self.df.select_dtypes(include=['object']).columns:
            if self.is_cancelled():
                return
            num_categories = self.df[col].nunique()
            if num_categories / len(self.df) < 0.5:  # Convert if categories < 50% of rows
                self.df[col] = self.df[col].astype('category')

        final_memory = self.df.memory_usage(deep=True).sum() / 1024 ** 2
        savings = initial_memory - final_memory

        if initial_memory > 0:
            percent_savings = (savings / initial_memory) * 100
            self.safe_emit_message(
                f"Memory optimization complete: {savings:.2f} MB saved ({percent_savings:.1f}% reduction)")
        else:
            self.safe_emit_message("Memory optimization complete")

    def _remove_duplicates(self):
        """Remove duplicate rows"""
        initial_count = len(self.df)
        subset = self.kwargs.get('subset')

        if subset:
            self.df = self.df.drop_duplicates(subset=subset)
        else:
            self.df = self.df.drop_duplicates()

        final_count = len(self.df)
        removed = initial_count - final_count

        if removed > 0:
            self.safe_emit_message(f"Removed {removed} duplicate rows")
        else:
            self.safe_emit_message("No duplicate rows found")

    def _rename_columns(self):
        """Rename columns based on provided mapping"""
        column_mapping = self.kwargs.get('column_mapping', {})
        for old_name, new_name in column_mapping.items():
            if old_name in self.df.columns:
                self.df.rename(columns={old_name: new_name}, inplace=True)
                self.safe_emit_message(f"Renamed '{old_name}' to '{new_name}'")

    def _extract_features(self):
        """Extract features from datetime columns"""
        datetime_columns = self.df.select_dtypes(include=['datetime64']).columns

        for col in datetime_columns:
            self.df[f"{col}_year"] = self.df[col].dt.year
            self.df[f"{col}_month"] = self.df[col].dt.month
            self.df[f"{col}_day"] = self.df[col].dt.day
            self.df[f"{col}_dayofweek"] = self.df[col].dt.dayofweek
            self.df[f"{col}_quarter"] = self.df[col].dt.quarter

        self.safe_emit_message(f"Extracted features from {len(datetime_columns)} datetime columns")


class AnalysisWorker(BaseWorker):
    """Enhanced worker thread for statistical analysis"""

    def __init__(self, df: pd.DataFrame, analysis_type: str, **kwargs):
        super().__init__()
        self.df = df.copy()
        self.analysis_type = analysis_type
        self.kwargs = kwargs

    def run(self):
        try:
            self.safe_emit_message(f"Running {self.analysis_type} analysis...")

            analysis_map = {
                "descriptive": self._descriptive_stats,
                "ttest": self._ttest,
                "mannwhitney": self._mannwhitneyu,
                "anova": self._anova,
                "kruskal": self._kruskal_wallis,
                "regression": self._regression,
                "survival": self._survival_analysis,
                "correlation": self._correlation_analysis,
                "chi2": self._chi2_test
            }

            if self.analysis_type in analysis_map:
                results = analysis_map[self.analysis_type]()
            else:
                raise ValueError(f"Unknown analysis type: {self.analysis_type}")

            if self.is_cancelled():
                self.safe_emit_message("Analysis cancelled")
                return

            self.safe_emit_progress(100)
            self.safe_emit_message("Analysis completed!")
            self.finished.emit(results)

        except Exception as e:
            error_msg = f"Error in analysis: {type(e).__name__} - {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.error.emit(error_msg)

    def _descriptive_stats(self) -> Dict:
        """Enhanced descriptive statistics"""
        columns = self.kwargs.get('columns', [])
        if not columns:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()

        results = {}
        total_columns = len(columns)

        for i, col in enumerate(columns):
            if self.is_cancelled():
                return {}

            if col in self.df.columns:
                data = self.df[col].dropna()
                if len(data) > 0:
                    results[col] = {
                        'N': len(data),
                        'Missing': self.df[col].isnull().sum(),
                        'Mean': float(data.mean()),
                        'Median': float(data.median()),
                        'Std': float(data.std()),
                        'Min': float(data.min()),
                        'Max': float(data.max()),
                        'Q1': float(data.quantile(0.25)),
                        'Q3': float(data.quantile(0.75)),
                        'IQR': float(data.quantile(0.75) - data.quantile(0.25)),
                        'Skewness': float(data.skew()),
                        'Kurtosis': float(data.kurtosis()),
                        'Variance': float(data.var()),
                        'CV': float(data.std() / data.mean()) if data.mean() != 0 else float('inf')
                    }

            progress = int((i + 1) * 100 / total_columns)
            self.safe_emit_progress(progress)

        return results

    def _ttest(self) -> Dict:
        """Enhanced T-Test with assumptions checking"""
        var = self.kwargs.get('variable')
        group_var = self.kwargs.get('group_variable')

        if var not in self.df.columns or group_var not in self.df.columns:
            raise ValueError("Specified variables not found in dataframe")

        groups = self.df[group_var].dropna().unique()
        if len(groups) != 2:
            raise ValueError(f"Group variable '{group_var}' must have exactly 2 categories (found {len(groups)})")

        self.df[var] = pd.to_numeric(self.df[var], errors='coerce')

        group1_data = self.df[self.df[group_var] == groups[0]][var].dropna()
        group2_data = self.df[self.df[group_var] == groups[1]][var].dropna()

        if len(group1_data) < 2 or len(group2_data) < 2:
            raise ValueError("Insufficient data points in one or both groups for T-Test")

        # Check for normality (Shapiro-Wilk test for smaller samples)
        normality_check = {}
        if len(group1_data) < 5000:  # Shapiro-Wilk is for n < 5000
            try:
                _, normality_check['group1_p'] = shapiro(group1_data)
                _, normality_check['group2_p'] = shapiro(group2_data)
            except:
                normality_check['group1_p'] = np.nan
                normality_check['group2_p'] = np.nan

        # Check for equal variances
        try:
            _, levene_p = levene(group1_data, group2_data)
            equal_var = levene_p > 0.05
        except:
            levene_p = np.nan
            equal_var = True

        t_stat, p_value = ttest_ind(group1_data, group2_data, equal_var=equal_var)

        return {
            'statistic': float(t_stat),
            'p_value': float(p_value),
            'equal_variance': equal_var,
            'levene_p': float(levene_p) if not np.isnan(levene_p) else None,
            'normality_check': normality_check,
            'group1': {
                'name': str(groups[0]),
                'n': len(group1_data),
                'mean': float(group1_data.mean()),
                'std': float(group1_data.std()),
                'median': float(group1_data.median())
            },
            'group2': {
                'name': str(groups[1]),
                'n': len(group2_data),
                'mean': float(group2_data.mean()),
                'std': float(group2_data.std()),
                'median': float(group2_data.median())
            }
        }

    def _mannwhitneyu(self) -> Dict:
        """Enhanced Mann-Whitney U test"""
        var = self.kwargs.get('variable')
        group_var = self.kwargs.get('group_variable')

        groups = self.df[group_var].dropna().unique()
        if len(groups) != 2:
            raise ValueError(f"Group variable '{group_var}' must have exactly 2 categories (found {len(groups)})")

        self.df[var] = pd.to_numeric(self.df[var], errors='coerce')

        group1_data = self.df[self.df[group_var] == groups[0]][var].dropna()
        group2_data = self.df[self.df[group_var] == groups[1]][var].dropna()

        if len(group1_data) < 1 or len(group2_data) < 1:
            raise ValueError("Insufficient data points in one or both groups for Mann-Whitney U Test")

        u_stat, p_value = mannwhitneyu(group1_data, group2_data, alternative='two-sided')

        return {
            'statistic': float(u_stat),
            'p_value': float(p_value),
            'group1': {
                'name': str(groups[0]),
                'n': len(group1_data),
                'median': float(group1_data.median()),
                'mean': float(group1_data.mean())
            },
            'group2': {
                'name': str(groups[1]),
                'n': len(group2_data),
                'median': float(group2_data.median()),
                'mean': float(group2_data.mean())
            }
        }

    def _anova(self) -> Dict:
        """Enhanced ANOVA with post-hoc tests"""
        dep_var = self.kwargs.get('dependent_variable')
        group_var = self.kwargs.get('group_variable')

        self.df[dep_var] = pd.to_numeric(self.df[dep_var], errors='coerce')

        groups = self.df[group_var].dropna().unique()
        group_data = [self.df[self.df[group_var] == group][dep_var].dropna()
                      for group in groups]

        valid_groups = [data for data in group_data if len(data) > 0]
        if len(valid_groups) < 2:
            raise ValueError("Insufficient number of groups or data points for ANOVA")

        f_stat, p_value = f_oneway(*valid_groups)

        group_stats = {}
        for i, group in enumerate(groups):
            if len(group_data[i]) > 0:
                group_stats[str(group)] = {
                    'n': len(group_data[i]),
                    'mean': float(group_data[i].mean()),
                    'std': float(group_data[i].std()),
                    'median': float(group_data[i].median())
                }
            else:
                group_stats[str(group)] = {'n': 0, 'mean': np.nan, 'std': np.nan, 'median': np.nan}

        return {
            'f_statistic': float(f_stat),
            'p_value': float(p_value),
            'group_stats': group_stats
        }

    def _kruskal_wallis(self) -> Dict:
        """Kruskal-Wallis H-test (non-parametric ANOVA)"""
        dep_var = self.kwargs.get('dependent_variable')
        group_var = self.kwargs.get('group_variable')

        self.df[dep_var] = pd.to_numeric(self.df[dep_var], errors='coerce')

        groups = self.df[group_var].dropna().unique()
        group_data = [self.df[self.df[group_var] == group][dep_var].dropna()
                      for group in groups]

        valid_groups = [data for data in group_data if len(data) > 0]
        if len(valid_groups) < 2:
            raise ValueError("Insufficient number of groups or data points for Kruskal-Wallis test")

        h_stat, p_value = kruskal(*valid_groups)

        group_stats = {}
        for i, group in enumerate(groups):
            if len(group_data[i]) > 0:
                group_stats[str(group)] = {
                    'n': len(group_data[i]),
                    'median': float(group_data[i].median()),
                    'mean': float(group_data[i].mean())
                }

        return {
            'h_statistic': float(h_stat),
            'p_value': float(p_value),
            'group_stats': group_stats
        }

    def _regression(self) -> Dict:
        """Enhanced regression analysis with model diagnostics"""
        dep_var = self.kwargs.get('dependent_variable')
        indep_vars = self.kwargs.get('independent_variables')
        regression_type = self.kwargs.get('regression_type', 'linear')

        cols_to_check = [dep_var] + indep_vars
        data = self.df.dropna(subset=cols_to_check).copy()

        X = data[indep_vars].copy()
        categorical_ivs = X.select_dtypes(include=['object', 'category']).columns.tolist()
        X = pd.get_dummies(X, columns=categorical_ivs, drop_first=True, dtype=int)
        y = data[dep_var]

        if regression_type == 'linear':
            y = pd.to_numeric(y, errors='coerce').dropna()
            X = X.loc[y.index]
            X = sm.add_constant(X, has_constant='add')
            model = sm.OLS(y, X).fit()

            # Model diagnostics
            residuals = model.resid
            jb_stat, jb_pvalue = jarque_bera(residuals)
            shapiro_stat, shapiro_pvalue = shapiro(residuals) if len(residuals) < 5000 else (np.nan, np.nan)

            return {
                'type': 'linear',
                'rsquared': float(model.rsquared),
                'rsquared_adj': float(model.rsquared_adj),
                'f_statistic': float(model.fvalue),
                'f_pvalue': float(model.f_pvalue),
                'aic': float(model.aic),
                'bic': float(model.bic),
                'coefficients': {k: float(v) for k, v in model.params.to_dict().items()},
                'pvalues': {k: float(v) for k, v in model.pvalues.to_dict().items()},
                'conf_int': {k: [float(v[0]), float(v[1])] for k, v in model.conf_int().to_dict().items()},
                'residual_normality': {
                    'jarque_bera_stat': float(jb_stat),
                    'jarque_bera_p': float(jb_pvalue),
                    'shapiro_stat': float(shapiro_stat) if not np.isnan(shapiro_stat) else None,
                    'shapiro_p': float(shapiro_pvalue) if not np.isnan(shapiro_pvalue) else None
                }
            }
        else:
            if y.nunique() != 2:
                raise ValueError("Logistic Regression requires a binary (two-category) dependent variable")

            y_numeric = pd.to_numeric(y, errors='coerce').dropna()
            X = X.loc[y_numeric.index]
            X = sm.add_constant(X, has_constant='add')
            model = sm.Logit(y_numeric, X).fit(disp=False, method='bfgs')

            return {
                'type': 'logistic',
                'llr': float(model.llr),
                'llr_pvalue': float(model.llr_pvalue),
                'prsquared': float(model.prsquared),
                'aic': float(model.aic),
                'bic': float(model.bic),
                'coefficients': {k: float(v) for k, v in model.params.to_dict().items()},
                'pvalues': {k: float(v) for k, v in model.pvalues.to_dict().items()},
                'conf_int': {k: [float(v[0]), float(v[1])] for k, v in model.conf_int().to_dict().items()},
                'odds_ratios': {k: float(v) for k, v in np.exp(model.params).to_dict().items()}
            }

    def _survival_analysis(self) -> Dict:
        """Enhanced survival analysis"""
        time_var = self.kwargs.get('time_variable')
        event_var = self.kwargs.get('event_variable')
        group_var = self.kwargs.get('group_variable')

        self.df[time_var] = pd.to_numeric(self.df[time_var], errors='coerce')
        self.df[event_var] = pd.to_numeric(self.df[event_var], errors='coerce')

        cols = [time_var, event_var]
        if group_var:
            cols.append(group_var)

        analysis_data = self.df.dropna(subset=cols)
        kmf = KaplanMeierFitter()

        if group_var:
            groups = analysis_data[group_var].unique()
        else:
            groups = ['Overall']

        survival_data = {}
        median_survival = {}

        for group in groups:
            if group_var:
                group_data = analysis_data[analysis_data[group_var] == group]
            else:
                group_data = analysis_data

            if len(group_data) > 0:
                kmf.fit(group_data[time_var], event_observed=group_data[event_var], label=str(group))
                survival_data[str(group)] = {
                    'timeline': kmf.survival_function_.index.tolist(),
                    'survival': [float(x) for x in kmf.survival_function_.values.flatten().tolist()]
                }
                try:
                    median_survival[str(group)] = float(kmf.median_survival_time_)
                except:
                    median_survival[str(group)] = None

        logrank_pvalue = None
        if group_var and len(groups) == 2:
            group1_data = analysis_data[analysis_data[group_var] == groups[0]]
            group2_data = analysis_data[analysis_data[group_var] == groups[1]]

            if len(group1_data) > 0 and len(group2_data) > 0:
                results = logrank_test(
                    group1_data[time_var], group2_data[time_var],
                    group1_data[event_var], group2_data[event_var]
                )
                logrank_pvalue = float(results.p_value)

        return {
            'survival_data': survival_data,
            'median_survival': median_survival,
            'logrank_pvalue': logrank_pvalue,
            'groups': [str(g) for g in groups]
        }

    def _correlation_analysis(self) -> Dict:
        """Enhanced correlation analysis"""
        columns = self.kwargs.get('columns', self.df.select_dtypes(include=[np.number]).columns.tolist())
        method = self.kwargs.get('method', 'pearson')

        # Filter to only numeric columns that exist
        columns = [col for col in columns if col in self.df.columns and pd.api.types.is_numeric_dtype(self.df[col])]

        if len(columns) < 2:
            raise ValueError("Need at least 2 numeric columns for correlation analysis")

        corr_matrix = self.df[columns].corr(method=method)
        pvalue_matrix = pd.DataFrame(np.zeros((len(columns), len(columns))),
                                     index=columns, columns=columns)

        # Calculate p-values for correlations
        for i, col1 in enumerate(columns):
            for j, col2 in enumerate(columns):
                if i < j:  # Avoid duplicate calculations
                    clean_data = self.df[[col1, col2]].dropna()
                    if len(clean_data) > 2:
                        try:
                            if method == 'pearson':
                                corr, p_value = pearsonr(clean_data[col1], clean_data[col2])
                            elif method == 'spearman':
                                corr, p_value = spearmanr(clean_data[col1], clean_data[col2])
                            elif method == 'kendall':
                                corr, p_value = kendalltau(clean_data[col1], clean_data[col2])
                            else:
                                corr, p_value = np.nan, np.nan

                            pvalue_matrix.loc[col1, col2] = p_value
                            pvalue_matrix.loc[col2, col1] = p_value
                        except:
                            pvalue_matrix.loc[col1, col2] = np.nan
                            pvalue_matrix.loc[col2, col1] = np.nan

        return {
            'correlation_matrix': corr_matrix.to_dict(),
            'pvalue_matrix': pvalue_matrix.to_dict(),
            'method': method
        }

    def _chi2_test(self) -> Dict:
        """Chi-square test for categorical variables"""
        var1 = self.kwargs.get('variable1')
        var2 = self.kwargs.get('variable2')

        if var1 not in self.df.columns or var2 not in self.df.columns:
            raise ValueError("Specified variables not found in dataframe")

        # Create contingency table
        contingency_table = pd.crosstab(self.df[var1], self.df[var2])

        if contingency_table.size == 0:
            raise ValueError("Cannot create contingency table - check variable types")

        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)

        return {
            'chi2_statistic': float(chi2),
            'p_value': float(p_value),
            'degrees_of_freedom': int(dof),
            'contingency_table': contingency_table.to_dict(),
            'expected_frequencies': expected.tolist() if hasattr(expected, 'tolist') else expected
        }


# =============================================================================
# DATA MODELS AND CANVAS
# =============================================================================

class PandasModel(QAbstractTableModel):
    """Enhanced model to display pandas DataFrame in QTableView"""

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
                return str(value)
            if isinstance(value, (float, np.floating)):
                return f"{value:.4f}"
            if isinstance(value, (pd.Timestamp, datetime)):
                return value.strftime('%Y-%m-%d %H:%M:%S')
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


class MplCanvas(FigureCanvas):
    """Enhanced Matplotlib canvas for embedding plots in PyQt"""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor='white')
        super().__init__(self.fig)
        self.setParent(parent)
        self.axes = self.fig.add_subplot(111)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.updateGeometry()

    def clear(self):
        self.fig.clear()
        self.axes = self.fig.add_subplot(111)


# =============================================================================
# MAIN WIDGETS
# =============================================================================

class DataOverviewWidget(QWidget):
    """Enhanced widget to display dataset overview and summary statistics"""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Create scroll area for large datasets
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)

        # --- Dataset Overview Group ---
        overview_group = QGroupBox("Dataset Overview")
        overview_layout = QVBoxLayout()
        self.overview_text = QTextEdit()
        self.overview_text.setMaximumHeight(200)
        self.overview_text.setReadOnly(True)
        self.overview_text.setFont(QFont("Courier", 9))
        overview_layout.addWidget(self.overview_text)
        overview_group.setLayout(overview_layout)
        content_layout.addWidget(overview_group)

        # --- Data Quality Group ---
        quality_group = QGroupBox("Data Quality Report")
        quality_layout = QVBoxLayout()
        self.quality_text = QTextEdit()
        self.quality_text.setMaximumHeight(150)
        self.quality_text.setReadOnly(True)
        self.quality_text.setFont(QFont("Courier", 9))
        quality_layout.addWidget(self.quality_text)
        quality_group.setLayout(quality_layout)
        content_layout.addWidget(quality_group)

        # --- Summary Statistics Group ---
        stats_group = QGroupBox("Summary Statistics")
        stats_layout = QVBoxLayout()
        self.stats_text = QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setFont(QFont("Courier", 9))
        stats_layout.addWidget(self.stats_text)
        stats_group.setLayout(stats_layout)
        content_layout.addWidget(stats_group)

        content_layout.addStretch()
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)
        self.setLayout(layout)

    def update_data(self, df: pd.DataFrame):
        """Enhanced update with detailed information"""
        if df is None or df.empty:
            self.overview_text.setText("No data loaded")
            self.quality_text.setText("No data loaded")
            self.stats_text.setText("No data loaded")
            return

        try:
            # Basic information
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns
            bool_cols = df.select_dtypes(include=['bool']).columns
            datetime_cols = df.select_dtypes(include=['datetime64']).columns

            # Memory usage by type
            numeric_memory = df[numeric_cols].memory_usage(deep=True).sum() / 1024 ** 2
            categorical_memory = df[categorical_cols].memory_usage(deep=True).sum() / 1024 ** 2
            total_memory = df.memory_usage(deep=True).sum() / 1024 ** 2

            # Overview text
            overview = f"""
Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]:,} columns

Column Types:
- Numeric:      {len(numeric_cols):>3} ({numeric_memory:>6.1f} MB)
- Categorical:  {len(categorical_cols):>3} ({categorical_memory:>6.1f} MB)
- Boolean:      {len(bool_cols):>3}
- DateTime:     {len(datetime_cols):>3}

Total Memory: {total_memory:.2f} MB

First 5 Columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}
"""
            self.overview_text.setText(overview.strip())

            # Quality report
            missing_total = df.isnull().sum().sum()
            missing_percent = (missing_total / (df.shape[0] * df.shape[1])) * 100
            duplicate_rows = df.duplicated().sum()
            constant_cols = [col for col in df.columns if df[col].nunique() == 1]

            quality_report = f"""
Data Quality Issues:
- Missing Values:    {missing_total:>8,} total ({missing_percent:>5.1f}%)
- Duplicate Rows:    {duplicate_rows:>8,}
- Constant Columns:  {len(constant_cols):>8,}

Columns with >50% missing values:
"""
            high_missing_cols = [col for col in df.columns if df[col].isnull().sum() / len(df) > 0.5]
            for col in high_missing_cols[:5]:  # Show first 5
                missing_pct = (df[col].isnull().sum() / len(df)) * 100
                quality_report += f"  - {col}: {missing_pct:.1f}% missing\n"

            if len(high_missing_cols) > 5:
                quality_report += f"  ... and {len(high_missing_cols) - 5} more\n"

            if constant_cols:
                quality_report += f"\nConstant Columns:\n"
                for col in constant_cols[:3]:  # Show first 3
                    quality_report += f"  - {col}\n"
                if len(constant_cols) > 3:
                    quality_report += f"  ... and {len(constant_cols) - 3} more\n"

            self.quality_text.setText(quality_report.strip())

            # Summary statistics
            if len(numeric_cols) > 0:
                stats_df = df[numeric_cols].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(4)
                stats_summary = stats_df.to_string()
            else:
                stats_summary = "No numeric columns for statistical summary"
            self.stats_text.setText(stats_summary)

        except Exception as e:
            error_msg = f"Error generating overview: {str(e)}"
            self.overview_text.setText(error_msg)
            self.quality_text.setText(error_msg)
            self.stats_text.setText(error_msg)


class DataCleaningWidget(QWidget):
    """Enhanced widget for data cleaning operations"""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)

        # --- Missing Values Group ---
        missing_group = QGroupBox("Handle Missing Values")
        missing_layout = QFormLayout()

        self.missing_col_combo = QComboBox()
        self.missing_col_combo.addItem("--- All Columns ---")
        self.missing_col_combo.addItem("--- Select Specific Column ---")

        self.missing_method_combo = QComboBox()
        self.missing_method_combo.addItems([
            "Drop Rows", "Fill with Mean", "Fill with Median", "Fill with Mode",
            "Fill with Custom Value", "Forward Fill", "Backward Fill", "Interpolate"
        ])

        self.custom_fill_input = QLineEdit()
        self.custom_fill_input.setPlaceholderText("Enter value for custom fill")
        self.custom_fill_input.setEnabled(False)

        self.missing_method_combo.currentTextChanged.connect(
            lambda text: self.custom_fill_input.setEnabled("Custom Value" in text)
        )

        missing_layout.addRow(QLabel("Columns:"), self.missing_col_combo)
        missing_layout.addRow(QLabel("Method:"), self.missing_method_combo)
        missing_layout.addRow(QLabel("Custom Value:"), self.custom_fill_input)

        missing_button = QPushButton("Apply Missing Value Handling")
        missing_button.clicked.connect(self.apply_missing_handling)
        missing_layout.addRow(missing_button)

        missing_group.setLayout(missing_layout)
        content_layout.addWidget(missing_group)

        # --- Data Type Conversion Group ---
        type_group = QGroupBox("Data Type Conversion")
        type_layout = QFormLayout()

        self.type_col_combo = QComboBox()
        self.type_col_combo.addItem("--- Select Column ---")

        self.target_type_combo = QComboBox()
        self.target_type_combo.addItems(["Numeric", "DateTime", "Category", "String"])

        type_layout.addRow(QLabel("Column:"), self.type_col_combo)
        type_layout.addRow(QLabel("Convert To:"), self.target_type_combo)

        type_button = QPushButton("Apply Type Conversion")
        type_button.clicked.connect(self.apply_type_conversion)
        type_layout.addRow(type_button)

        type_group.setLayout(type_layout)
        content_layout.addWidget(type_group)

        # --- Transformation Group ---
        transform_group = QGroupBox("Data Transformation")
        transform_layout = QFormLayout()

        self.transform_col_combo = QComboBox()
        self.transform_col_combo.addItem("--- Select Numeric Column ---")

        self.transform_method_combo = QComboBox()
        self.transform_method_combo.addItems([
            "Log Transformation", "Log1p Transformation", "Square Root",
            "Square", "Z-Score Normalization", "Min-Max Scaling", "Robust Scaling"
        ])

        transform_layout.addRow(QLabel("Column:"), self.transform_col_combo)
        transform_layout.addRow(QLabel("Method:"), self.transform_method_combo)

        transform_button = QPushButton("Apply Transformation")
        transform_button.clicked.connect(self.apply_transformation)
        transform_layout.addRow(transform_button)

        transform_group.setLayout(transform_layout)
        content_layout.addWidget(transform_group)

        # --- Utility Operations Group ---
        utility_group = QGroupBox("Utility Operations")
        utility_layout = QVBoxLayout()

        self.remove_duplicates_btn = QPushButton("Remove Duplicate Rows")
        self.remove_duplicates_btn.clicked.connect(self.remove_duplicates)
        utility_layout.addWidget(self.remove_duplicates_btn)

        self.optimize_memory_btn = QPushButton("Optimize Memory Usage")
        self.optimize_memory_btn.clicked.connect(self.apply_memory_optimization)
        utility_layout.addWidget(self.optimize_memory_btn)

        self.extract_features_btn = QPushButton("Extract Date Features")
        self.extract_features_btn.clicked.connect(self.extract_date_features)
        utility_layout.addWidget(self.extract_features_btn)

        utility_group.setLayout(utility_layout)
        content_layout.addWidget(utility_group)

        content_layout.addStretch()
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)
        self.setLayout(layout)

    def update_columns(self, df: pd.DataFrame):
        """Update all column combo boxes with dataframe columns"""
        if df is None or df.empty:
            return

        columns = ["--- All Columns ---", "--- Select Specific Column ---"] + df.columns.tolist()
        numeric_cols = ["--- Select Numeric Column ---"] + df.select_dtypes(include=[np.number]).columns.tolist()

        for combo in [self.missing_col_combo, self.type_col_combo]:
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(columns if combo == self.missing_col_combo else columns[2:])
            combo.blockSignals(False)

        self.transform_col_combo.blockSignals(True)
        self.transform_col_combo.clear()
        self.transform_col_combo.addItems(numeric_cols)
        self.transform_col_combo.blockSignals(False)

    def apply_missing_handling(self):
        col_selection = self.missing_col_combo.currentText()
        method_str = self.missing_method_combo.currentText()

        if col_selection.startswith("---"):
            QMessageBox.warning(self, "Input Error", "Please select columns to process.")
            return

        method_map = {
            "Drop Rows": "drop",
            "Fill with Mean": "mean",
            "Fill with Median": "median",
            "Fill with Mode": "mode",
            "Fill with Custom Value": "custom",
            "Forward Fill": "forward_fill",
            "Backward Fill": "backward_fill",
            "Interpolate": "interpolate"
        }
        method = method_map.get(method_str)

        columns = [] if col_selection == "--- All Columns ---" else [col_selection]
        custom_value = self.custom_fill_input.text() if method == "custom" else None

        if method == "custom" and not custom_value:
            QMessageBox.warning(self, "Input Error", "Please enter a value for custom fill.")
            return

        kwargs = {
            'method': method,
            'columns': columns,
            'custom_value': custom_value
        }
        self.main_window.start_worker("processing", "handle_missing", **kwargs)

    def apply_type_conversion(self):
        col = self.type_col_combo.currentText()
        target_type_str = self.target_type_combo.currentText()

        if col.startswith("---"):
            QMessageBox.warning(self, "Input Error", "Please select a column to convert.")
            return

        target_type_map = {
            "Numeric": "numeric",
            "DateTime": "datetime",
            "Category": "category",
            "String": "string"
        }
        target_type = target_type_map.get(target_type_str)

        kwargs = {
            'column': col,
            'target_type': target_type
        }
        self.main_window.start_worker("processing", "convert_type", **kwargs)

    def apply_transformation(self):
        col = self.transform_col_combo.currentText()
        transform_str = self.transform_method_combo.currentText()

        if col.startswith("---"):
            QMessageBox.warning(self, "Input Error", "Please select a numeric column for transformation.")
            return

        transform_map = {
            "Log Transformation": "log",
            "Log1p Transformation": "log1p",
            "Square Root": "sqrt",
            "Square": "square",
            "Z-Score Normalization": "normalize",
            "Min-Max Scaling": "scale",
            "Robust Scaling": "robust_scale"
        }
        transformation = transform_map.get(transform_str)

        kwargs = {
            'transformation': transformation,
            'column': col
        }
        self.main_window.start_worker("processing", "transform", **kwargs)

    def remove_duplicates(self):
        self.main_window.start_worker("processing", "remove_duplicates")

    def apply_memory_optimization(self):
        self.main_window.start_worker("processing", "optimize_memory")

    def extract_date_features(self):
        self.main_window.start_worker("processing", "extract_features")


# =============================================================================
# VISUALIZATION WIDGET (Enhanced)
# =============================================================================

class VisualizationWidget(QWidget):
    """Enhanced widget for statistical visualizations"""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.current_canvas = None
        self.canvas_stack = QStackedWidget()
        self.figure_canvases = {}
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout()

        # --- Control Panel (Left) ---
        control_panel = QFrame()
        control_panel.setFrameShape(QFrame.Shape.StyledPanel)
        control_panel.setMaximumWidth(350)
        control_layout = QVBoxLayout()

        # Plot Type Selector
        plot_type_group = QGroupBox("Plot Type")
        plot_type_layout = QFormLayout()
        self.plot_type_combo = QComboBox()
        self.plot_type_combo.addItems([
            "Histogram", "Density Plot", "Scatter Plot", "Box Plot",
            "Violin Plot", "Line Plot", "Bar Plot", "Count Plot",
            "Heatmap", "Pair Plot", "K-M Survival Plot"
        ])
        self.plot_type_combo.currentTextChanged.connect(self.update_plot_controls)
        plot_type_layout.addRow(QLabel("Select:"), self.plot_type_combo)
        plot_type_group.setLayout(plot_type_layout)
        control_layout.addWidget(plot_type_group)

        # Plot Controls (Dynamic)
        self.dynamic_controls_widget = QWidget()
        self.dynamic_controls_layout = QVBoxLayout()
        self.dynamic_controls_widget.setLayout(self.dynamic_controls_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.dynamic_controls_widget)
        scroll.setMaximumHeight(400)
        control_layout.addWidget(scroll)

        # Plot Actions
        actions_group = QGroupBox("Plot Actions")
        actions_layout = QVBoxLayout()

        self.plot_button = QPushButton("Generate Plot")
        self.plot_button.clicked.connect(self.generate_plot)
        actions_layout.addWidget(self.plot_button)

        self.save_plot_btn = QPushButton("Save Plot")
        self.save_plot_btn.clicked.connect(self.save_plot)
        self.save_plot_btn.setEnabled(False)
        actions_layout.addWidget(self.save_plot_btn)

        self.clear_plot_btn = QPushButton("Clear Plot")
        self.clear_plot_btn.clicked.connect(self.clear_plot)
        actions_layout.addWidget(self.clear_plot_btn)

        actions_group.setLayout(actions_layout)
        control_layout.addWidget(actions_group)

        control_layout.addStretch()
        control_panel.setLayout(control_layout)
        main_layout.addWidget(control_panel)

        # --- Plot Area (Right) ---
        plot_area = QVBoxLayout()

        # Toolbar for plot actions
        plot_toolbar = QHBoxLayout()
        self.current_plot_label = QLabel("No plot generated")
        plot_toolbar.addWidget(self.current_plot_label)
        plot_toolbar.addStretch()

        plot_area.addLayout(plot_toolbar)

        # Canvas area
        self.canvas_placeholder = QLabel(
            "Load data and select a plot type to begin.\n\n"
            "Available plots:\n"
            "• Histogram/Density: Distribution of numeric variables\n"
            "• Scatter Plot: Relationship between two numeric variables\n"
            "• Box/Violin Plot: Distribution by categories\n"
            "• Line Plot: Trends over time/sequence\n"
            "• Bar/Count Plot: Categorical data visualization\n"
            "• Heatmap: Correlation matrix visualization\n"
            "• Survival Plot: Time-to-event analysis"
        )
        self.canvas_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_placeholder.setStyleSheet("QLabel { color: gray; font-style: italic; }")
        self.canvas_stack.addWidget(self.canvas_placeholder)

        plot_area.addWidget(self.canvas_stack)
        main_layout.addLayout(plot_area)

        self.setLayout(main_layout)
        self.update_plot_controls(self.plot_type_combo.currentText())

    def clear_dynamic_controls(self):
        """Remove all widgets from dynamic controls layout"""
        while self.dynamic_controls_layout.count():
            child = self.dynamic_controls_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def update_plot_controls(self, plot_type: str):
        """Update controls based on selected plot type"""
        self.clear_dynamic_controls()

        df = self.main_window.df
        if df is None or df.empty:
            no_data_label = QLabel("No data loaded. Please load a dataset first.")
            no_data_label.setStyleSheet("QLabel { color: red; font-weight: bold; }")
            self.dynamic_controls_layout.addWidget(no_data_label)
            return

        controls_group = QGroupBox(f"{plot_type} Parameters")
        controls_layout = QFormLayout()

        # Get column lists
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        all_cols = df.columns.tolist()

        if plot_type in ["Histogram", "Density Plot"]:
            x_combo = QComboBox()
            x_combo.addItem("--- Select Variable ---")
            x_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Variable (X):"), x_combo)

            if plot_type == "Histogram":
                bins_spin = QSpinBox()
                bins_spin.setRange(5, 100)
                bins_spin.setValue(20)
                controls_layout.addRow(QLabel("Number of Bins:"), bins_spin)

            group_check = QCheckBox("Group by category")
            controls_layout.addRow(group_check)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Group Variable ---")
            group_combo.addItems(categorical_cols)
            group_combo.setEnabled(False)
            group_check.toggled.connect(group_combo.setEnabled)
            controls_layout.addRow(QLabel("Group By:"), group_combo)

        elif plot_type == "Scatter Plot":
            x_combo = QComboBox()
            x_combo.addItem("--- Select X Variable ---")
            x_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("X Variable:"), x_combo)

            y_combo = QComboBox()
            y_combo.addItem("--- Select Y Variable ---")
            y_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Y Variable:"), y_combo)

            group_check = QCheckBox("Color by category")
            controls_layout.addRow(group_check)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Color Variable ---")
            group_combo.addItems(categorical_cols)
            group_combo.setEnabled(False)
            group_check.toggled.connect(group_combo.setEnabled)
            controls_layout.addRow(QLabel("Color By:"), group_combo)

        elif plot_type in ["Box Plot", "Violin Plot"]:
            y_combo = QComboBox()
            y_combo.addItem("--- Select Numeric Variable ---")
            y_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Numeric Variable (Y):"), y_combo)

            x_combo = QComboBox()
            x_combo.addItem("--- Select Category Variable ---")
            x_combo.addItems(categorical_cols)
            controls_layout.addRow(QLabel("Category Variable (X):"), x_combo)

        elif plot_type == "Line Plot":
            x_combo = QComboBox()
            x_combo.addItem("--- Select X Variable ---")
            x_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("X Variable:"), x_combo)

            y_combo = QComboBox()
            y_combo.addItem("--- Select Y Variable ---")
            y_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Y Variable:"), y_combo)

            group_check = QCheckBox("Group by category")
            controls_layout.addRow(group_check)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Group Variable ---")
            group_combo.addItems(categorical_cols)
            group_combo.setEnabled(False)
            group_check.toggled.connect(group_combo.setEnabled)
            controls_layout.addRow(QLabel("Group By:"), group_combo)

        elif plot_type in ["Bar Plot", "Count Plot"]:
            x_combo = QComboBox()
            x_combo.addItem("--- Select Category Variable ---")
            x_combo.addItems(categorical_cols)
            controls_layout.addRow(QLabel("Category Variable (X):"), x_combo)

            if plot_type == "Bar Plot":
                y_check = QCheckBox("Use numeric variable for height")
                controls_layout.addRow(y_check)

                y_combo = QComboBox()
                y_combo.addItem("--- Select Numeric Variable ---")
                y_combo.addItems(numeric_cols)
                y_combo.setEnabled(False)
                y_check.toggled.connect(y_combo.setEnabled)
                controls_layout.addRow(QLabel("Numeric Variable (Y):"), y_combo)

        elif plot_type == "Heatmap":
            corr_method_combo = QComboBox()
            corr_method_combo.addItems(["Pearson", "Spearman", "Kendall"])
            controls_layout.addRow(QLabel("Correlation Method:"), corr_method_combo)

            annot_check = QCheckBox("Show correlation values")
            annot_check.setChecked(True)
            controls_layout.addRow(annot_check)

        elif plot_type == "Pair Plot":
            vars_list = QListWidget()
            vars_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
            for col in numeric_cols[:10]:  # Limit to first 10 for performance
                vars_list.addItem(col)
            controls_layout.addRow(QLabel("Select Variables:"), vars_list)

            group_check = QCheckBox("Color by category")
            controls_layout.addRow(group_check)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Color Variable ---")
            group_combo.addItems(categorical_cols)
            group_combo.setEnabled(False)
            group_check.toggled.connect(group_combo.setEnabled)
            controls_layout.addRow(QLabel("Color By:"), group_combo)

        elif plot_type == "K-M Survival Plot":
            time_combo = QComboBox()
            time_combo.addItem("--- Select Time Variable ---")
            time_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Time to Event:"), time_combo)

            event_combo = QComboBox()
            event_combo.addItem("--- Select Event Variable ---")
            event_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Event (0/1):"), event_combo)

            group_check = QCheckBox("Group by category")
            controls_layout.addRow(group_check)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Group Variable ---")
            group_combo.addItems(categorical_cols)
            group_combo.setEnabled(False)
            group_check.toggled.connect(group_combo.setEnabled)
            controls_layout.addRow(QLabel("Group By:"), group_combo)

        controls_group.setLayout(controls_layout)
        self.dynamic_controls_layout.addWidget(controls_group)

    def generate_plot(self):
        """Generate the selected plot"""
        if self.main_window.df is None or self.main_window.df.empty:
            QMessageBox.warning(self, "Data Error", "Please load a dataset first.")
            return

        plot_type = self.plot_type_combo.currentText()
        df = self.main_window.df.copy()

        canvas_key = f"{plot_type}_{datetime.now().strftime('%H%M%S')}"
        canvas = self.get_plot_canvas(canvas_key)
        canvas.clear()

        try:
            if plot_type in ["Histogram", "Density Plot"]:
                self._create_distribution_plot(canvas, plot_type, df)
            elif plot_type == "Scatter Plot":
                self._create_scatter_plot(canvas, df)
            elif plot_type in ["Box Plot", "Violin Plot"]:
                self._create_categorical_plot(canvas, plot_type, df)
            elif plot_type == "Line Plot":
                self._create_line_plot(canvas, df)
            elif plot_type in ["Bar Plot", "Count Plot"]:
                self._create_bar_plot(canvas, plot_type, df)
            elif plot_type == "Heatmap":
                self._create_heatmap(canvas, df)
            elif plot_type == "Pair Plot":
                self._create_pair_plot(canvas, df)
            elif plot_type == "K-M Survival Plot":
                self._create_survival_plot(canvas, df)

            canvas.fig.tight_layout()
            canvas.draw()
            self.switch_canvas(canvas)
            self.current_plot_label.setText(f"Current: {plot_type}")
            self.save_plot_btn.setEnabled(True)

        except Exception as e:
            QMessageBox.critical(self, f"{plot_type} Error", f"Failed to generate plot: {str(e)}")
            logger.error(f"Plot generation error: {str(e)}")

    def _create_distribution_plot(self, canvas, plot_type: str, df: pd.DataFrame):
        """Create histogram or density plot"""
        controls = self._get_controls()
        x_var = controls[0].currentText()

        if x_var.startswith("---"):
            raise ValueError("Please select a variable")

        group_var = controls[3].currentText() if controls[1].isChecked() else None

        data = df.dropna(subset=[x_var] + ([group_var] if group_var else []))

        if plot_type == "Histogram":
            bins = controls[2].value() if len(controls) > 2 else 20
            if group_var and not group_var.startswith("---"):
                for group in data[group_var].unique():
                    group_data = data[data[group_var] == group][x_var]
                    canvas.axes.hist(group_data, bins=bins, alpha=0.7, label=str(group))
                canvas.axes.legend()
            else:
                canvas.axes.hist(data[x_var], bins=bins, alpha=0.7)
            canvas.axes.set_ylabel('Frequency')
        else:  # Density Plot
            if group_var and not group_var.startswith("---"):
                for group in data[group_var].unique():
                    group_data = data[data[group_var] == group][x_var]
                    group_data.plot.density(ax=canvas.axes, label=str(group))
                canvas.axes.legend()
            else:
                data[x_var].plot.density(ax=canvas.axes)
            canvas.axes.set_ylabel('Density')

        canvas.axes.set_xlabel(x_var)
        canvas.axes.set_title(f'{plot_type} of {x_var}')
        canvas.axes.grid(True, alpha=0.3)

    def _create_scatter_plot(self, canvas, df: pd.DataFrame):
        """Create scatter plot"""
        controls = self._get_controls()
        x_var, y_var = controls[0].currentText(), controls[1].currentText()

        if x_var.startswith("---") or y_var.startswith("---"):
            raise ValueError("Please select both X and Y variables")

        color_var = controls[3].currentText() if controls[2].isChecked() else None

        data = df.dropna(subset=[x_var, y_var] + ([color_var] if color_var else []))

        if color_var and not color_var.startswith("---"):
            sns.scatterplot(data=data, x=x_var, y=y_var, hue=color_var, ax=canvas.axes)
        else:
            sns.scatterplot(data=data, x=x_var, y=y_var, ax=canvas.axes)

        canvas.axes.set_title(f'Scatter Plot: {y_var} vs {x_var}')
        canvas.axes.grid(True, alpha=0.3)

    def _create_categorical_plot(self, canvas, plot_type: str, df: pd.DataFrame):
        """Create box or violin plot"""
        controls = self._get_controls()
        y_var, x_var = controls[0].currentText(), controls[1].currentText()

        if y_var.startswith("---") or x_var.startswith("---"):
            raise ValueError("Please select both variables")

        data = df.dropna(subset=[x_var, y_var])

        if plot_type == "Box Plot":
            sns.boxplot(data=data, x=x_var, y=y_var, ax=canvas.axes)
        else:  # Violin Plot
            sns.violinplot(data=data, x=x_var, y=y_var, ax=canvas.axes)

        canvas.axes.set_title(f'{plot_type} of {y_var} by {x_var}')
        canvas.axes.tick_params(axis='x', rotation=45)

    def _create_line_plot(self, canvas, df: pd.DataFrame):
        """Create line plot"""
        controls = self._get_controls()
        x_var, y_var = controls[0].currentText(), controls[1].currentText()

        if x_var.startswith("---") or y_var.startswith("---"):
            raise ValueError("Please select both X and Y variables")

        group_var = controls[3].currentText() if controls[2].isChecked() else None

        data = df.dropna(subset=[x_var, y_var] + ([group_var] if group_var else []))
        data = data.sort_values(x_var)

        if group_var and not group_var.startswith("---"):
            sns.lineplot(data=data, x=x_var, y=y_var, hue=group_var, ax=canvas.axes)
        else:
            sns.lineplot(data=data, x=x_var, y=y_var, ax=canvas.axes)

        canvas.axes.set_title(f'Line Plot: {y_var} over {x_var}')
        canvas.axes.grid(True, alpha=0.3)

    def _create_bar_plot(self, canvas, plot_type: str, df: pd.DataFrame):
        """Create bar or count plot"""
        controls = self._get_controls()
        x_var = controls[0].currentText()

        if x_var.startswith("---"):
            raise ValueError("Please select a category variable")

        if plot_type == "Bar Plot" and controls[1].isChecked():
            y_var = controls[2].currentText()
            if y_var.startswith("---"):
                raise ValueError("Please select a numeric variable")
            data = df.dropna(subset=[x_var, y_var])
            sns.barplot(data=data, x=x_var, y=y_var, ax=canvas.axes, estimator=np.mean)
            canvas.axes.set_ylabel(f'Mean of {y_var}')
        else:
            data = df.dropna(subset=[x_var])
            sns.countplot(data=data, x=x_var, ax=canvas.axes)
            canvas.axes.set_ylabel('Count')

        canvas.axes.set_title(f'{plot_type} of {x_var}')
        canvas.axes.tick_params(axis='x', rotation=45)

    def _create_heatmap(self, canvas, df: pd.DataFrame):
        """Create correlation heatmap"""
        controls = self._get_controls()
        method_map = {"Pearson": "pearson", "Spearman": "spearman", "Kendall": "kendall"}
        method = method_map.get(controls[0].currentText(), "pearson")
        show_annot = controls[1].isChecked()

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            raise ValueError("Need at least 2 numeric columns for heatmap")

        corr_matrix = df[numeric_cols].corr(method=method)

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=show_annot, cmap='coolwarm',
                    center=0, square=True, ax=canvas.axes, fmt='.2f')
        canvas.axes.set_title(f'Correlation Heatmap ({method})')

    def _create_pair_plot(self, canvas, df: pd.DataFrame):
        """Create pair plot (limited implementation)"""
        controls = self._get_controls()
        selected_vars = [item.text() for item in controls[0].selectedItems()]

        if len(selected_vars) < 2:
            raise ValueError("Please select at least 2 variables")

        color_var = controls[2].currentText() if controls[1].isChecked() else None
        data = df[selected_vars + ([color_var] if color_var else [])].dropna()

        # Create scatter plot matrix manually
        n_vars = len(selected_vars)
        fig, axes = plt.subplots(n_vars, n_vars, figsize=(12, 12))
        fig.suptitle('Pair Plot', fontsize=16)

        for i, var1 in enumerate(selected_vars):
            for j, var2 in enumerate(selected_vars):
                ax = axes[i, j]
                if i == j:
                    # Diagonal: histogram
                    ax.hist(data[var1].dropna(), bins=20, alpha=0.7)
                    ax.set_ylabel('Frequency')
                else:
                    # Off-diagonal: scatter plot
                    if color_var and not color_var.startswith("---"):
                        for category in data[color_var].unique():
                            subset = data[data[color_var] == category]
                            ax.scatter(subset[var2], subset[var1], alpha=0.6, label=str(category))
                        if i == 0 and j == n_vars - 1:
                            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                    else:
                        ax.scatter(data[var2], data[var1], alpha=0.6)

                if i == n_vars - 1:
                    ax.set_xlabel(var2)
                if j == 0:
                    ax.set_ylabel(var1)

        canvas.fig = fig
        canvas.axes = axes

    def _create_survival_plot(self, canvas, df: pd.DataFrame):
        """Create Kaplan-Meier survival plot"""
        controls = self._get_controls()
        time_var = controls[0].currentText()
        event_var = controls[1].currentText()

        if time_var.startswith("---") or event_var.startswith("---"):
            raise ValueError("Please select both time and event variables")

        group_var = controls[3].currentText() if controls[2].isChecked() else None

        data = df.dropna(subset=[time_var, event_var] + ([group_var] if group_var else []))
        kmf = KaplanMeierFitter()

        if group_var and not group_var.startswith("---"):
            for group in data[group_var].unique():
                group_data = data[data[group_var] == group]
                kmf.fit(group_data[time_var], group_data[event_var], label=str(group))
                kmf.plot_survival_function(ax=canvas.axes)
        else:
            kmf.fit(data[time_var], data[event_var], label='Overall')
            kmf.plot_survival_function(ax=canvas.axes)

        canvas.axes.set_title('Kaplan-Meier Survival Curve')
        canvas.axes.set_xlabel('Time')
        canvas.axes.set_ylabel('Survival Probability')
        canvas.axes.grid(True, alpha=0.3)
        canvas.axes.legend()

    def _get_controls(self) -> list:
        """Get all control widgets from dynamic layout"""
        controls = []
        if self.dynamic_controls_layout.count() > 0:
            group_box = self.dynamic_controls_layout.itemAt(0).widget()
            if group_box:
                form_layout = group_box.layout()
                if form_layout:
                    for i in range(form_layout.rowCount()):
                        item = form_layout.itemAt(i, QFormLayout.ItemRole.FieldRole)
                        if item and item.widget():
                            controls.append(item.widget())
        return controls

    def get_plot_canvas(self, plot_key: str) -> MplCanvas:
        """Get or create plot canvas"""
        if plot_key not in self.figure_canvases:
            canvas = MplCanvas(self, width=8, height=6, dpi=100)
            self.figure_canvases[plot_key] = canvas
            self.canvas_stack.addWidget(canvas)
        return self.figure_canvases[plot_key]

    def switch_canvas(self, canvas: MplCanvas):
        """Switch to specified canvas"""
        if canvas in self.figure_canvases.values():
            self.canvas_stack.setCurrentWidget(canvas)

    def save_plot(self):
        """Save current plot to file"""
        current_widget = self.canvas_stack.currentWidget()
        if (current_widget and
                current_widget != self.canvas_placeholder and
                hasattr(current_widget, 'fig')):

            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save Plot", f"plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                "PNG Files (*.png);;PDF Files (*.pdf);;SVG Files (*.svg)"
            )

            if file_path:
                try:
                    current_widget.fig.savefig(file_path, dpi=300, bbox_inches='tight')
                    QMessageBox.information(self, "Success", f"Plot saved to:\n{file_path}")
                except Exception as e:
                    QMessageBox.critical(self, "Save Error", f"Failed to save plot: {str(e)}")

    def clear_plot(self):
        """Clear current plot"""
        self.canvas_stack.setCurrentWidget(self.canvas_placeholder)
        self.current_plot_label.setText("No plot generated")
        self.save_plot_btn.setEnabled(False)

    def update_columns(self, df: pd.DataFrame):
        """Update when new data is loaded"""
        self.update_plot_controls(self.plot_type_combo.currentText())


# =============================================================================
# ANALYSIS WIDGET (Enhanced)
# =============================================================================

class AnalysisWidget(QWidget):
    """Enhanced widget for statistical analysis"""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout()

        # --- Control Panel (Left) ---
        control_panel = QFrame()
        control_panel.setFrameShape(QFrame.Shape.StyledPanel)
        control_panel.setMaximumWidth(400)
        control_layout = QVBoxLayout()

        # Analysis Type Selector
        analysis_group = QGroupBox("Analysis Type")
        analysis_layout = QFormLayout()
        self.analysis_type_combo = QComboBox()
        self.analysis_type_combo.addItems([
            "Descriptive Statistics", "T-Test / Mann-Whitney U",
            "ANOVA / Kruskal-Wallis", "Correlation Analysis",
            "Linear/Logistic Regression", "Chi-Square Test",
            "Survival Analysis (KM/Log-Rank)"
        ])
        self.analysis_type_combo.currentTextChanged.connect(self.update_analysis_controls)
        analysis_layout.addRow(QLabel("Select:"), self.analysis_type_combo)
        analysis_group.setLayout(analysis_layout)
        control_layout.addWidget(analysis_group)

        # Analysis Controls
        self.dynamic_controls_widget = QWidget()
        self.dynamic_controls_layout = QVBoxLayout()
        self.dynamic_controls_widget.setLayout(self.dynamic_controls_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.dynamic_controls_widget)
        control_layout.addWidget(scroll)

        # Analysis Actions
        actions_group = QGroupBox("Analysis Actions")
        actions_layout = QVBoxLayout()

        self.analyze_button = QPushButton("Run Analysis")
        self.analyze_button.clicked.connect(self.run_analysis)
        actions_layout.addWidget(self.analyze_button)

        self.export_results_btn = QPushButton("Export Results")
        self.export_results_btn.clicked.connect(self.export_results)
        self.export_results_btn.setEnabled(False)
        actions_layout.addWidget(self.export_results_btn)

        actions_group.setLayout(actions_layout)
        control_layout.addWidget(actions_group)

        control_layout.addStretch()
        control_panel.setLayout(control_layout)
        main_layout.addWidget(control_panel)

        # --- Results Area (Right) ---
        results_group = QGroupBox("Analysis Results")
        results_layout = QVBoxLayout()

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(QFont("Courier", 9))
        results_layout.addWidget(self.results_text)

        results_group.setLayout(results_layout)
        main_layout.addWidget(results_group)

        self.setLayout(main_layout)
        self.update_analysis_controls(self.analysis_type_combo.currentText())

    def clear_dynamic_controls(self):
        """Clear dynamic controls"""
        while self.dynamic_controls_layout.count():
            child = self.dynamic_controls_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def update_analysis_controls(self, analysis_type: str):
        """Update analysis controls based on selected type"""
        self.clear_dynamic_controls()
        self.results_text.clear()

        df = self.main_window.df
        if df is None or df.empty:
            no_data_label = QLabel("No data loaded. Please load a dataset first.")
            no_data_label.setStyleSheet("QLabel { color: red; font-weight: bold; }")
            self.dynamic_controls_layout.addWidget(no_data_label)
            return

        controls_group = QGroupBox(f"{analysis_type} Parameters")
        controls_layout = QFormLayout()

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        all_cols = df.columns.tolist()

        if analysis_type == "Descriptive Statistics":
            vars_list = QListWidget()
            vars_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
            for col in numeric_cols:
                vars_list.addItem(col)
            controls_layout.addRow(QLabel("Select Variables:"), vars_list)

        elif analysis_type == "T-Test / Mann-Whitney U":
            test_type_combo = QComboBox()
            test_type_combo.addItems(["Independent T-Test", "Mann-Whitney U Test"])
            controls_layout.addRow(QLabel("Test Type:"), test_type_combo)

            var_combo = QComboBox()
            var_combo.addItem("--- Select Numeric Variable ---")
            var_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Dependent Variable:"), var_combo)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Group Variable ---")
            group_combo.addItems(categorical_cols)
            controls_layout.addRow(QLabel("Group Variable:"), group_combo)

        elif analysis_type == "ANOVA / Kruskal-Wallis":
            test_type_combo = QComboBox()
            test_type_combo.addItems(["One-Way ANOVA", "Kruskal-Wallis Test"])
            controls_layout.addRow(QLabel("Test Type:"), test_type_combo)

            var_combo = QComboBox()
            var_combo.addItem("--- Select Numeric Variable ---")
            var_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Dependent Variable:"), var_combo)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Group Variable ---")
            group_combo.addItems(categorical_cols)
            controls_layout.addRow(QLabel("Group Variable:"), group_combo)

        elif analysis_type == "Correlation Analysis":
            vars_list = QListWidget()
            vars_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
            for col in numeric_cols:
                vars_list.addItem(col)
            controls_layout.addRow(QLabel("Select Variables:"), vars_list)

            method_combo = QComboBox()
            method_combo.addItems(["Pearson", "Spearman", "Kendall"])
            controls_layout.addRow(QLabel("Method:"), method_combo)

        elif analysis_type == "Linear/Logistic Regression":
            reg_type_combo = QComboBox()
            reg_type_combo.addItems(["Linear Regression", "Logistic Regression"])
            controls_layout.addRow(QLabel("Regression Type:"), reg_type_combo)

            dep_var_combo = QComboBox()
            dep_var_combo.addItem("--- Select Dependent Variable ---")
            dep_var_combo.addItems(all_cols)
            controls_layout.addRow(QLabel("Dependent Variable:"), dep_var_combo)

            indep_vars_list = QListWidget()
            indep_vars_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
            for col in all_cols:
                indep_vars_list.addItem(col)
            controls_layout.addRow(QLabel("Independent Variables:"), indep_vars_list)

        elif analysis_type == "Chi-Square Test":
            var1_combo = QComboBox()
            var1_combo.addItem("--- Select First Variable ---")
            var1_combo.addItems(categorical_cols)
            controls_layout.addRow(QLabel("Variable 1:"), var1_combo)

            var2_combo = QComboBox()
            var2_combo.addItem("--- Select Second Variable ---")
            var2_combo.addItems(categorical_cols)
            controls_layout.addRow(QLabel("Variable 2:"), var2_combo)

        elif analysis_type == "Survival Analysis (KM/Log-Rank)":
            time_combo = QComboBox()
            time_combo.addItem("--- Select Time Variable ---")
            time_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Time to Event:"), time_combo)

            event_combo = QComboBox()
            event_combo.addItem("--- Select Event Variable ---")
            event_combo.addItems(numeric_cols)
            controls_layout.addRow(QLabel("Event Variable (0/1):"), event_combo)

            group_check = QCheckBox("Compare groups (Log-Rank Test)")
            controls_layout.addRow(group_check)

            group_combo = QComboBox()
            group_combo.addItem("--- Select Group Variable ---")
            group_combo.addItems(categorical_cols)
            group_combo.setEnabled(False)
            group_check.toggled.connect(group_combo.setEnabled)
            controls_layout.addRow(QLabel("Group Variable:"), group_combo)

        controls_group.setLayout(controls_layout)
        self.dynamic_controls_layout.addWidget(controls_group)

    def run_analysis(self):
        """Run the selected analysis"""
        if self.main_window.df is None or self.main_window.df.empty:
            QMessageBox.warning(self, "Data Error", "Please load a dataset first.")
            return

        analysis_type = self.analysis_type_combo.currentText()
        kwargs = {}
        worker_operation = ""

        try:
            if analysis_type == "Descriptive Statistics":
                selected_vars = self._get_selected_items(0)
                if not selected_vars:
                    raise ValueError("Please select at least one variable")
                kwargs = {'columns': selected_vars}
                worker_operation = "descriptive"

            elif analysis_type == "T-Test / Mann-Whitney U":
                test_type = self._get_control_value(0)
                var = self._get_control_value(1)
                group_var = self._get_control_value(2)

                if var.startswith("---") or group_var.startswith("---"):
                    raise ValueError("Please select both dependent and group variables")

                kwargs = {'variable': var, 'group_variable': group_var}
                worker_operation = "ttest" if "T-Test" in test_type else "mannwhitney"

            elif analysis_type == "ANOVA / Kruskal-Wallis":
                test_type = self._get_control_value(0)
                var = self._get_control_value(1)
                group_var = self._get_control_value(2)

                if var.startswith("---") or group_var.startswith("---"):
                    raise ValueError("Please select both dependent and group variables")

                kwargs = {'dependent_variable': var, 'group_variable': group_var}
                worker_operation = "anova" if "ANOVA" in test_type else "kruskal"

            elif analysis_type == "Correlation Analysis":
                selected_vars = self._get_selected_items(0)
                method = self._get_control_value(1).lower()

                if len(selected_vars) < 2:
                    raise ValueError("Please select at least 2 variables for correlation analysis")

                kwargs = {'columns': selected_vars, 'method': method}
                worker_operation = "correlation"

            elif analysis_type == "Linear/Logistic Regression":
                reg_type = self._get_control_value(0)
                dep_var = self._get_control_value(1)
                indep_vars = self._get_selected_items(2)

                if dep_var.startswith("---"):
                    raise ValueError("Please select a dependent variable")
                if not indep_vars:
                    raise ValueError("Please select at least one independent variable")

                kwargs = {
                    'dependent_variable': dep_var,
                    'independent_variables': indep_vars,
                    'regression_type': 'linear' if 'Linear' in reg_type else 'logistic'
                }
                worker_operation = "regression"

            elif analysis_type == "Chi-Square Test":
                var1 = self._get_control_value(0)
                var2 = self._get_control_value(1)

                if var1.startswith("---") or var2.startswith("---"):
                    raise ValueError("Please select both variables")

                kwargs = {'variable1': var1, 'variable2': var2}
                worker_operation = "chi2"

            elif analysis_type == "Survival Analysis (KM/Log-Rank)":
                time_var = self._get_control_value(0)
                event_var = self._get_control_value(1)
                group_check = self._get_control_value(2)
                group_var = self._get_control_value(3) if group_check else None

                if time_var.startswith("---") or event_var.startswith("---"):
                    raise ValueError("Please select both time and event variables")

                kwargs = {
                    'time_variable': time_var,
                    'event_variable': event_var,
                    'group_variable': group_var if group_var and not group_var.startswith("---") else None
                }
                worker_operation = "survival"

            self.main_window.start_worker("analysis", worker_operation, **kwargs)

        except Exception as e:
            QMessageBox.critical(self, "Analysis Error", str(e))

    def _get_control_value(self, index: int):
        """Get value from control at specified index"""
        controls = self._get_controls()
        if index < len(controls):
            widget = controls[index]
            if isinstance(widget, QComboBox):
                return widget.currentText()
            elif isinstance(widget, QCheckBox):
                return widget.isChecked()
            elif isinstance(widget, QListWidget):
                return [item.text() for item in widget.selectedItems()]
        return None

    def _get_selected_items(self, index: int) -> List[str]:
        """Get selected items from list widget"""
        controls = self._get_controls()
        if index < len(controls):
            widget = controls[index]
            if isinstance(widget, QListWidget):
                return [item.text() for item in widget.selectedItems()]
        return []

    def _get_controls(self) -> list:
        """Get all control widgets"""
        controls = []
        if self.dynamic_controls_layout.count() > 0:
            group_box = self.dynamic_controls_layout.itemAt(0).widget()
            if group_box:
                form_layout = group_box.layout()
                if form_layout:
                    for i in range(form_layout.rowCount()):
                        item = form_layout.itemAt(i, QFormLayout.ItemRole.FieldRole)
                        if item and item.widget():
                            controls.append(item.widget())
        return controls

    def analysis_finished(self, results: Dict, operation: str):
        """Handle completed analysis"""
        try:
            formatted_results = self.format_results(results, operation)
            self.results_text.setText(formatted_results)
            self.export_results_btn.setEnabled(True)
        except Exception as e:
            self.results_text.setText(f"Error formatting results: {str(e)}")

    def format_results(self, results: Dict, operation: str) -> str:
        """Format analysis results for display"""
        output = f"=== ANALYSIS RESULTS ===\n"
        output += f"Analysis Type: {operation.upper()}\n"
        output += f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        if operation == "descriptive":
            for var, stats in results.items():
                output += f"Variable: {var}\n"
                output += f"  N: {stats['N']:,}\n"
                output += f"  Missing: {stats['Missing']:,}\n"
                output += f"  Mean: {stats['Mean']:.4f}\n"
                output += f"  Median: {stats['Median']:.4f}\n"
                output += f"  Std Dev: {stats['Std']:.4f}\n"
                output += f"  Min: {stats['Min']:.4f}\n"
                output += f"  Max: {stats['Max']:.4f}\n"
                output += f"  Q1: {stats['Q1']:.4f}\n"
                output += f"  Q3: {stats['Q3']:.4f}\n"
                output += f"  IQR: {stats['IQR']:.4f}\n"
                output += f"  Skewness: {stats['Skewness']:.4f}\n"
                output += f"  Kurtosis: {stats['Kurtosis']:.4f}\n\n"

        elif operation in ["ttest", "mannwhitney"]:
            output += f"Test Statistic: {results['statistic']:.4f}\n"
            output += f"P-Value: {results['p_value']:.4e}\n\n"

            if operation == "ttest":
                output += f"Equal Variance: {results['equal_variance']}\n"
                if results.get('levene_p'):
                    output += f"Levene's Test P: {results['levene_p']:.4e}\n"
                output += "\n"

            output += "Group Statistics:\n"
            for group in ['group1', 'group2']:
                g_data = results[group]
                output += f"  {g_data['name']}:\n"
                output += f"    N: {g_data['n']:,}\n"
                output += f"    Mean: {g_data['mean']:.4f}\n"
                output += f"    Std: {g_data['std']:.4f}\n"
                output += f"    Median: {g_data['median']:.4f}\n\n"

        elif operation in ["anova", "kruskal"]:
            output += f"{'F' if operation == 'anova' else 'H'}-Statistic: {results['f_statistic'] if operation == 'anova' else results['h_statistic']:.4f}\n"
            output += f"P-Value: {results['p_value']:.4e}\n\n"

            output += "Group Statistics:\n"
            for group, stats in results['group_stats'].items():
                output += f"  {group}:\n"
                output += f"    N: {stats['n']:,}\n"
                output += f"    Mean: {stats['mean']:.4f}\n"
                output += f"    Std: {stats['std']:.4f}\n"
                output += f"    Median: {stats['median']:.4f}\n\n"

        elif operation == "correlation":
            output += f"Correlation Method: {results['method']}\n\n"
            output += "Correlation Matrix:\n"
            corr_matrix = results['correlation_matrix']
            pvalue_matrix = results['pvalue_matrix']

            # Show first few variables for readability
            variables = list(corr_matrix.keys())[:6]  # Limit to 6 for display
            output += "          " + "".join(f"{var:>12}" for var in variables) + "\n"

            for var1 in variables:
                output += f"{var1:>8} "
                for var2 in variables:
                    corr = corr_matrix[var1][var2]
                    pval = pvalue_matrix[var1][var2]
                    sig = "*" if pval < 0.05 else " " if pval < 0.1 else " "
                    output += f"{corr:>11.3f}{sig}"
                output += "\n"
            output += "\n* p < 0.05\n"

        elif operation == "regression":
            reg_type = results['type']
            output += f"Regression Type: {reg_type.upper()}\n\n"

            if reg_type == 'linear':
                output += f"R-squared: {results['rsquared']:.4f}\n"
                output += f"Adj. R-squared: {results['rsquared_adj']:.4f}\n"
                output += f"F-statistic: {results['f_statistic']:.4f}\n"
                output += f"F p-value: {results['f_pvalue']:.4e}\n"
                output += f"AIC: {results['aic']:.2f}\n"
                output += f"BIC: {results['bic']:.2f}\n\n"
            else:
                output += f"Pseudo R-squared: {results['prsquared']:.4f}\n"
                output += f"LLR: {results['llr']:.4f}\n"
                output += f"LLR p-value: {results['llr_pvalue']:.4e}\n"
                output += f"AIC: {results['aic']:.2f}\n"
                output += f"BIC: {results['bic']:.2f}\n\n"

            output += "Coefficients:\n"
            output += "Variable           Coef      Std Err    P>|t|     [0.025      0.975]\n"
            output += "-" * 70 + "\n"

            for var, coef in results['coefficients'].items():
                pval = results['pvalues'][var]
                ci_low, ci_high = results['conf_int'][var]
                output += f"{var:<18} {coef:>9.4f} {'':>9} {pval:>8.3f} {ci_low:>10.4f} {ci_high:>10.4f}\n"

        elif operation == "chi2":
            output += f"Chi-square Statistic: {results['chi2_statistic']:.4f}\n"
            output += f"P-Value: {results['p_value']:.4e}\n"
            output += f"Degrees of Freedom: {results['degrees_of_freedom']}\n\n"

            output += "Contingency Table:\n"
            contingency = results['contingency_table']
            # Simplified display of contingency table
            vars = list(contingency.keys())
            output += "         " + "".join(f"{v:>10}" for v in vars) + "\n"
            for row_var, row_data in contingency.items():
                output += f"{row_var:>8} "
                for col_var in vars:
                    output += f"{row_data.get(col_var, 0):>10}"
                output += "\n"

        elif operation == "survival":
            output += "Kaplan-Meier Survival Analysis\n\n"

            if results['logrank_pvalue'] is not None:
                output += f"Log-Rank Test P-Value: {results['logrank_pvalue']:.4e}\n\n"

            output += "Median Survival Times:\n"
            for group, median_time in results['median_survival'].items():
                output += f"  {group}: {median_time if median_time else 'Not reached'}\n"

            output += "\nSurvival Probabilities (Sample):\n"
            for group, data in results['survival_data'].items():
                output += f"  {group}:\n"
                times = data['timeline']
                probs = data['survival']
                # Show first, middle, and last points
                indices = [0, len(times) // 2, -1] if len(times) > 2 else range(len(times))
                for idx in indices:
                    if idx < len(times):
                        output += f"    Time {times[idx]:.1f}: Survival {probs[idx]:.3f}\n"

        return output

    def export_results(self):
        """Export analysis results to file"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Results", f"analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "Text Files (*.txt);;CSV Files (*.csv)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.results_text.toPlainText())
                QMessageBox.information(self, "Success", f"Results exported to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to export results: {str(e)}")

    def update_columns(self, df: pd.DataFrame):
        """Update when new data is loaded"""
        self.update_analysis_controls(self.analysis_type_combo.currentText())


# =============================================================================
# MEMORY USAGE WIDGET
# =============================================================================

class MemoryUsageWidget(QWidget):
    """Widget to display current memory usage"""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.init_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_memory_usage)
        self.timer.start(3000)  # Update every 3 seconds

    def init_ui(self):
        layout = QHBoxLayout()
        self.memory_label = QLabel("Memory: --")
        self.memory_label.setToolTip("Current application memory usage")
        self.memory_label.setStyleSheet("QLabel { background-color: #f0f0f0; padding: 2px; border: 1px solid #ccc; }")
        layout.addWidget(self.memory_label)
        layout.addStretch()
        self.setLayout(layout)

    def update_memory_usage(self):
        """Update memory usage display"""
        try:
            process = psutil.Process()
            process_memory = process.memory_info().rss / 1024 ** 2

            if self.main_window.df is not None:
                df_memory = self.main_window.df.memory_usage(deep=True).sum() / 1024 ** 2
                self.memory_label.setText(f"Memory: DF={df_memory:.1f}MB, App={process_memory:.1f}MB")
            else:
                self.memory_label.setText(f"Memory: App={process_memory:.1f}MB")

        except Exception as e:
            logger.warning(f"Failed to update memory usage: {str(e)}")


# =============================================================================
# REPORT GENERATION DIALOG
# =============================================================================

class ReportGenerationDialog(QDialog):
    """Dialog for configuring and generating reports"""

    def __init__(self, main_window):
        super().__init__(main_window)
        self.main_window = main_window
        self.setWindowTitle("Generate Analysis Report")
        self.setGeometry(100, 100, 500, 500)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # Report Title
        title_group = QGroupBox("Report Information")
        title_layout = QFormLayout()
        self.title_input = QLineEdit("Research Data Analysis Report")
        self.author_input = QLineEdit("Research Data Analyzer User")
        title_layout.addRow(QLabel("Report Title:"), self.title_input)
        title_layout.addRow(QLabel("Author/Organization:"), self.author_input)
        title_group.setLayout(title_layout)
        layout.addWidget(title_group)

        # Content Selection
        content_group = QGroupBox("Content to Include")
        content_layout = QVBoxLayout()

        self.include_overview = QCheckBox("Dataset Overview and Summary Statistics")
        self.include_overview.setChecked(True)
        self.include_cleaning = QCheckBox("Data Processing Log")
        self.include_cleaning.setChecked(True)
        self.include_plots = QCheckBox("Visualizations")
        self.include_plots.setChecked(True)
        self.include_analysis = QCheckBox("Analysis Results")
        self.include_analysis.setChecked(True)

        content_layout.addWidget(self.include_overview)
        content_layout.addWidget(self.include_cleaning)
        content_layout.addWidget(self.include_plots)
        content_layout.addWidget(self.include_analysis)
        content_group.setLayout(content_layout)
        layout.addWidget(content_group)

        # Output Format
        format_group = QGroupBox("Output Format")
        format_layout = QHBoxLayout()
        self.format_combo = QComboBox()
        self.format_combo.addItems(["PDF Document", "Markdown Text (.md)"])
        format_layout.addWidget(self.format_combo)
        format_group.setLayout(format_layout)
        layout.addWidget(format_group)

        # Buttons
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.setLayout(layout)

    def get_report_options(self):
        """Returns the collected report options"""
        return {
            'title': self.title_input.text(),
            'author': self.author_input.text(),
            'include_overview': self.include_overview.isChecked(),
            'include_cleaning': self.include_cleaning.isChecked(),
            'include_plots': self.include_plots.isChecked(),
            'include_analysis': self.include_analysis.isChecked(),
            'format': self.format_combo.currentText()
        }


# =============================================================================
# REPORT WORKER
# =============================================================================

class ReportWorker(BaseWorker):
    """Worker thread for generating reports"""

    def __init__(self, df: pd.DataFrame, options: Dict, plots: Dict, analysis_results: str, processing_log: List[str]):
        super().__init__()
        self.df = df
        self.options = options
        self.plots = plots
        self.analysis_results = analysis_results
        self.processing_log = processing_log

    def run(self):
        try:
            output_format = self.options['format']

            # Get save path
            default_filename = f"{self.options['title'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            if output_format == "PDF Document":
                file_path, _ = QFileDialog.getSaveFileName(
                    None, "Save Report as PDF", default_filename, "PDF Files (*.pdf)"
                )
            else:
                file_path, _ = QFileDialog.getSaveFileName(
                    None, "Save Report as Markdown", default_filename, "Markdown Files (*.md)"
                )

            if not file_path:
                self.safe_emit_message("Report generation cancelled by user.")
                return

            self.safe_emit_message(f"Generating {output_format} report...")
            self.safe_emit_progress(10)

            if output_format == "PDF Document":
                self._generate_pdf_report(file_path)
            else:
                self._generate_markdown_report(file_path)

            if self.is_cancelled():
                self.safe_emit_message("Report generation cancelled.")
                return

            self.safe_emit_progress(100)
            self.safe_emit_message("Report generated successfully!")
            self.finished.emit(file_path)

        except Exception as e:
            error_msg = f"Error during report generation: {type(e).__name__} - {str(e)}\n{traceback.format_exc()}"
            logger.error(error_msg)
            self.error.emit(error_msg)

    def _generate_pdf_report(self, file_path: str):
        """Generate PDF report"""
        doc = SimpleDocTemplate(file_path, pagesize=A4,
                                rightMargin=72, leftMargin=72,
                                topMargin=72, bottomMargin=18)
        styles = getSampleStyleSheet()
        elements = []

        # Title Page
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Title'],
            fontSize=24,
            spaceAfter=30,
            alignment=1
        )
        elements.append(Paragraph(self.options['title'], title_style))
        elements.append(Paragraph(f"Author: {self.options['author']}", styles['Heading2']))
        elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
        elements.append(Spacer(1, 0.5 * inch))

        # Dataset Overview
        if self.options['include_overview'] and self.df is not None:
            self.safe_emit_message("Adding dataset overview...")
            elements.append(Paragraph("1. Dataset Overview", styles['Heading1']))

            overview_data = [
                ["Metric", "Value"],
                ["Total Rows", f"{self.df.shape[0]:,}"],
                ["Total Columns", f"{self.df.shape[1]:,}"],
                ["Memory Usage", f"{self.df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB"],
                ["Missing Values", f"{self.df.isnull().sum().sum():,}"],
            ]

            table = Table(overview_data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(table)
            elements.append(Spacer(1, 0.2 * inch))
            self.safe_emit_progress(30)

        # Processing Log
        if self.options['include_cleaning'] and self.processing_log:
            self.safe_emit_message("Adding processing log...")
            elements.append(Paragraph("2. Data Processing Log", styles['Heading1']))
            for log_entry in self.processing_log[-10:]:  # Last 10 entries
                elements.append(Paragraph(log_entry, styles['Normal']))
            elements.append(Spacer(1, 0.2 * inch))
            self.safe_emit_progress(50)

        # Analysis Results
        if self.options['include_analysis'] and self.analysis_results:
            self.safe_emit_message("Adding analysis results...")
            elements.append(Paragraph("3. Statistical Analysis", styles['Heading1']))
            # Split results into manageable chunks
            results_lines = self.analysis_results.split('\n')
            for line in results_lines[:100]:  # Limit to first 100 lines
                elements.append(Paragraph(line.replace(' ', '&nbsp;'), styles['Code']))
            elements.append(Spacer(1, 0.2 * inch))
            self.safe_emit_progress(70)

        # Visualizations
        if self.options['include_plots'] and self.plots:
            self.safe_emit_message("Adding visualizations...")
            elements.append(Paragraph("4. Visualizations", styles['Heading1']))

            temp_files = []
            plot_count = 0

            for key, canvas in self.plots.items():
                if self.is_cancelled():
                    # Cleanup temp files before returning
                    for f in temp_files:
                        if os.path.exists(f):
                            os.remove(f)
                    return

                if hasattr(canvas, 'fig') and canvas.fig.get_axes():
                    temp_filename = f"temp_plot_{plot_count}.png"
                    canvas.fig.savefig(temp_filename, dpi=150, bbox_inches='tight')
                    temp_files.append(temp_filename)

                    elements.append(Paragraph(f"Figure {plot_count + 1}: {key}", styles['Heading3']))
                    try:
                        img = Image(temp_filename, width=6 * inch, height=4.5 * inch)
                        elements.append(img)
                    except:
                        elements.append(Paragraph("Could not load image", styles['Normal']))

                    elements.append(Spacer(1, 0.1 * inch))
                    plot_count += 1

                    if plot_count >= 5:  # Limit to 5 plots in report
                        break

            self.safe_emit_progress(90)

        # Build document
        doc.build(elements)

        # Cleanup temp files
        for f in temp_files:
            if os.path.exists(f):
                os.remove(f)

    def _generate_markdown_report(self, file_path: str):
        """Generate Markdown report"""
        output = f"# {self.options['title']}\n\n"
        output += f"**Author**: {self.options['author']}  \n"
        output += f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n\n"

        # Dataset Overview
        if self.options['include_overview'] and self.df is not None:
            output += "## 1. Dataset Overview\n\n"
            output += "| Metric | Value |\n"
            output += "|--------|-------|\n"
            output += f"| Total Rows | {self.df.shape[0]:,} |\n"
            output += f"| Total Columns | {self.df.shape[1]:,} |\n"
            output += f"| Memory Usage | {self.df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB |\n"
            output += f"| Missing Values | {self.df.isnull().sum().sum():,} |\n\n"

        # Processing Log
        if self.options['include_cleaning'] and self.processing_log:
            output += "## 2. Data Processing Log\n\n"
            for log_entry in self.processing_log[-10:]:
                output += f"- {log_entry}  \n"
            output += "\n"

        # Analysis Results
        if self.options['include_analysis'] and self.analysis_results:
            output += "## 3. Statistical Analysis\n\n"
            output += "```\n"
            output += self.analysis_results[:5000]  # Limit size
            output += "\n```\n\n"

        # Visualizations
        if self.options['include_plots'] and self.plots:
            output += "## 4. Visualizations\n\n"
            output += "*Note: Plot images are not embedded in Markdown format. Please refer to saved plot files.*\n\n"

        # Write to file
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(output)


# =============================================================================
# MAIN APPLICATION WINDOW
# =============================================================================

class ResearchDataAnalyzer(QMainWindow):
    """Enhanced main application window"""

    def __init__(self):
        super().__init__()
        self.df = None
        self.current_worker = None
        self.processing_log = []
        self.init_ui()
        self.setWindowTitle("Research Data Analyzer - Professional Edition")
        self.setMinimumSize(1200, 800)
        self.showMaximized()
        self.reset_ui()

    def init_ui(self):
        # Central Widget
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)

        # Create toolbar and status bar first
        self._create_actions()
        self._create_toolbars()
        self._create_statusbar()

        # Data View and Tab Widget Splitter
        self.data_view = QTableView()
        self.data_view.setSortingEnabled(True)
        self.data_view.setMinimumHeight(250)
        self.data_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)

        # Tab Widget for Analysis/Viz/Cleaning
        self.tabs = QTabWidget()
        self.overview_widget = DataOverviewWidget(self)
        self.cleaning_widget = DataCleaningWidget(self)
        self.visualization_widget = VisualizationWidget(self)
        self.analysis_widget = AnalysisWidget(self)

        self.tabs.addTab(self.overview_widget, "📊 Overview")
        self.tabs.addTab(self.cleaning_widget, "🧹 Data Cleaning")
        self.tabs.addTab(self.visualization_widget, "📈 Visualizations")
        self.tabs.addTab(self.analysis_widget, "📋 Analysis")

        # Splitter for Data View and Tabs
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.data_view)
        splitter.addWidget(self.tabs)
        splitter.setSizes([300, 500])
        self.main_layout.addWidget(splitter)

    def _create_actions(self):
        """Create application actions"""
        # File Actions
        self.load_data_action = QAction("&Load Data", self)
        self.load_data_action.setShortcut("Ctrl+O")
        self.load_data_action.triggered.connect(self.load_data)

        self.save_data_action = QAction("&Save Data", self)
        self.save_data_action.setShortcut("Ctrl+S")
        self.save_data_action.triggered.connect(self.save_data)
        self.save_data_action.setEnabled(False)

        self.exit_action = QAction("E&xit", self)
        self.exit_action.setShortcut("Ctrl+Q")
        self.exit_action.triggered.connect(self.close)

        # Analysis Actions
        self.run_report_action = QAction("&Generate Report", self)
        self.run_report_action.setShortcut("Ctrl+R")
        self.run_report_action.triggered.connect(self.generate_report)
        self.run_report_action.setEnabled(False)

        # Memory widget
        self.memory_widget = MemoryUsageWidget(self)

    def _create_toolbars(self):
        """Create application toolbars"""
        # File Toolbar
        file_toolbar = QToolBar("File")
        self.addToolBar(file_toolbar)
        file_toolbar.addAction(self.load_data_action)
        file_toolbar.addAction(self.save_data_action)
        file_toolbar.addSeparator()
        file_toolbar.addAction(self.run_report_action)
        file_toolbar.addSeparator()
        file_toolbar.addWidget(self.memory_widget)

    def _create_statusbar(self):
        """Create status bar"""
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(200)
        self.status_bar.addPermanentWidget(self.progress_bar)

        self.status_label = QLabel("Ready to load data")
        self.status_bar.addWidget(self.status_label)

    def reset_ui(self):
        """Reset UI when no data is loaded"""
        self.df = None
        self.data_view.setModel(PandasModel(pd.DataFrame()))
        self.overview_widget.update_data(None)
        self.cleaning_widget.update_columns(pd.DataFrame())
        self.visualization_widget.update_columns(pd.DataFrame())
        self.analysis_widget.update_columns(pd.DataFrame())
        self.save_data_action.setEnabled(False)
        self.run_report_action.setEnabled(False)
        self.status_label.setText("Ready to load data")
        self.progress_bar.setVisible(False)
        self.processing_log = []

    def load_data(self):
        """Load data from file"""
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Operation Running", "Please wait for the current operation to finish.")
            return

        file_path, selected_filter = QFileDialog.getOpenFileName(
            self, "Open Data File", "",
            "Data Files (*.csv *.xlsx *.xls);;CSV Files (*.csv);;Excel Files (*.xlsx *.xls)"
        )

        if file_path:
            file_type = "csv" if file_path.lower().endswith('.csv') else "excel"
            self.start_worker("loading", file_path, file_type=file_type)

    def save_data(self):
        """Save current DataFrame"""
        if self.df is None:
            QMessageBox.warning(self, "No Data", "No data loaded to save.")
            return

        file_path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Data File", "data_export.csv",
            "CSV Files (*.csv);;Excel Files (*.xlsx)"
        )

        if file_path:
            try:
                if file_path.endswith('.csv'):
                    self.df.to_csv(file_path, index=False)
                else:
                    self.df.to_excel(file_path, index=False)
                QMessageBox.information(self, "Success", f"Data saved successfully to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"Failed to save data: {str(e)}")

    def start_worker(self, worker_type: str, operation: str, **kwargs):
        """Start a background worker"""
        if self.current_worker and self.current_worker.isRunning():
            QMessageBox.warning(self, "Operation Running", "Please wait for the current operation to finish.")
            return

        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)

        if worker_type == "loading":
            self.current_worker = DataLoadWorker(operation, kwargs['file_type'])
            self.current_worker.finished.connect(self.data_load_finished)
            self.current_worker.error.connect(self.worker_error)

        elif worker_type == "processing":
            if self.df is None:
                QMessageBox.warning(self, "No Data", "Please load a dataset before processing.")
                return
            self.current_worker = DataProcessingWorker(self.df, operation, **kwargs)
            self.current_worker.finished.connect(
                lambda df: self.data_process_finished(df, operation, kwargs)
            )
            self.current_worker.error.connect(self.worker_error)
            self.current_worker.warning.connect(self.worker_warning)

        elif worker_type == "analysis":
            if self.df is None:
                QMessageBox.warning(self, "No Data", "Please load a dataset before analysis.")
                return
            self.current_worker = AnalysisWorker(self.df, operation, **kwargs)
            self.current_worker.finished.connect(
                lambda results: self.analysis_finished(results, operation)
            )
            self.current_worker.error.connect(self.analysis_widget.analysis_error)

        elif worker_type == "report":
            self.current_worker = ReportWorker(
                self.df, operation,
                self.visualization_widget.figure_canvases,
                self.analysis_widget.results_text.toPlainText(),
                self.processing_log
            )
            self.current_worker.finished.connect(self.report_finished)
            self.current_worker.error.connect(self.worker_error)

        else:
            return

        # Connect common signals
        self.current_worker.progress.connect(self.progress_bar.setValue)
        self.current_worker.message.connect(self.status_label.setText)
        self.current_worker.start()

    def worker_finished(self):
        """Cleanup after worker finishes"""
        self.progress_bar.setVisible(False)
        self.status_label.setText("Ready")
        self.current_worker = None
        gc.collect()

    def worker_error(self, error_msg: str):
        """Handle worker errors"""
        QMessageBox.critical(self, "Error", error_msg)
        self.worker_finished()

    def worker_warning(self, warning_msg: str):
        """Handle worker warnings"""
        QMessageBox.warning(self, "Warning", warning_msg)

    def data_load_finished(self, df: pd.DataFrame):
        """Handle data loading completion"""
        self.df = df
        self._update_data_views()
        self.save_data_action.setEnabled(True)
        self.run_report_action.setEnabled(True)
        self.processing_log = []
        self.worker_finished()

    def data_process_finished(self, df: pd.DataFrame, operation: str, kwargs: Dict):
        """Handle data processing completion"""
        self.df = df
        self._update_data_views()

        # Log the operation
        log_entry = self._create_processing_log_entry(operation, kwargs)
        self.processing_log.append(log_entry)

        self.worker_finished()

    def _create_processing_log_entry(self, operation: str, kwargs: Dict) -> str:
        """Create a log entry for processing operations"""
        timestamp = datetime.now().strftime('%H:%M:%S')

        if operation == "handle_missing":
            method = kwargs.get('method', 'unknown')
            columns = kwargs.get('columns', [])
            if not columns:
                return f"[{timestamp}] Handled missing values for all columns using {method}"
            else:
                return f"[{timestamp}] Handled missing values for {columns[0]} using {method}"

        elif operation == "convert_type":
            column = kwargs.get('column', 'unknown')
            target_type = kwargs.get('target_type', 'unknown')
            return f"[{timestamp}] Converted {column} to {target_type}"

        elif operation == "transform":
            column = kwargs.get('column', 'unknown')
            transformation = kwargs.get('transformation', 'unknown')
            return f"[{timestamp}] Applied {transformation} transformation to {column}"

        elif operation == "optimize_memory":
            return f"[{timestamp}] Optimized memory usage"

        elif operation == "remove_duplicates":
            return f"[{timestamp}] Removed duplicate rows"

        elif operation == "extract_features":
            return f"[{timestamp}] Extracted date features"

        else:
            return f"[{timestamp}] Completed {operation} operation"

    def analysis_finished(self, results: Dict, operation: str):
        """Handle analysis completion"""
        self.analysis_widget.analysis_finished(results, operation)
        self.worker_finished()

    def report_finished(self, file_path: str):
        """Handle report generation completion"""
        QMessageBox.information(self, "Report Generated", f"Report successfully saved to:\n{file_path}")
        self.worker_finished()

    def _update_data_views(self):
        """Update all data-dependent views"""
        if self.df is None:
            self.reset_ui()
            return

        # Update data table
        model = PandasModel(self.df)
        proxy_model = QSortFilterProxyModel()
        proxy_model.setSourceModel(model)
        self.data_view.setModel(proxy_model)

        # Update overview and other widgets
        self.overview_widget.update_data(self.df)
        self.cleaning_widget.update_columns(self.df)
        self.visualization_widget.update_columns(self.df)
        self.analysis_widget.update_columns(self.df)

    def generate_report(self):
        """Generate analysis report"""
        if self.df is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset before generating a report.")
            return

        dialog = ReportGenerationDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            options = dialog.get_report_options()
            self.start_worker("report", options)

    def closeEvent(self, event):
        """Handle application closure"""
        if self.current_worker and self.current_worker.isRunning():
            reply = QMessageBox.question(
                self, "Operation Running",
                "An operation is still running. Are you sure you want to quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.current_worker.cancel()
                self.current_worker.wait(2000)
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================

def main():
    """Main application entry point"""
    # High DPI support
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # Create application
    app = QApplication(sys.argv)
    app.setApplicationName("Research Data Analyzer")
    app.setApplicationVersion("3.0.0 Professional")
    app.setOrganizationName("Research Analytics")
    app.setStyle('Fusion')

    # Create and show main window
    window = ResearchDataAnalyzer()
    window.show()

    # Start application
    sys.exit(app.exec())


if __name__ == '__main__':
    main()