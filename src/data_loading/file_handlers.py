import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Dict, Any, Optional, List
import chardet
import logging

from ..error_handling.exceptions import DataLoadingError, DataValidationError
from ..utils.logging import PerformanceLogger

logger = logging.getLogger(__name__)


class DataFileHandler:
    """Handler for loading various data file formats."""

    SUPPORTED_FORMATS = {'.csv', '.xlsx', '.xls', '.parquet', '.feather'}

    def __init__(self):
        self._file_handlers = {
            '.csv': self._load_csv,
            '.xlsx': self._load_excel,
            '.xls': self._load_excel,
            '.parquet': self._load_parquet,
            '.feather': self._load_feather
        }

    def load_file(
            self,
            file_path: Union[str, Path],
            file_type: Optional[str] = None,
            **kwargs
    ) -> pd.DataFrame:
        """
        Load data file with automatic format detection.

        Args:
            file_path: Path to the data file
            file_type: Explicit file type (optional)
            **kwargs: Additional arguments for specific loaders

        Returns:
            Loaded DataFrame

        Raises:
            DataLoadingError: If file cannot be loaded
        """
        file_path = Path(file_path)

        with PerformanceLogger(f"loading {file_path.name}", logger):
            if not file_path.exists():
                raise DataLoadingError(f"File not found: {file_path}")

            if file_type is None:
                file_type = file_path.suffix.lower()

            if file_type not in self.SUPPORTED_FORMATS:
                raise DataLoadingError(
                    f"Unsupported file format: {file_type}. "
                    f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}"
                )

            handler = self._file_handlers.get(file_type)
            if not handler:
                raise DataLoadingError(f"No handler for file type: {file_type}")

            return handler(file_path, **kwargs)

    def _load_csv(
            self,
            file_path: Path,
            encoding: Optional[str] = None,
            delimiter: Optional[str] = None,
            chunksize: int = 10000,
            **kwargs
    ) -> pd.DataFrame:
        """Enhanced CSV loading with encoding detection and chunking."""
        # Detect encoding if not provided
        if encoding is None:
            encoding = self._detect_encoding(file_path)
            logger.info(f"Detected encoding: {encoding}")

        # Detect delimiter if not provided
        if delimiter is None:
            delimiter = self._detect_delimiter(file_path, encoding)
            logger.info(f"Detected delimiter: {delimiter}")

        # Read in chunks for large files
        file_size = file_path.stat().st_size
        if file_size > 10 * 1024 * 1024:  # 10MB
            logger.info("Large file detected, reading in chunks...")
            return self._load_csv_chunked(
                file_path, encoding, delimiter, chunksize, **kwargs
            )
        else:
            return pd.read_csv(
                file_path,
                encoding=encoding,
                delimiter=delimiter,
                on_bad_lines='skip',
                low_memory=False,
                **kwargs
            )

    def _load_csv_chunked(
            self,
            file_path: Path,
            encoding: str,
            delimiter: str,
            chunksize: int,
            **kwargs
    ) -> pd.DataFrame:
        """Load large CSV files in chunks."""
        chunks = []
        total_rows = 0

        for i, chunk in enumerate(pd.read_csv(
                file_path,
                encoding=encoding,
                delimiter=delimiter,
                chunksize=chunksize,
                on_bad_lines='skip',
                low_memory=False,
                **kwargs
        )):
            chunks.append(chunk)
            total_rows += len(chunk)

            if i % 10 == 0:  # Log every 10 chunks
                logger.info(f"Loaded {total_rows:,} rows...")

        logger.info(f"Combining {len(chunks)} chunks...")
        df = pd.concat(chunks, ignore_index=True)
        logger.info(f"Final dataset: {df.shape[0]:,} rows, {df.shape[1]:,} columns")

        return df

    def _load_excel(
            self,
            file_path: Path,
            sheet_name: Optional[Union[str, int]] = 0,
            **kwargs
    ) -> pd.DataFrame:
        """Load Excel file with sheet selection."""
        try:
            # Get sheet names
            excel_file = pd.ExcelFile(file_path)
            sheet_names = excel_file.sheet_names

            if len(sheet_names) > 1 and sheet_name == 0:
                logger.info(f"Multiple sheets found: {', '.join(sheet_names)}")
                logger.info(f"Using first sheet: {sheet_names[0]}")

            df = pd.read_excel(file_path, sheet_name=sheet_name, **kwargs)
            return df

        except Exception as e:
            raise DataLoadingError(f"Failed to read Excel file: {str(e)}")

    def _load_parquet(self, file_path: Path, **kwargs) -> pd.DataFrame:
        """Load Parquet file."""
        return pd.read_parquet(file_path, **kwargs)

    def _load_feather(self, file_path: Path, **kwargs) -> pd.DataFrame:
        """Load Feather file."""
        return pd.read_feather(file_path, **kwargs)

    def _detect_encoding(self, file_path: Path) -> str:
        """Detect file encoding."""
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1', 'utf-16']

        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    f.read(1024)  # Read first KB
                return encoding
            except UnicodeDecodeError:
                continue

        # Fallback to chardet for difficult cases
        with open(file_path, 'rb') as f:
            raw_data = f.read(10000)  # Sample first 10KB
            result = chardet.detect(raw_data)
            return result['encoding'] or 'utf-8'

    def _detect_delimiter(self, file_path: Path, encoding: str) -> str:
        """Detect CSV delimiter."""
        delimiters = [',', ';', '\t', '|']

        with open(file_path, 'r', encoding=encoding) as f:
            first_line = f.readline()

        counts = {delim: first_line.count(delim) for delim in delimiters}
        best_delimiter = max(counts, key=counts.get)

        return best_delimiter if counts[best_delimiter] > 0 else ','

    def clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean DataFrame column names."""
        df = df.copy()
        df.columns = (
            df.columns
            .str.strip()
            .str.replace(' ', '_')
            .str.replace('[^\\w_]', '', regex=True)
        )
        return df