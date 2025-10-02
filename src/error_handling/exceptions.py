from typing import Optional, Dict, Any
import traceback


class ResearchAnalyzerError(Exception):
    """Base exception for Research Analyzer application."""

    def __init__(
            self,
            message: str,
            error_code: Optional[str] = None,
            details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.traceback = traceback.format_exc()

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for serialization."""
        return {
            'message': self.message,
            'error_code': self.error_code,
            'details': self.details,
            'traceback': self.traceback
        }


class DataLoadingError(ResearchAnalyzerError):
    """Exception raised for data loading errors."""
    pass


class DataValidationError(ResearchAnalyzerError):
    """Exception raised for data validation errors."""
    pass


class AnalysisError(ResearchAnalyzerError):
    """Exception raised for analysis errors."""
    pass


class VisualizationError(ResearchAnalyzerError):
    """Exception raised for visualization errors."""
    pass


class ExportError(ResearchAnalyzerError):
    """Exception raised for export errors."""
    pass


def handle_analysis_exception(func):
    """Decorator for handling analysis exceptions."""
    from functools import wraps

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ResearchAnalyzerError:
            raise
        except Exception as e:
            raise AnalysisError(
                f"Analysis failed: {str(e)}",
                error_code="ANALYSIS_ERROR",
                details={'function': func.__name__}
            ) from e

    return wrapper