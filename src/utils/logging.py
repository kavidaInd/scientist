import logging
import sys
from pathlib import Path
from typing import Optional, Callable
from datetime import datetime
import functools


def setup_logging(
        log_level: int = logging.INFO,
        log_file: Optional[Path] = None,
        module_name: str = __name__
) -> logging.Logger:
    """
    Set up logging configuration for the application.

    Args:
        log_level: Logging level (default: INFO)
        log_file: Optional path to log file
        module_name: Name of the module for the logger

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(module_name)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    logger.setLevel(log_level)

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class PerformanceLogger:
    """Context manager and decorator for performance logging."""

    def __init__(self, operation_name: str = None, logger: logging.Logger = None):
        self.operation_name = operation_name
        self.logger = logger
        self.start_time = None

    def __call__(self, func):
        """Enable decorator usage."""

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Use function name as operation name if not provided
            op_name = self.operation_name or func.__name__
            # Get logger from first argument (usually self) or use module logger
            logger_instance = self.logger
            if not logger_instance and args:
                # Try to get logger from self if it exists
                self_instance = args[0] if args else None
                if hasattr(self_instance, 'logger'):
                    logger_instance = self_instance.logger
            if not logger_instance:
                logger_instance = logging.getLogger(func.__module__)

            with PerformanceLogger(op_name, logger_instance):
                return func(*args, **kwargs)

        return wrapper

    def __enter__(self):
        self.start_time = datetime.now()
        if self.logger:
            self.logger.info(f"Starting {self.operation_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.start_time:
            end_time = datetime.now()
            duration = (end_time - self.start_time).total_seconds()

            if self.logger:
                if exc_type is None:
                    self.logger.info(f"Completed {self.operation_name} in {duration:.2f}s")
                else:
                    self.logger.error(
                        f"Failed {self.operation_name} after {duration:.2f}s: {exc_val}"
                    )