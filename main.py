#!/usr/bin/env python3
"""
Research Data Analyzer - Professional Scientific Data Analysis Platform

A comprehensive tool for loading, cleaning, analyzing, and visualizing
research data with publication-ready outputs.
"""

import sys
import logging
from pathlib import Path

# Add the project root to Python path to enable absolute imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from src.dashboard_ui.main_window import main as gui_main
    from src.utils.logging import setup_logging
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure the project structure is correct and all dependencies are installed.")
    sys.exit(1)


def main():
    """Main entry point for Research Data Analyzer."""
    # Setup logging
    log_file = Path('logs/research_analyzer.log')
    log_file.parent.mkdir(exist_ok=True)  # Ensure logs directory exists

    logger = setup_logging(log_file=log_file)

    try:
        logger.info("Starting Research Data Analyzer")
        return gui_main()

    except Exception as e:
        logger.critical(f"Application failed to start: {str(e)}", exc_info=True)
        print(f"Critical error: {str(e)}")
        print("Check logs/research_analyzer.log for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())