import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class AnalysisConfig:
    """Configuration for analysis parameters."""

    # Statistical analysis
    correlation_method: str = 'pearson'
    hypothesis_alpha: float = 0.05
    confidence_level: float = 0.95

    # Clustering
    max_clusters: int = 10
    clustering_method: str = 'kmeans'

    # Time series
    default_frequency: str = 'D'
    max_forecast_steps: int = 30

    # Visualization
    plot_style: str = 'seaborn'
    color_palette: str = 'husl'
    figure_dpi: int = 300

    # Export
    default_export_formats: list = None

    def __post_init__(self):
        if self.default_export_formats is None:
            self.default_export_formats = ['png', 'pdf']


@dataclass
class UIConfig:
    """Configuration for UI settings."""

    window_width: int = 1400
    window_height: int = 900
    theme: str = 'Fusion'
    font_family: str = 'Arial'
    font_size: int = 10

    # Table settings
    table_max_rows: int = 10000
    table_page_size: int = 100

    # Progress tracking
    progress_update_interval: int = 100  # milliseconds


class ConfigManager:
    """Manage application configuration."""

    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or Path.home() / '.research_analyzer'
        self.config_dir.mkdir(exist_ok=True)

        self.analysis_config = AnalysisConfig()
        self.ui_config = UIConfig()

        self.config_file = self.config_dir / 'config.json'

    def load_config(self) -> bool:
        """Load configuration from file."""
        try:
            if self.config_file.exists():
                with open(self.config_file, 'r') as f:
                    config_data = json.load(f)

                # Update analysis config
                if 'analysis' in config_data:
                    analysis_data = config_data['analysis']
                    for key, value in analysis_data.items():
                        if hasattr(self.analysis_config, key):
                            setattr(self.analysis_config, key, value)

                # Update UI config
                if 'ui' in config_data:
                    ui_data = config_data['ui']
                    for key, value in ui_data.items():
                        if hasattr(self.ui_config, key):
                            setattr(self.ui_config, key, value)

                logger.info("Configuration loaded successfully")
                return True
            else:
                logger.info("No existing configuration found, using defaults")
                return False

        except Exception as e:
            logger.error(f"Failed to load configuration: {str(e)}")
            return False

    def save_config(self) -> bool:
        """Save configuration to file."""
        try:
            config_data = {
                'analysis': asdict(self.analysis_config),
                'ui': asdict(self.ui_config)
            }

            with open(self.config_file, 'w') as f:
                json.dump(config_data, f, indent=2)

            logger.info("Configuration saved successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to save configuration: {str(e)}")
            return False

    def update_analysis_config(self, **kwargs):
        """Update analysis configuration."""
        for key, value in kwargs.items():
            if hasattr(self.analysis_config, key):
                setattr(self.analysis_config, key, value)
            else:
                logger.warning(f"Unknown analysis config key: {key}")

    def update_ui_config(self, **kwargs):
        """Update UI configuration."""
        for key, value in kwargs.items():
            if hasattr(self.ui_config, key):
                setattr(self.ui_config, key, value)
            else:
                logger.warning(f"Unknown UI config key: {key}")

    def get_config_summary(self) -> Dict[str, Any]:
        """Get configuration summary."""
        return {
            'analysis': asdict(self.analysis_config),
            'ui': asdict(self.ui_config),
            'config_file': str(self.config_file)
        }