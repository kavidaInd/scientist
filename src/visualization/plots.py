import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.subplots as sp
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import logging

from ..error_handling.exceptions import VisualizationError
from ..utils.logging import PerformanceLogger

logger = logging.getLogger(__name__)


class PublicationPlotter:
    """Create publication-ready visualizations."""

    def __init__(self, style: str = 'seaborn'):
        self.style = style
        self.logger = logger  # Add logger instance for PerformanceLogger
        self.set_plot_style(style)

    def set_plot_style(self, style: str):
        """Set matplotlib and seaborn style."""
        if style == 'seaborn':
            plt.style.use('seaborn-v0_8-whitegrid')
            sns.set_palette("husl")
        elif style == 'ggplot':
            plt.style.use('ggplot')
        elif style == 'classic':
            plt.style.use('classic')

        # Set publication quality parameters
        plt.rcParams.update({
            'font.size': 12,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'figure.figsize': (10, 6),
            'font.family': 'serif'
        })

    @PerformanceLogger(logger=logger)
    def create_correlation_heatmap(
            self,
            df: pd.DataFrame,
            method: str = 'pearson',
            figsize: Tuple[int, int] = (12, 10),
            interactive: bool = False
    ):
        """Create correlation heatmap."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr(method=method)

        if interactive:
            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu_r',
                title=f'{method.title()} Correlation Matrix'
            )
            fig.update_layout(width=figsize[0] * 100, height=figsize[1] * 100)
            return fig
        else:
            fig, ax = plt.subplots(figsize=figsize)
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

            sns.heatmap(
                corr_matrix,
                mask=mask,
                annot=True,
                fmt=".2f",
                cmap='RdBu_r',
                center=0,
                square=True,
                ax=ax
            )
            ax.set_title(f'{method.title()} Correlation Matrix')
            plt.tight_layout()
            return fig

    @PerformanceLogger(logger=logger)
    def create_distribution_plot(
            self,
            df: pd.DataFrame,
            column: str,
            hue: Optional[str] = None,
            plot_type: str = 'histogram',
            interactive: bool = False
    ):
        """Create distribution plots."""
        if plot_type == 'histogram':
            if interactive:
                if hue:
                    fig = px.histogram(
                        df, x=column, color=hue, marginal="box",
                        opacity=0.7, barmode='overlay'
                    )
                else:
                    fig = px.histogram(df, x=column, marginal="box")
                return fig
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                if hue:
                    for category in df[hue].unique():
                        subset = df[df[hue] == category]
                        ax.hist(
                            subset[column].dropna(),
                            alpha=0.7,
                            label=str(category),
                            bins=30
                        )
                    ax.legend()
                else:
                    ax.hist(df[column].dropna(), bins=30, alpha=0.7)
                ax.set_xlabel(column)
                ax.set_ylabel('Frequency')
                ax.set_title(f'Distribution of {column}')
                return fig

        elif plot_type == 'violin':
            if interactive:
                if hue:
                    fig = px.violin(df, x=hue, y=column, box=True)
                else:
                    fig = px.violin(df, y=column, box=True)
                return fig
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                if hue:
                    sns.violinplot(data=df, x=hue, y=column, ax=ax)
                else:
                    sns.violinplot(y=df[column].dropna(), ax=ax)
                ax.set_title(f'Violin Plot of {column}')
                return fig

    @PerformanceLogger(logger=logger)
    def create_scatter_matrix(
            self,
            df: pd.DataFrame,
            columns: List[str],
            hue: Optional[str] = None,
            interactive: bool = False
    ):
        """Create scatter plot matrix."""
        if interactive:
            if hue:
                fig = px.scatter_matrix(
                    df, dimensions=columns, color=hue,
                    title="Scatter Plot Matrix"
                )
            else:
                fig = px.scatter_matrix(
                    df, dimensions=columns,
                    title="Scatter Plot Matrix"
                )
            fig.update_traces(diagonal_visible=False)
            return fig
        else:
            if hue:
                fig = sns.pairplot(df[columns + [hue]], hue=hue, diag_kind='hist')
            else:
                fig = sns.pairplot(df[columns], diag_kind='hist')
            return fig

    @PerformanceLogger(logger=logger)
    def create_time_series_plot(
            self,
            df: pd.DataFrame,
            date_col: str,
            value_col: str,
            hue: Optional[str] = None,
            interactive: bool = False
    ):
        """Create time series plot."""
        ts_data = df.copy()
        ts_data[date_col] = pd.to_datetime(ts_data[date_col])

        if interactive:
            if hue:
                fig = px.line(
                    ts_data, x=date_col, y=value_col, color=hue,
                    title=f'Time Series: {value_col}'
                )
            else:
                fig = px.line(
                    ts_data, x=date_col, y=value_col,
                    title=f'Time Series: {value_col}'
                )
            return fig
        else:
            fig, ax = plt.subplots(figsize=(12, 6))
            if hue:
                for category in ts_data[hue].unique():
                    subset = ts_data[ts_data[hue] == category]
                    ax.plot(
                        subset[date_col], subset[value_col],
                        label=str(category), marker='o', markersize=3
                    )
                ax.legend()
            else:
                ax.plot(ts_data[date_col], ts_data[value_col], marker='o', markersize=3)

            ax.set_xlabel('Date')
            ax.set_ylabel(value_col)
            ax.set_title(f'Time Series: {value_col}')
            plt.xticks(rotation=45)
            plt.tight_layout()
            return fig

    @PerformanceLogger(logger=logger)
    def create_statistical_plot(
            self,
            statistical_results: Dict[str, Any],
            plot_type: str = 'correlation'
    ):
        """Create plots from statistical analysis results."""
        if plot_type == 'correlation':
            corr_matrix = statistical_results['correlation_matrix']
            fig = self.create_correlation_heatmap(
                corr_matrix, interactive=True
            )
            return fig

        elif plot_type == 'regression':
            # Create regression diagnostic plots
            fig = sp.make_subplots(
                rows=2, cols=2,
                subplot_titles=[
                    'Residuals vs Fitted', 'Q-Q Plot',
                    'Scale-Location', 'Residuals vs Leverage'
                ]
            )

            # Add your regression diagnostic plots here
            # This would require the actual model object

            return fig

    def save_plot(
            self,
            fig,
            filename: Path,
            formats: List[str] = ['png', 'pdf'],
            dpi: int = 300
    ):
        """Save plot in multiple formats."""
        filename = Path(filename)

        for fmt in formats:
            save_path = filename.with_suffix(f'.{fmt}')
            try:
                if hasattr(fig, 'write_image'):  # Plotly figure
                    fig.write_image(str(save_path))
                else:  # Matplotlib figure
                    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
                logger.info(f"Saved plot to {save_path}")
            except Exception as e:
                logger.error(f"Failed to save {save_path}: {str(e)}")