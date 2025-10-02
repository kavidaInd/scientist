import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Callable
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
import seaborn as sns
import matplotlib.pyplot as plt
import logging

from ..error_handling.exceptions import VisualizationError
from ..utils.logging import PerformanceLogger

logger = logging.getLogger(__name__)


class InteractiveDashboard:
    """Create interactive dashboards for data analysis."""

    def __init__(self, theme: str = 'plotly'):
        self.theme = theme
        self.figures = {}

    @PerformanceLogger
    def create_exploratory_dashboard(
            self,
            df: pd.DataFrame,
            target_column: Optional[str] = None
    ) -> go.Figure:
        """
        Create comprehensive exploratory data analysis dashboard.

        Args:
            df: Input DataFrame
            target_column: Optional target variable for colored plots

        Returns:
            Plotly figure with multiple subplots
        """
        # Create subplot layout
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Distribution Overview', 'Correlation Heatmap',
                'Box Plots', 'Scatter Matrix',
                'Missing Values', 'Time Series (if available)'
            ],
            specs=[
                [{"type": "histogram"}, {"type": "heatmap"}],
                [{"type": "box"}, {"type": "scatter"}],
                [{"type": "bar"}, {"type": "scatter"}]
            ]
        )

        # 1. Distribution overview
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            for i, col in enumerate(numeric_cols[:3]):  # Show first 3 distributions
                fig.add_trace(
                    go.Histogram(x=df[col], name=col, opacity=0.7),
                    row=1, col=1
                )

        # 2. Correlation heatmap
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            fig.add_trace(
                go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.index,
                    colorscale='RdBu_r',
                    zmid=0
                ),
                row=1, col=2
            )

        # 3. Box plots
        if len(numeric_cols) > 0:
            for i, col in enumerate(numeric_cols[:4]):  # Show first 4 box plots
                fig.add_trace(
                    go.Box(y=df[col], name=col),
                    row=2, col=1
                )

        # 4. Scatter matrix (simplified)
        if len(numeric_cols) >= 2 and target_column:
            scatter_fig = px.scatter(
                df, x=numeric_cols[0], y=numeric_cols[1], color=target_column
            )
            for trace in scatter_fig.data:
                fig.add_trace(trace, row=2, col=2)

        # 5. Missing values
        missing_data = df.isnull().sum()
        fig.add_trace(
            go.Bar(x=missing_data.index, y=missing_data.values, name='Missing Values'),
            row=3, col=1
        )

        # Update layout
        fig.update_layout(
            height=1200,
            title_text="Exploratory Data Analysis Dashboard",
            showlegend=False
        )

        return fig

    @PerformanceLogger
    def create_statistical_dashboard(
            self,
            statistical_results: Dict[str, Any]
    ) -> go.Figure:
        """
        Create dashboard for statistical analysis results.

        Args:
            statistical_results: Results from statistical analysis

        Returns:
            Plotly figure with statistical visualizations
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Descriptive Statistics', 'Correlation Matrix',
                'Distribution Comparison', 'Hypothesis Test Results'
            ],
            specs=[
                [{"type": "bar"}, {"type": "heatmap"}],
                [{"type": "box"}, {"type": "bar"}]
            ]
        )

        # 1. Descriptive statistics bar chart
        if 'descriptive_stats' in statistical_results:
            stats_data = statistical_results['descriptive_stats']
            # Example: Show means of first few variables
            variables = list(stats_data.keys())[:5]
            means = [stats_data[var]['mean'] for var in variables]

            fig.add_trace(
                go.Bar(x=variables, y=means, name='Means'),
                row=1, col=1
            )

        # 2. Correlation matrix
        if 'correlation_matrix' in statistical_results:
            corr_matrix = statistical_results['correlation_matrix']
            fig.add_trace(
                go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.index,
                    colorscale='RdBu_r',
                    zmid=0
                ),
                row=1, col=2
            )

        # 3. Distribution comparison
        if 'hypothesis_test' in statistical_results:
            test_results = statistical_results['hypothesis_test']
            # Add box plots for group comparisons
            # This would need actual data from the test

        # 4. Hypothesis test results
        if 'hypothesis_test' in statistical_results:
            test_results = statistical_results['hypothesis_test']
            fig.add_trace(
                go.Bar(
                    x=['Statistic', 'P-value'],
                    y=[test_results.get('statistic', 0), test_results.get('p_value', 0)],
                    name='Test Results'
                ),
                row=2, col=2
            )

        fig.update_layout(height=800, title_text="Statistical Analysis Dashboard")

        return fig

    @PerformanceLogger
    def create_clustering_dashboard(
            self,
            clustering_results: Dict[str, Any],
            original_data: pd.DataFrame
    ) -> go.Figure:
        """
        Create dashboard for clustering analysis results.

        Args:
            clustering_results: Results from clustering analysis
            original_data: Original DataFrame with features

        Returns:
            Plotly figure with clustering visualizations
        """
        # Add cluster labels to data
        plot_data = original_data.copy()
        plot_data['cluster'] = clustering_results['labels']

        numeric_cols = original_data.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) < 2:
            raise VisualizationError("Need at least 2 numeric columns for clustering visualization")

        # Create scatter plot with clusters
        fig = px.scatter(
            plot_data,
            x=numeric_cols[0],
            y=numeric_cols[1],
            color='cluster',
            title=f"Clustering Results ({clustering_results['method']})",
            opacity=0.7
        )

        # Add cluster centers if available
        if 'cluster_centers' in clustering_results:
            centers = clustering_results['cluster_centers']
            fig.add_trace(
                go.Scatter(
                    x=centers[:, 0],
                    y=centers[:, 1],
                    mode='markers',
                    marker=dict(
                        size=15,
                        color='red',
                        symbol='x',
                        line=dict(width=2, color='black')
                    ),
                    name='Cluster Centers'
                )
            )

        # Add silhouette analysis if available
        if 'metrics' in clustering_results:
            metrics = clustering_results['metrics']
            fig.update_layout(
                annotations=[
                    dict(
                        x=0.5,
                        y=-0.15,
                        xref='paper',
                        yref='paper',
                        text=f"Silhouette Score: {metrics.get('silhouette_score', 'N/A'):.3f}",
                        showarrow=False,
                        font=dict(size=12)
                    )
                ]
            )

        return fig

    @PerformanceLogger
    def create_time_series_dashboard(
            self,
            time_series_results: Dict[str, Any]
    ) -> go.Figure:
        """
        Create dashboard for time series analysis results.

        Args:
            time_series_results: Results from time series analysis

        Returns:
            Plotly figure with time series visualizations
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Original Time Series', 'Decomposition - Trend',
                'Decomposition - Seasonal', 'Decomposition - Residual'
            ],
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "scatter"}]
            ]
        )

        # 1. Original time series
        if 'decomposition' in time_series_results:
            decomposition = time_series_results['decomposition']

            # Original series
            fig.add_trace(
                go.Scatter(
                    x=decomposition['observed'].index,
                    y=decomposition['observed'].values,
                    name='Original',
                    line=dict(color='blue')
                ),
                row=1, col=1
            )

            # Trend component
            fig.add_trace(
                go.Scatter(
                    x=decomposition['trend'].index,
                    y=decomposition['trend'].values,
                    name='Trend',
                    line=dict(color='red')
                ),
                row=1, col=2
            )

            # Seasonal component
            fig.add_trace(
                go.Scatter(
                    x=decomposition['seasonal'].index,
                    y=decomposition['seasonal'].values,
                    name='Seasonal',
                    line=dict(color='green')
                ),
                row=2, col=1
            )

            # Residual component
            fig.add_trace(
                go.Scatter(
                    x=decomposition['residual'].index,
                    y=decomposition['residual'].values,
                    name='Residual',
                    line=dict(color='orange')
                ),
                row=2, col=2
            )

        # Add ACF/PACF if available
        if 'autocorrelation' in time_series_results:
            # This could be added as additional subplots
            pass

        fig.update_layout(height=800, title_text="Time Series Analysis Dashboard")

        return fig

    @PerformanceLogger
    def create_regression_dashboard(
            self,
            regression_results: Dict[str, Any],
            X: pd.DataFrame,
            y: pd.Series
    ) -> go.Figure:
        """
        Create dashboard for regression analysis results.

        Args:
            regression_results: Results from regression analysis
            X: Feature data
            y: Target data

        Returns:
            Plotly figure with regression visualizations
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Actual vs Predicted', 'Residuals vs Predicted',
                'Residual Distribution', 'Feature Importance'
            ],
            specs=[
                [{"type": "scatter"}, {"type": "scatter"}],
                [{"type": "histogram"}, {"type": "bar"}]
            ]
        )

        # Get predictions
        if 'predictions' in regression_results:
            y_pred = regression_results['predictions']
        else:
            # Generate predictions from model
            model = regression_results.get('model')
            if hasattr(model, 'predict'):
                y_pred = model.predict(X)
            else:
                y_pred = np.zeros_like(y)

        # 1. Actual vs Predicted
        fig.add_trace(
            go.Scatter(
                x=y, y=y_pred, mode='markers', name='Predictions',
                marker=dict(opacity=0.6)
            ),
            row=1, col=1
        )

        # Add perfect prediction line
        min_val, max_val = min(y.min(), y_pred.min()), max(y.max(), y_pred.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode='lines', name='Perfect Fit',
                line=dict(color='red', dash='dash')
            ),
            row=1, col=1
        )

        # 2. Residuals vs Predicted
        residuals = y - y_pred
        fig.add_trace(
            go.Scatter(
                x=y_pred, y=residuals, mode='markers', name='Residuals',
                marker=dict(opacity=0.6)
            ),
            row=1, col=2
        )

        # Add zero residual line
        fig.add_trace(
            go.Scatter(
                x=[y_pred.min(), y_pred.max()], y=[0, 0],
                mode='lines', name='Zero Residual',
                line=dict(color='red', dash='dash')
            ),
            row=1, col=2
        )

        # 3. Residual distribution
        fig.add_trace(
            go.Histogram(x=residuals, name='Residuals', nbinsx=30),
            row=2, col=1
        )

        # 4. Feature importance (if available)
        if 'coefficients' in regression_results:
            coefs = regression_results['coefficients']
            # Remove intercept if present
            feature_coefs = {k: v for k, v in coefs.items() if k != 'intercept'}

            if feature_coefs:
                features = list(feature_coefs.keys())
                importance = list(feature_coefs.values())

                fig.add_trace(
                    go.Bar(x=features, y=importance, name='Coefficients'),
                    row=2, col=2
                )

        fig.update_layout(height=800, title_text="Regression Analysis Dashboard")

        return fig