import pytest
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.visualization.plots import PublicationPlotter
from src.visualization.dashboard import InteractiveDashboard
from src.visualization.export import ReportExporter
from src.error_handling.exceptions import VisualizationError


class TestPublicationPlotter:
    """Test publication-ready plotting functionality."""

    def setup_method(self):
        self.plotter = PublicationPlotter()

        # Create test data
        np.random.seed(42)
        self.test_df = pd.DataFrame({
            'x': np.random.normal(0, 1, 100),
            'y': np.random.normal(0, 1, 100),
            'category': np.random.choice(['A', 'B', 'C'], 100),
            'value': np.random.normal(100, 15, 100)
        })

    def test_correlation_heatmap(self):
        """Test correlation heatmap creation."""
        fig = self.plotter.create_correlation_heatmap(
            self.test_df,
            method='pearson',
            interactive=False
        )

        assert fig is not None
        # For matplotlib figures, we can check if it has axes
        if hasattr(fig, 'axes'):
            assert len(fig.axes) > 0

    def test_distribution_plot_histogram(self):
        """Test histogram distribution plot."""
        fig = self.plotter.create_distribution_plot(
            self.test_df,
            column='value',
            plot_type='histogram',
            interactive=False
        )

        assert fig is not None

    def test_distribution_plot_with_grouping(self):
        """Test distribution plot with grouping."""
        fig = self.plotter.create_distribution_plot(
            self.test_df,
            column='value',
            hue='category',
            plot_type='histogram',
            interactive=False
        )

        assert fig is not None

    def test_scatter_plot(self):
        """Test scatter plot creation."""
        fig = self.plotter.create_scatter_plot(
            self.test_df,
            x='x',
            y='y',
            interactive=False
        )

        assert fig is not None


class TestInteractiveDashboard:
    """Test interactive dashboard creation."""

    def setup_method(self):
        self.dashboard = InteractiveDashboard()

        # Create test data
        np.random.seed(42)
        self.test_df = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100),
            'feature3': np.random.normal(0, 1, 100),
            'target': np.random.choice([0, 1], 100),
            'cluster': np.random.choice([0, 1, 2], 100)
        })

    def test_exploratory_dashboard(self):
        """Test exploratory dashboard creation."""
        fig = self.dashboard.create_exploratory_dashboard(
            self.test_df,
            target_column='target'
        )

        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

    def test_clustering_dashboard(self):
        """Test clustering dashboard creation."""
        # Create mock clustering results
        clustering_results = {
            'method': 'kmeans',
            'labels': self.test_df['cluster'].values,
            'cluster_centers': np.array([[0, 0], [1, 1], [2, 2]]),
            'metrics': {
                'silhouette_score': 0.75
            }
        }

        fig = self.dashboard.create_clustering_dashboard(
            clustering_results,
            self.test_df[['feature1', 'feature2']]
        )

        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


class TestReportExporter:
    """Test report export functionality."""

    def setup_method(self):
        self.exporter = ReportExporter()

        # Create test content
        self.test_content = {
            'dataset_overview': {
                'total_rows': 100,
                'total_columns': 5,
                'memory_mb': 1.5,
                'missing_values': 10
            },
            'statistical_analysis': {
                'descriptive_stats': {
                    'feature1': {
                        'mean': 0.0,
                        'std': 1.0,
                        'min': -2.5,
                        'max': 2.5,
                        'n': 100
                    }
                }
            },
            'conclusions': 'Test analysis completed successfully.'
        }

    def test_export_to_excel(self, tmp_path):
        """Test Excel export functionality."""
        output_path = tmp_path / "test_report.xlsx"

        result_path = self.exporter.export_to_excel(
            self.test_content,
            output_path
        )

        assert result_path.exists()

        # Verify the file can be read
        try:
            df = pd.read_excel(result_path, sheet_name='Dataset Overview')
            assert len(df) > 0
        except Exception as e:
            pytest.fail(f"Failed to read exported Excel file: {e}")

    def test_export_plots(self, tmp_path):
        """Test plot export functionality."""
        # Create a simple matplotlib figure
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3])

        plots = {
            'test_plot': fig
        }

        exported_files = self.exporter.export_plots(
            plots,
            tmp_path,
            formats=['png']
        )

        assert len(exported_files) > 0
        assert any('test_plot.png' in str(path) for path in exported_files.values())

        # Cleanup
        plt.close(fig)