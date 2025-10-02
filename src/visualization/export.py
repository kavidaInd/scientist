import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
import tempfile
import logging
from docx import Document
from docx.shared import Inches
import warnings

from ..error_handling.exceptions import ExportError
from ..utils.logging import PerformanceLogger

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class ReportExporter:
    """Export analysis results to various formats."""

    def __init__(self):
        self.export_history = []

    @PerformanceLogger
    def export_to_pdf(
            self,
            content: Dict[str, Any],
            output_path: Path,
            title: str = "Research Analysis Report",
            author: str = "Research Data Analyzer"
    ) -> Path:
        """
        Export analysis results to PDF report.

        Args:
            content: Dictionary with analysis content
            output_path: Output file path
            title: Report title
            author: Report author

        Returns:
            Path to created PDF file
        """
        try:
            # Create PDF document
            doc = SimpleDocTemplate(
                str(output_path),
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18
            )

            styles = getSampleStyleSheet()
            elements = []

            # Title page
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Title'],
                fontSize=24,
                spaceAfter=30,
                alignment=1
            )
            elements.append(Paragraph(title, title_style))
            elements.append(Paragraph(f"Author: {author}", styles['Heading2']))
            elements.append(
                Paragraph(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
            elements.append(Spacer(1, 0.5 * inch))

            # Table of Contents
            elements.append(Paragraph("Table of Contents", styles['Heading1']))
            toc = []

            # Add sections based on content
            if 'dataset_overview' in content:
                toc.append("1. Dataset Overview")
                elements.append(Paragraph("1. Dataset Overview", styles['Heading1']))
                self._add_dataset_overview(content['dataset_overview'], elements, styles)

            if 'statistical_analysis' in content:
                toc.append("2. Statistical Analysis")
                elements.append(Paragraph("2. Statistical Analysis", styles['Heading1']))
                self._add_statistical_analysis(content['statistical_analysis'], elements, styles)

            if 'visualizations' in content:
                toc.append("3. Visualizations")
                elements.append(Paragraph("3. Visualizations", styles['Heading1']))
                self._add_visualizations(content['visualizations'], elements, styles, output_path.parent)

            if 'conclusions' in content:
                toc.append("4. Conclusions")
                elements.append(Paragraph("4. Conclusions", styles['Heading1']))
                elements.append(Paragraph(content['conclusions'], styles['Normal']))

            # Build document
            doc.build(elements)

            logger.info(f"PDF report exported to: {output_path}")
            self.export_history.append({
                'format': 'pdf',
                'path': str(output_path),
                'timestamp': pd.Timestamp.now()
            })

            return output_path

        except Exception as e:
            raise ExportError(f"Failed to export PDF: {str(e)}")

    def _add_dataset_overview(
            self,
            overview: Dict[str, Any],
            elements: List,
            styles: Any
    ):
        """Add dataset overview section to PDF."""
        # Basic information table
        overview_data = [
            ["Metric", "Value"],
            ["Total Rows", f"{overview.get('total_rows', 'N/A'):,}"],
            ["Total Columns", f"{overview.get('total_columns', 'N/A'):,}"],
            ["Memory Usage", f"{overview.get('memory_mb', 'N/A'):.2f} MB"],
            ["Missing Values", f"{overview.get('missing_values', 'N/A'):,}"],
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

    def _add_statistical_analysis(
            self,
            stats: Dict[str, Any],
            elements: List,
            styles: Any
    ):
        """Add statistical analysis section to PDF."""
        if 'descriptive_stats' in stats:
            elements.append(Paragraph("Descriptive Statistics", styles['Heading2']))

            # Create simplified table for key statistics
            desc_data = [["Variable", "Mean", "Std", "Min", "Max"]]
            for var, var_stats in list(stats['descriptive_stats'].items())[:10]:  # Limit to first 10
                desc_data.append([
                    var,
                    f"{var_stats.get('mean', 0):.3f}",
                    f"{var_stats.get('std', 0):.3f}",
                    f"{var_stats.get('min', 0):.3f}",
                    f"{var_stats.get('max', 0):.3f}"
                ])

            table = Table(desc_data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 0), (-1, -1), 8)
            ]))

            elements.append(table)
            elements.append(Spacer(1, 0.2 * inch))

    def _add_visualizations(
            self,
            visualizations: Dict[str, Any],
            elements: List,
            styles: Any,
            output_dir: Path
    ):
        """Add visualization section to PDF."""
        temp_files = []

        try:
            for i, (plot_name, plot_data) in enumerate(visualizations.items()):
                if i >= 3:  # Limit to 3 plots in PDF
                    break

                # Save plot as temporary image
                temp_file = output_dir / f"temp_plot_{i}.png"

                if hasattr(plot_data, 'savefig'):  # Matplotlib figure
                    plot_data.savefig(temp_file, dpi=150, bbox_inches='tight')
                elif hasattr(plot_data, 'write_image'):  # Plotly figure
                    plot_data.write_image(str(temp_file))

                temp_files.append(temp_file)

                # Add to PDF
                elements.append(Paragraph(plot_name, styles['Heading3']))
                try:
                    img = Image(str(temp_file), width=6 * inch, height=4 * inch)
                    elements.append(img)
                except:
                    elements.append(Paragraph("Could not load image", styles['Normal']))

                elements.append(Spacer(1, 0.1 * inch))

        finally:
            # Cleanup temporary files
            for temp_file in temp_files:
                if temp_file.exists():
                    temp_file.unlink()

    @PerformanceLogger
    def export_to_excel(
            self,
            content: Dict[str, Any],
            output_path: Path
    ) -> Path:
        """
        Export analysis results to Excel workbook.

        Args:
            content: Dictionary with analysis content
            output_path: Output file path

        Returns:
            Path to created Excel file
        """
        try:
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # Dataset overview sheet
                if 'dataset_overview' in content:
                    overview_data = []
                    for key, value in content['dataset_overview'].items():
                        overview_data.append([key, value])

                    overview_df = pd.DataFrame(overview_data, columns=['Metric', 'Value'])
                    overview_df.to_excel(writer, sheet_name='Dataset Overview', index=False)

                # Statistical analysis sheets
                if 'statistical_analysis' in content:
                    stats = content['statistical_analysis']

                    # Descriptive statistics
                    if 'descriptive_stats' in stats:
                        desc_data = []
                        for var, var_stats in stats['descriptive_stats'].items():
                            desc_data.append({
                                'Variable': var,
                                'Mean': var_stats.get('mean'),
                                'Std': var_stats.get('std'),
                                'Min': var_stats.get('min'),
                                'Max': var_stats.get('max'),
                                'Count': var_stats.get('n')
                            })

                        desc_df = pd.DataFrame(desc_data)
                        desc_df.to_excel(writer, sheet_name='Descriptive Stats', index=False)

                    # Correlation matrix
                    if 'correlation_matrix' in stats:
                        corr_df = pd.DataFrame(stats['correlation_matrix'])
                        corr_df.to_excel(writer, sheet_name='Correlation Matrix')

                # Export data if provided
                if 'data' in content and isinstance(content['data'], pd.DataFrame):
                    content['data'].to_excel(writer, sheet_name='Data', index=False)

            logger.info(f"Excel report exported to: {output_path}")
            self.export_history.append({
                'format': 'excel',
                'path': str(output_path),
                'timestamp': pd.Timestamp.now()
            })

            return output_path

        except Exception as e:
            raise ExportError(f"Failed to export Excel: {str(e)}")

    @PerformanceLogger
    def export_to_word(
            self,
            content: Dict[str, Any],
            output_path: Path,
            title: str = "Research Analysis Report"
    ) -> Path:
        """
        Export analysis results to Word document.

        Args:
            content: Dictionary with analysis content
            output_path: Output file path
            title: Report title

        Returns:
            Path to created Word document
        """
        try:
            doc = Document()

            # Add title
            doc.add_heading(title, 0)

            # Add metadata
            doc.add_paragraph(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
            doc.add_paragraph()

            # Add sections
            if 'dataset_overview' in content:
                doc.add_heading('Dataset Overview', level=1)
                overview = content['dataset_overview']

                # Add table
                table = doc.add_table(rows=1, cols=2)
                table.style = 'Light Shading'

                # Header row
                hdr_cells = table.rows[0].cells
                hdr_cells[0].text = 'Metric'
                hdr_cells[1].text = 'Value'

                # Data rows
                for key, value in overview.items():
                    row_cells = table.add_row().cells
                    row_cells[0].text = str(key)
                    row_cells[1].text = str(value)

            if 'statistical_analysis' in content:
                doc.add_heading('Statistical Analysis', level=1)
                stats = content['statistical_analysis']

                if 'descriptive_stats' in stats:
                    doc.add_heading('Descriptive Statistics', level=2)

                    # Add simplified table
                    desc_table = doc.add_table(rows=1, cols=6)
                    desc_table.style = 'Light Shading'

                    # Header
                    hdr_cells = desc_table.rows[0].cells
                    headers = ['Variable', 'Mean', 'Std', 'Min', 'Max', 'Count']
                    for i, header in enumerate(headers):
                        hdr_cells[i].text = header

                    # Data (limit to first 10 variables)
                    for var, var_stats in list(stats['descriptive_stats'].items())[:10]:
                        row_cells = desc_table.add_row().cells
                        row_cells[0].text = str(var)
                        row_cells[1].text = f"{var_stats.get('mean', 0):.3f}"
                        row_cells[2].text = f"{var_stats.get('std', 0):.3f}"
                        row_cells[3].text = f"{var_stats.get('min', 0):.3f}"
                        row_cells[4].text = f"{var_stats.get('max', 0):.3f}"
                        row_cells[5].text = f"{var_stats.get('n', 0)}"

            # Save document
            doc.save(str(output_path))

            logger.info(f"Word document exported to: {output_path}")
            self.export_history.append({
                'format': 'word',
                'path': str(output_path),
                'timestamp': pd.Timestamp.now()
            })

            return output_path

        except Exception as e:
            raise ExportError(f"Failed to export Word document: {str(e)}")

    @PerformanceLogger
    def export_plots(
            self,
            plots: Dict[str, Any],
            output_dir: Path,
            formats: List[str] = ['png', 'pdf']
    ) -> Dict[str, Path]:
        """
        Export plots to multiple formats.

        Args:
            plots: Dictionary of plot objects
            output_dir: Output directory
            formats: List of formats to export

        Returns:
            Dictionary mapping plot names to file paths
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        exported_files = {}

        for plot_name, plot_obj in plots.items():
            for fmt in formats:
                try:
                    output_path = output_dir / f"{plot_name}.{fmt}"

                    if hasattr(plot_obj, 'savefig'):  # Matplotlib figure
                        plot_obj.savefig(output_path, dpi=300, bbox_inches='tight')

                    elif hasattr(plot_obj, 'write_image'):  # Plotly figure
                        plot_obj.write_image(str(output_path))

                    else:
                        logger.warning(f"Unsupported plot type for {plot_name}")
                        continue

                    exported_files[f"{plot_name}.{fmt}"] = output_path
                    logger.info(f"Exported {plot_name} to {output_path}")

                except Exception as e:
                    logger.error(f"Failed to export {plot_name} as {fmt}: {str(e)}")

        self.export_history.append({
            'format': 'plots',
            'files': exported_files,
            'timestamp': pd.Timestamp.now()
        })

        return exported_files

    def get_export_summary(self) -> Dict[str, Any]:
        """Get summary of all export operations."""
        return {
            'total_exports': len(self.export_history),
            'exports': self.export_history
        }