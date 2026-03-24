"""
reporter.py
-----------
Generates PDF and HTML diagnostic reports from anomaly detection results.
PDF is produced via ReportLab; HTML via Python's standard string templating.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Union

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)

from medilog.detector import DetectionResult


TEAL   = colors.HexColor("#009999")
RED    = colors.HexColor("#CC0000")
DARK   = colors.HexColor("#1a1a2e")
GRAY   = colors.HexColor("#555555")
LGRAY  = colors.HexColor("#f4f4f4")
WHITE  = colors.white


class ReportGenerator:
    """
    Generates PDF and HTML diagnostic reports from a DetectionResult.

    Args:
        output_dir: Directory where reports will be saved.

    Example:
        >>> gen = ReportGenerator("reports/")
        >>> pdf_path  = gen.to_pdf(result)
        >>> html_path = gen.to_html(result)
    """

    def __init__(self, output_dir: Union[str, Path] = "reports") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # PDF Report                                                           #
    # ------------------------------------------------------------------ #

    def to_pdf(self, result: DetectionResult, filename: str = "") -> Path:
        """
        Generate a PDF diagnostic report.

        Args:
            result:   DetectionResult from AnomalyDetector.detect().
            filename: Optional filename override (without extension).

        Returns:
            Path to the generated PDF file.
        """
        if not filename:
            filename = f"medilog_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        out_path = self.output_dir / f"{filename}.pdf"

        doc = SimpleDocTemplate(
            str(out_path), pagesize=A4,
            topMargin=14*mm, bottomMargin=14*mm,
            leftMargin=18*mm, rightMargin=18*mm,
        )

        styles = getSampleStyleSheet()
        title_s  = ParagraphStyle("title",  fontSize=20, fontName="Helvetica-Bold",
                                  textColor=DARK,  alignment=TA_CENTER, spaceAfter=4)
        sub_s    = ParagraphStyle("sub",    fontSize=10, fontName="Helvetica",
                                  textColor=GRAY,  alignment=TA_CENTER, spaceAfter=12)
        head_s   = ParagraphStyle("head",   fontSize=12, fontName="Helvetica-Bold",
                                  textColor=TEAL,  spaceBefore=10, spaceAfter=4)
        body_s   = ParagraphStyle("body",   fontSize=9,  fontName="Helvetica",
                                  textColor=DARK,  leading=14)
        alert_s  = ParagraphStyle("alert",  fontSize=9,  fontName="Helvetica-Bold",
                                  textColor=RED)

        story = []

        # Header
        story.append(Paragraph("MediLog Analyzer", title_s))
        story.append(Paragraph("Medical Device Log — Diagnostic Report", sub_s))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_s))
        story.append(HRFlowable(width="100%", thickness=1, color=TEAL, spaceAfter=8))

        # Summary statistics
        story.append(Paragraph("Executive Summary", head_s))
        summary_data = [
            ["Metric", "Value"],
            ["Total Records Analyzed", str(result.total_records)],
            ["Anomalies Detected",     str(result.anomaly_count)],
            ["Anomaly Rate",           f"{result.anomaly_rate * 100:.2f}%"],
            ["Report Timestamp",       datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ]
        story.append(self._make_table(summary_data))
        story.append(Spacer(1, 6))

        # Per-device breakdown
        if result.per_device_stats:
            story.append(Paragraph("Anomalies by Device Type", head_s))
            device_data = [["Device Type", "Anomaly Count"]]
            for dev, cnt in sorted(result.per_device_stats.items(), key=lambda x: -x[1]):
                device_data.append([dev, str(cnt)])
            story.append(self._make_table(device_data))
            story.append(Spacer(1, 6))

        # Top anomalous records
        story.append(Paragraph("Top 20 Anomalous Readings", head_s))
        if result.anomalies.empty:
            story.append(Paragraph("No anomalies detected in this dataset.", body_s))
        else:
            top = result.anomalies.nsmallest(20, "anomaly_score")
            cols = ["timestamp", "device_id", "device_type", "metric_name", "metric_value", "status"]
            cols = [c for c in cols if c in top.columns]
            rows = [cols] + top[cols].astype(str).values.tolist()
            story.append(self._make_table(rows, highlight_header=True))

        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%", thickness=0.5, color=GRAY))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "MediLog Analyzer — Anomaly detection powered by scikit-learn Isolation Forest.",
            ParagraphStyle("footer", fontSize=7, fontName="Helvetica", textColor=GRAY, alignment=TA_CENTER)
        ))

        doc.build(story)
        return out_path

    def _make_table(self, data: list[list], highlight_header: bool = True) -> Table:
        """Build a styled ReportLab table from a list of rows."""
        col_count = len(data[0]) if data else 1
        t = Table(data, repeatRows=1)
        style = [
            ("BACKGROUND",  (0, 0), (-1, 0),  TEAL),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  WHITE),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LGRAY]),
            ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING",     (0, 0), (-1, -1), 4),
        ]
        t.setStyle(TableStyle(style))
        return t

    # ------------------------------------------------------------------ #
    # HTML Report                                                          #
    # ------------------------------------------------------------------ #

    def to_html(self, result: DetectionResult, filename: str = "") -> Path:
        """
        Generate an HTML diagnostic report.

        Args:
            result:   DetectionResult from AnomalyDetector.detect().
            filename: Optional filename override (without extension).

        Returns:
            Path to the generated HTML file.
        """
        if not filename:
            filename = f"medilog_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        out_path = self.output_dir / f"{filename}.html"

        top_anomalies = ""
        if not result.anomalies.empty:
            cols = ["timestamp", "device_id", "device_type", "metric_name", "metric_value", "status"]
            cols = [c for c in cols if c in result.anomalies.columns]
            top  = result.anomalies.nsmallest(20, "anomaly_score")[cols]
            rows = ""
            for _, row in top.iterrows():
                rows += "<tr>" + "".join(f"<td>{v}</td>" for v in row.values) + "</tr>\n"
            headers = "".join(f"<th>{c}</th>" for c in cols)
            top_anomalies = f"<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>"
        else:
            top_anomalies = "<p>No anomalies detected.</p>"

        device_rows = ""
        for dev, cnt in sorted(result.per_device_stats.items(), key=lambda x: -x[1]):
            device_rows += f"<tr><td>{dev}</td><td>{cnt}</td></tr>\n"

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MediLog Analyzer — Diagnostic Report</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', sans-serif; background: #f0f4f8; color: #1a1a2e; }}
    .container {{ max-width: 1000px; margin: 40px auto; padding: 0 20px; }}
    header {{ background: #009999; color: white; padding: 30px; border-radius: 8px; margin-bottom: 24px; }}
    header h1 {{ font-size: 2rem; }}
    header p  {{ font-size: 0.9rem; opacity: 0.85; margin-top: 6px; }}
    .card {{ background: white; border-radius: 8px; padding: 24px; margin-bottom: 20px;
             box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
    .card h2 {{ font-size: 1.1rem; color: #009999; margin-bottom: 14px;
                border-bottom: 2px solid #009999; padding-bottom: 6px; }}
    .stats-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
    .stat-box {{ background: #f4f4f4; border-radius: 6px; padding: 16px; text-align: center; }}
    .stat-box .value {{ font-size: 2rem; font-weight: bold; color: #009999; }}
    .stat-box .label {{ font-size: 0.8rem; color: #555; margin-top: 4px; }}
    .anomaly-rate .value {{ color: {'#CC0000' if result.anomaly_rate > 0.1 else '#009999'}; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th {{ background: #009999; color: white; padding: 10px 12px; text-align: left; }}
    td {{ padding: 8px 12px; border-bottom: 1px solid #e0e0e0; }}
    tr:nth-child(even) td {{ background: #f9f9f9; }}
    footer {{ text-align: center; color: #888; font-size: 0.8rem; margin-top: 30px; padding-bottom: 30px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>🏥 MediLog Analyzer</h1>
      <p>Medical Device Log — Diagnostic Report &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </header>

    <div class="card">
      <h2>Executive Summary</h2>
      <div class="stats-grid">
        <div class="stat-box">
          <div class="value">{result.total_records:,}</div>
          <div class="label">Total Records</div>
        </div>
        <div class="stat-box">
          <div class="value">{result.anomaly_count:,}</div>
          <div class="label">Anomalies Detected</div>
        </div>
        <div class="stat-box anomaly-rate">
          <div class="value">{result.anomaly_rate * 100:.1f}%</div>
          <div class="label">Anomaly Rate</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Anomalies by Device Type</h2>
      <table>
        <thead><tr><th>Device Type</th><th>Anomaly Count</th></tr></thead>
        <tbody>{device_rows}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>Top 20 Anomalous Readings</h2>
      {top_anomalies}
    </div>

    <footer>MediLog Analyzer &mdash; Anomaly detection powered by scikit-learn Isolation Forest.</footer>
  </div>
</body>
</html>"""

        out_path.write_text(html, encoding="utf-8")
        return out_path
