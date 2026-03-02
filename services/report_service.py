import os
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

class ReportService:
    """
    Generates professional PDF reports from analysis results.
    """
    def generate_report(self, job_data: dict, output_path: str):
        doc = SimpleDocTemplate(output_path, pagesize=LETTER)
        styles = getSampleStyleSheet()
        elements = []

        # Header
        elements.append(Paragraph(f"FinaceAI Analysis Report: {job_data.get('ticker')}", styles['Title']))
        elements.append(Spacer(1, 12))
        
        # Summary Section
        elements.append(Paragraph("Executive Summary", styles['Heading2']))
        elements.append(Paragraph(f"Direction: {job_data.get('direction', 'N/A').upper()}", styles['Normal']))
        elements.append(Paragraph(f"Confidence Score: {job_data.get('confidence_score', 0):.1%}", styles['Normal']))
        elements.append(Paragraph(f"SEC Compliance: {'PASS' if job_data.get('is_compliant') else 'MANUAL REVIEW REQUIRED'}", styles['Normal']))
        elements.append(Spacer(1, 12))

        # Key Drivers
        elements.append(Paragraph("Key Movement Drivers", styles['Heading3']))
        for driver in job_data.get("key_drivers", []):
            elements.append(Paragraph(f"• {driver}", styles['Normal']))
        elements.append(Spacer(1, 12))

        # Fact Check Alerts
        elements.append(Paragraph("Cross-Modal Fact Check Alerts", styles['Heading3']))
        alerts = job_data.get("fact_check_alerts", [])
        if alerts:
            data = [["Timestamp", "Type", "Claim"]]
            for a in alerts:
                data.append([f"{a.get('timestamp_s')}s", a.get("entailment").upper(), a.get("claim")[:50] + "..."])
            
            t = Table(data, colWidths=[60, 100, 300])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(t)
        else:
            elements.append(Paragraph("No factual contradictions identified.", styles['Normal']))

        # Build PDF
        doc.build(elements)
        return output_path
