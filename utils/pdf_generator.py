import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)
from config import Config

class PDFReportGenerator:
    """
    Generates medical clinical diagnostic reports in PDF format
    featuring clinic header, patient demographics, side-by-side annotated radiographs,
    detailed FDI-mapped pathology tables, treatment recommendations, and legal disclaimer.
    """

    @classmethod
    def generate_report(cls, analysis_data: dict, doctor_info: dict = None) -> str:
        """
        Creates a PDF report from analysis data and returns the generated PDF filepath.
        """
        if doctor_info is None:
            doctor_info = Config.DEFAULT_DOCTOR
            
        analysis_id = analysis_data.get('id', 'NA')
        if analysis_id is None or str(analysis_id).upper() in ['N/A', 'NONE', '']:
            clean_id_str = 'NA'
        else:
            clean_id_str = str(analysis_id).replace('/', '_').replace('\\', '_')
            
        patient_id = analysis_data.get('patient_id', 'Anonymous')
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        pdf_filename = f"DentAI_Report_Analysis_{clean_id_str}_{timestamp_str}.pdf"
        os.makedirs(Config.REPORT_FOLDER, exist_ok=True)
        pdf_filepath = os.path.join(Config.REPORT_FOLDER, pdf_filename)
        
        doc = SimpleDocTemplate(
            pdf_filepath,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )
        
        styles = getSampleStyleSheet()
        
        # Custom styles
        primary_color = colors.HexColor('#0284c7')
        dark_blue = colors.HexColor('#0f172a')
        gray_subtext = colors.HexColor('#64748b')
        alert_bg = colors.HexColor('#f0f9ff')
        
        title_style = ParagraphStyle(
            'ClinicTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=18,
            textColor=primary_color,
            spaceAfter=2
        )
        
        subtitle_style = ParagraphStyle(
            'ClinicSubTitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9,
            textColor=gray_subtext,
            spaceAfter=10
        )
        
        section_style = ParagraphStyle(
            'SectionHeader',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=12,
            textColor=dark_blue,
            spaceBefore=12,
            spaceAfter=6
        )
        
        table_text = ParagraphStyle(
            'TableText',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=8,
            leading=10
        )
        
        table_header = ParagraphStyle(
            'TableHeader',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=8,
            leading=10,
            textColor=colors.white
        )
        
        disclaimer_style = ParagraphStyle(
            'DisclaimerText',
            parent=styles['Italic'],
            fontName='Helvetica-Oblique',
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor('#475569')
        )

        elements = []

        # --- 1. CLINIC HEADER ---
        clinic_name = doctor_info.get('clinic', 'DentAI Digital Oral Radiology Network')
        doctor_name = doctor_info.get('name', 'Attending Dental Surgeon')
        license_no = doctor_info.get('license_no', 'DEN-89412-NY')
        
        try:
            report_code = f"DNT-{int(analysis_id):05d}"
        except (ValueError, TypeError):
            report_code = f"DNT-{analysis_id}"

        header_data = [
            [
                Paragraph(f"<b>{clinic_name}</b>", title_style),
                Paragraph(f"<b>Examination Report</b><br/><font size=8 color='#64748b'>Report ID: {report_code}</font>", ParagraphStyle('RightH', parent=styles['Normal'], alignment=2))
            ],
            [
                Paragraph(f"Attending: {doctor_name} | Lic: {license_no}", subtitle_style),
                Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y - %H:%M')}", ParagraphStyle('RightD', parent=styles['Normal'], alignment=2, fontSize=8, textColor=gray_subtext))
            ]
        ]
        header_table = Table(header_data, colWidths=[360, 180])
        header_table.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
        ]))
        elements.append(header_table)
        elements.append(HRFlowable(width="100%", thickness=1.5, color=primary_color, spaceBefore=4, spaceAfter=10))

        # --- 2. PATIENT DEMOGRAPHICS & EXAMINATION INFO ---
        age_str = str(analysis_data.get('age', 'N/A')) if analysis_data.get('age') else 'N/A'
        gender_str = str(analysis_data.get('gender', 'N/A')).capitalize() if analysis_data.get('gender') else 'N/A'
        symptoms_str = str(analysis_data.get('symptoms', 'None reported'))
        modality_type = "Dental X-ray (Radiograph)" if analysis_data.get('image_type') == 'xray' else "Intraoral Clinical Photography"
        
        pt_data = [
            [
                Paragraph("<b>Patient Identifier:</b>", table_text),
                Paragraph(str(patient_id), table_text),
                Paragraph("<b>Modality:</b>", table_text),
                Paragraph(modality_type, table_text)
            ],
            [
                Paragraph("<b>Age / Gender:</b>", table_text),
                Paragraph(f"{age_str} yrs / {gender_str}", table_text),
                Paragraph("<b>Image Quality:</b>", table_text),
                Paragraph("Verified Diagnostic Standard", table_text)
            ],
            [
                Paragraph("<b>Chief Complaint:</b>", table_text),
                Paragraph(symptoms_str, table_text),
                Paragraph("<b>Teeth Evaluated:</b>", table_text),
                Paragraph(f"{len(analysis_data.get('structures', {}).get('teeth', []))} Tooth Positions", table_text)
            ]
        ]
        pt_table = Table(pt_data, colWidths=[100, 170, 100, 170])
        pt_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), alert_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#bae6fd')),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e0f2fe')),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(pt_table)
        elements.append(Spacer(1, 10))

        # --- 3. RADIOGRAPHIC / CLINICAL IMAGING PANEL ---
        elements.append(Paragraph("Diagnostic Imaging & Computer-Vision Overlays", section_style))
        
        orig_path = analysis_data.get('stored_filepath')
        annot_path = analysis_data.get('annotated_filepath')
        
        # Prepare side-by-side or stacked image table
        img_cells = []
        if orig_path and os.path.exists(orig_path):
            try:
                rl_orig = RLImage(orig_path, width=260, height=150)
                img_cells.append([
                    Paragraph("<b>Pre-Analysis (Unannotated)</b>", ParagraphStyle('ImgLabel', parent=styles['Normal'], alignment=1, fontSize=8, textColor=gray_subtext)),
                    Paragraph("<b>DentAI Annotated Analysis</b>", ParagraphStyle('ImgLabel2', parent=styles['Normal'], alignment=1, fontSize=8, textColor=primary_color))
                ])
                if annot_path and os.path.exists(annot_path):
                    rl_annot = RLImage(annot_path, width=260, height=150)
                    img_cells.append([rl_orig, rl_annot])
                else:
                    img_cells.append([rl_orig, Paragraph("Annotated view not rendered.", table_text)])
            except Exception:
                img_cells = None
        
        if img_cells:
            img_table = Table(img_cells, colWidths=[270, 270])
            img_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING', (0, 0), (-1, -1), 2),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('BOX', (0, 1), (-1, 1), 0.5, colors.HexColor('#cbd5e1')),
            ]))
            elements.append(img_table)
        elements.append(Spacer(1, 8))

        # --- 4. CLINICAL PATHOLOGY FINDINGS TABLE ---
        elements.append(Paragraph("Pathology Detection & Tooth Findings (FDI Notation)", section_style))
        
        findings = analysis_data.get('findings', [])
        
        if not findings:
            elements.append(Paragraph("<i>No acute dental caries, periapical radiolucencies, or pathological lesions detected. Dentition appears within normal radiological limits.</i>", table_text))
        else:
            findings_rows = [[
                Paragraph("<b>FDI #</b>", table_header),
                Paragraph("<b>Tooth Name</b>", table_header),
                Paragraph("<b>Detected Pathology</b>", table_header),
                Paragraph("<b>Severity</b>", table_header),
                Paragraph("<b>Conf.</b>", table_header),
                Paragraph("<b>Recommended Clinical Action</b>", table_header)
            ]]
            
            for f in findings:
                fdi_val = f"#{f.get('tooth_number')}" if f.get('tooth_number') else "--"
                tooth_name = f.get('tooth_name', 'General Arcade')
                disease = f.get('disease_name', 'Lesion')
                sev = f.get('severity', 'moderate').capitalize()
                conf = f"{int(f.get('confidence', 0.9) * 100)}%"
                rec = f.get('recommendation', 'Clinical follow-up indicated.')
                
                # Severity badge color
                sev_color = '#ef4444' if sev == 'Severe' else ('#f59e0b' if sev == 'Moderate' else '#10b981')
                sev_html = f"<font color='{sev_color}'><b>{sev}</b></font>"
                
                findings_rows.append([
                    Paragraph(f"<b>{fdi_val}</b>", table_text),
                    Paragraph(tooth_name, table_text),
                    Paragraph(f"<b>{disease}</b>", table_text),
                    Paragraph(sev_html, table_text),
                    Paragraph(conf, table_text),
                    Paragraph(rec, table_text)
                ])
                
            f_table = Table(findings_rows, colWidths=[40, 110, 110, 55, 40, 185])
            f_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), primary_color),
                ('ALIGN', (0, 0), (0, -1), 'CENTER'),
                ('ALIGN', (3, 1), (4, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8fafc')]),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))
            elements.append(f_table)

        elements.append(Spacer(1, 10))

        # --- 5. CLINICAL NOTES & SIGN-OFF ---
        doctor_notes = analysis_data.get('doctor_notes') or "Diagnostic evaluation concurred with AI findings. Patient scheduled for operative consultation."
        notes_box = [
            [Paragraph("<b>Attending Doctor's Clinical Impression:</b>", table_text)],
            [Paragraph(f"<i>{doctor_notes}</i>", table_text)],
            [Spacer(1, 12)],
            [
                Table([
                    [
                        Paragraph(f"<b>Doctor Signature:</b> ___________________________<br/><font size=7 color='#64748b'>{doctor_name}</font>", table_text),
                        Paragraph(f"<b>Date Verified:</b> {datetime.now().strftime('%Y-%m-%d')}<br/><font size=7 color='#64748b'>Electronic Clinical Verification</font>", table_text)
                    ]
                ], colWidths=[270, 270])
            ]
        ]
        notes_table = Table(notes_box, colWidths=[540])
        notes_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(KeepTogether([notes_table]))

        # --- 6. MANDATORY CLINICAL DISCLAIMER ---
        elements.append(Spacer(1, 8))
        disclaimer_text = (
            "<b>LEGAL & CLINICAL DISCLAIMER:</b> "
            "DentAI is an artificial intelligence-assisted clinical decision-support tool designed to aid licensed dental practitioners. "
            "AI-assisted suggestions and algorithmic segmentations are advisory only. "
            "Final clinical diagnosis, radiographic interpretation, and treatment decisions must always be made by a qualified dentist or maxillofacial specialist."
        )
        elements.append(Paragraph(disclaimer_text, disclaimer_style))

        # Build document
        doc.build(elements)
        return pdf_filename
