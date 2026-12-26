import os
import shutil
import uuid
import time
from datetime import datetime
from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, send_from_directory, jsonify
)
from werkzeug.utils import secure_filename

from config import Config
from database import (
    init_db, authenticate_doctor, get_or_create_patient,
    save_analysis_record, update_analysis_report, get_analysis_by_id,
    get_all_analyses, delete_analysis_by_id
)
from utils.auth import login_required, get_current_doctor, login_doctor, logout_doctor
from utils.image_processing import ImageProcessor
from utils.pdf_generator import PDFReportGenerator
from models.quality_checker import QualityChecker
from models.segmenter import StructureSegmenter
from models.fdi_numbering import FDISystem
from models.detector import DentalDetector

app = Flask(__name__)
app.config.from_object(Config)

# Initialize database schema
init_db()

# Initialize AI Inference Singletons
segmenter = StructureSegmenter()
detector = DentalDetector(
    model_weights_path=Config.CAVITY_MODEL_PATH,
    model_threshold=Config.CAVITY_MODEL_THRESHOLD
)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        doctor = authenticate_doctor(email, password)
        if doctor:
            login_doctor(doctor)
            flash(f"Welcome back, {doctor['name']}. Clinical diagnostic session active.", "success")
            next_url = request.args.get('next') or url_for('upload_page')
            return redirect(next_url)
        else:
            flash("Invalid email or password. Please verify credentials or use demo doctor access.", "danger")
    return render_template('login.html')

@app.route('/logout')
def logout():
    logout_doctor()
    flash("You have successfully signed out of the clinical session.", "info")
    return redirect(url_for('home'))

@app.route('/upload')
def upload_page():
    # If not logged in, auto log in as default demo doctor for seamless evaluation
    if not session.get('doctor_id'):
        session['doctor_id'] = Config.DEFAULT_DOCTOR['id']
        session['doctor_name'] = Config.DEFAULT_DOCTOR['name']
        session['doctor_email'] = Config.DEFAULT_DOCTOR['email']
        session['doctor_clinic'] = Config.DEFAULT_DOCTOR['clinic']
        session['doctor_license'] = Config.DEFAULT_DOCTOR['license_no']
        
    selected_modality = request.args.get('modality', 'xray')
    default_patient_id = f"PT-{datetime.now().strftime('%Y%m%d%H%M')}"
    return render_template(
        'upload.html',
        selected_modality=selected_modality,
        default_patient_id=default_patient_id
    )

@app.route('/analyze', methods=['POST'])
def analyze_image():
    t_start = time.time()
    
    # 1. Validate Form Fields
    image_type = request.form.get('image_type', 'xray')
    modality_subtype = request.form.get('modality_subtype', 'panoramic' if image_type == 'xray' else 'intraoral_photo')
    patient_id = request.form.get('patient_id', '').strip() or f"PT-{datetime.now().strftime('%Y%m%d%H%M')}"
    age = request.form.get('age')
    gender = request.form.get('gender')
    symptoms = request.form.get('symptoms', '').strip()
    doctor_notes = request.form.get('doctor_notes', '').strip()

    age_val = int(age) if age and age.isdigit() else None

    # 2. File Ingestion
    if 'file' not in request.files or not request.files['file'].filename:
        flash("No image or DICOM file selected. Please select a dental image to analyze.", "warning")
        return redirect(url_for('upload_page'))

    file = request.files['file']
    original_filename = secure_filename(file.filename)
    if not allowed_file(original_filename):
        flash("Unsupported file format. Please upload JPG, PNG, or DICOM (.dcm) files.", "danger")
        return redirect(url_for('upload_page'))

    # Unique storage name
    uid = uuid.uuid4().hex[:10]
    ext = os.path.splitext(original_filename)[1].lower()
    stored_name = f"scan_{uid}{ext}"
    stored_path = os.path.join(Config.UPLOAD_FOLDER, stored_name)
    file.save(stored_path)

    try:
        # 3. Load, Window, and Anonymize (strip PHI / EXIF)
        img_rgb, metadata, clean_img_path = ImageProcessor.load_and_anonymize(stored_path)
        clean_filename = os.path.basename(clean_img_path)

        # 4. Clinical Quality & Domain Validation Check
        is_valid, quality_msg, quality_metrics = QualityChecker.evaluate_image(img_rgb, expected_type=image_type)
        if not is_valid:
            # Clean up uploaded raw file
            try:
                if os.path.exists(stored_path):
                    os.remove(stored_path)
            except Exception:
                pass
            flash(f"Clinical Quality Check Rejected: {quality_msg}", "danger")
            return redirect(url_for('upload_page', modality=image_type))

        # 5. Dental Structure Segmentation & FDI Numbering
        structures = segmenter.segment_structures(img_rgb, image_type=image_type)
        teeth = structures.get('teeth', [])
        
        # Assign FDI Two-Digit Notation (11-48)
        teeth_with_fdi = FDISystem.assign_fdi_numbers(teeth, img_rgb.shape)
        structures['teeth'] = teeth_with_fdi

        # 6. Pathology Detection (Caries, Lesions, Bone Loss, Impacted, Fillings, etc.)
        findings = detector.detect(img_rgb, image_type=image_type, teeth=teeth_with_fdi)

        # 7. Render Multi-Layer Annotated Radiograph
        tissue_overlay = structures.get('overlay_rgba')
        annotated_rgb = ImageProcessor.render_clinical_overlay(
            base_rgb=img_rgb,
            findings=findings,
            teeth=teeth_with_fdi,
            tissue_overlay_rgba=tissue_overlay,
            show_boxes=True,
            show_masks=True,
            show_teeth=True
        )
        
        annotated_filename = f"annotated_{uid}.png"
        annotated_path = os.path.join(Config.UPLOAD_FOLDER, annotated_filename)
        from PIL import Image
        Image.fromarray(annotated_rgb).save(annotated_path, "PNG")

        # 8. Record in SQLite Database
        get_or_create_patient(patient_id, age=age_val, gender=gender, symptoms=symptoms)
        
        inference_time = round(time.time() - t_start, 2)
        summary_stats = {
            'inference_time_sec': inference_time,
            'findings_count': len(findings),
            'teeth_detected': len(teeth_with_fdi),
            'quality_passed': True
        }

        analysis_data = {
            'patient_id': patient_id,
            'image_type': image_type,
            'modality_subtype': modality_subtype,
            'original_filename': original_filename,
            'stored_filename': clean_filename,
            'annotated_filename': annotated_filename,
            'report_filename': '', # Will be set after PDF generation
            'findings': findings,
            'structures': structures,
            'quality_metrics': quality_metrics,
            'summary_stats': summary_stats,
            'doctor_notes': doctor_notes,
            'age': age_val,
            'gender': gender,
            'symptoms': symptoms,
            'stored_filepath': clean_img_path,
            'annotated_filepath': annotated_path
        }

        # 9. Save Record to SQLite first to obtain analysis ID
        analysis_id = save_analysis_record(analysis_data)
        analysis_data['id'] = analysis_id

        # 10. Generate Clinical Diagnostic PDF Report
        doctor_info = get_current_doctor() or Config.DEFAULT_DOCTOR
        pdf_filename = PDFReportGenerator.generate_report(analysis_data, doctor_info=doctor_info)
        update_analysis_report(analysis_id, pdf_filename)
        
        flash(f"Analysis completed successfully in {inference_time}s ({len(findings)} findings identified).", "success")
        return redirect(url_for('view_results', analysis_id=analysis_id))

    except Exception as e:
        import traceback
        traceback.print_exc()
        flash(f"An error occurred during diagnostic processing: {str(e)}", "danger")
        return redirect(url_for('upload_page'))

@app.route('/results/<int:analysis_id>')
def view_results(analysis_id):
    analysis = get_analysis_by_id(analysis_id)
    if not analysis:
        flash(f"Analysis Case #{analysis_id} not found.", "warning")
        return redirect(url_for('home'))
    return render_template('results.html', analysis=analysis)

@app.route('/report/<int:analysis_id>')
def download_report(analysis_id):
    analysis = get_analysis_by_id(analysis_id)
    if not analysis or not analysis.get('report_filename'):
        flash("PDF Report not found for this case.", "warning")
        return redirect(url_for('home'))
        
    report_file = analysis['report_filename']
    report_path = os.path.join(Config.REPORT_FOLDER, report_file)
    
    # If file was deleted or needs regeneration
    if not os.path.exists(report_path):
        analysis['stored_filepath'] = os.path.join(Config.UPLOAD_FOLDER, analysis['stored_filename'])
        analysis['annotated_filepath'] = os.path.join(Config.UPLOAD_FOLDER, analysis['annotated_filename'])
        doctor_info = get_current_doctor() or Config.DEFAULT_DOCTOR
        report_file = PDFReportGenerator.generate_report(analysis, doctor_info=doctor_info)
        
    return send_from_directory(Config.REPORT_FOLDER, report_file, as_attachment=True)

@app.route('/history')
def patient_history():
    analyses = get_all_analyses(limit=100)
    return render_template('history.html', analyses=analyses)

@app.route('/about')
def about_page():
    return render_template('about.html')

@app.route('/sample/<sample_name>')
def load_sample(sample_name):
    """
    Directly initiates analysis on a sample dental image or DICOM file
    for instant user testing without file picking.
    """
    sample_path = os.path.join(Config.SAMPLE_FOLDER, sample_name)
    if not os.path.exists(sample_path):
        flash(f"Sample file {sample_name} not found.", "danger")
        return redirect(url_for('upload_page'))

    subtype = request.args.get('subtype', 'panoramic')
    image_type = 'intraoral' if 'intraoral' in sample_name else 'xray'

    # Copy sample to uploads
    uid = uuid.uuid4().hex[:10]
    ext = os.path.splitext(sample_name)[1].lower()
    target_filename = f"sample_{uid}{ext}"
    target_path = os.path.join(Config.UPLOAD_FOLDER, target_filename)
    shutil.copy2(sample_path, target_path)

    # Process sample
    t_start = time.time()
    img_rgb, metadata, clean_img_path = ImageProcessor.load_and_anonymize(target_path)
    clean_filename = os.path.basename(clean_img_path)

    is_valid, quality_msg, quality_metrics = QualityChecker.evaluate_image(img_rgb, expected_type=image_type)
    if not is_valid:
        flash(f"Sample Quality Check Failed: {quality_msg}", "danger")
        return redirect(url_for('upload_page'))

    structures = segmenter.segment_structures(img_rgb, image_type=image_type)
    teeth_with_fdi = FDISystem.assign_fdi_numbers(structures.get('teeth', []), img_rgb.shape)
    structures['teeth'] = teeth_with_fdi

    findings = detector.detect(img_rgb, image_type=image_type, teeth=teeth_with_fdi)

    tissue_overlay = structures.get('overlay_rgba')
    annotated_rgb = ImageProcessor.render_clinical_overlay(
        base_rgb=img_rgb,
        findings=findings,
        teeth=teeth_with_fdi,
        tissue_overlay_rgba=tissue_overlay,
        show_boxes=True,
        show_masks=True,
        show_teeth=True
    )
    
    annotated_filename = f"annotated_sample_{uid}.png"
    annotated_path = os.path.join(Config.UPLOAD_FOLDER, annotated_filename)
    from PIL import Image
    Image.fromarray(annotated_rgb).save(annotated_path, "PNG")

    patient_id = f"SAMPLE-{uid[:6].upper()}"
    get_or_create_patient(patient_id, age=35, gender='female', symptoms='Routine clinical dental evaluation')

    summary_stats = {
        'inference_time_sec': round(time.time() - t_start, 2),
        'findings_count': len(findings),
        'teeth_detected': len(teeth_with_fdi),
        'quality_passed': True
    }

    analysis_data = {
        'patient_id': patient_id,
        'image_type': image_type,
        'modality_subtype': subtype,
        'original_filename': sample_name,
        'stored_filename': clean_filename,
        'annotated_filename': annotated_filename,
        'findings': findings,
        'structures': structures,
        'quality_metrics': quality_metrics,
        'summary_stats': summary_stats,
        'doctor_notes': 'Clinical sample diagnostic verification.',
        'age': 35,
        'gender': 'female',
        'symptoms': 'Routine clinical dental evaluation',
        'stored_filepath': clean_img_path,
        'annotated_filepath': annotated_path
    }

    # Save Record to SQLite first to obtain analysis ID
    analysis_id = save_analysis_record(analysis_data)
    analysis_data['id'] = analysis_id

    doctor_info = get_current_doctor() or Config.DEFAULT_DOCTOR
    pdf_filename = PDFReportGenerator.generate_report(analysis_data, doctor_info=doctor_info)
    update_analysis_report(analysis_id, pdf_filename)

    flash(f"Clinical Sample Loaded & Analyzed in {summary_stats['inference_time_sec']}s!", "success")
    return redirect(url_for('view_results', analysis_id=analysis_id))

@app.route('/api/delete/<int:analysis_id>', methods=['POST'])
def api_delete_case(analysis_id):
    try:
        delete_analysis_by_id(analysis_id)
        return jsonify({'success': True, 'message': 'Record deleted'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/health')
def api_health():
    return jsonify({
        'status': 'healthy',
        'service': 'DentAI Dental Clinical Decision Support API',
        'timestamp': datetime.now().isoformat(),
        'inference_engine': 'Keras cavity classifier / OpenCV clinical pipeline',
        'cavity_model': {
            'path': Config.CAVITY_MODEL_PATH,
            'loaded': detector.model_loaded,
            'error': detector.model_error
        }
    })

if __name__ == '__main__':
    print("==========================================================")
    print("   DentAI - Clinical Dental Decision Support Server       ")
    print("   Local Address: http://127.0.0.1:5000                   ")
    print("   Demo Doctor: dr.smith@dentai.clinic / password123       ")
    print("==========================================================")
    app.run(host='127.0.0.1', port=Config.PORT, debug=True)
