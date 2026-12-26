import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dentai-secure-clinical-decision-key-2026')
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    REPORT_FOLDER = os.path.join(BASE_DIR, 'static', 'reports')
    SAMPLE_FOLDER = os.path.join(BASE_DIR, 'sample_data')
    DATABASE_PATH = os.path.join(BASE_DIR, 'dentai.db')
    CAVITY_MODEL_PATH = os.environ.get(
        'CAVITY_MODEL_PATH',
        os.path.join(BASE_DIR, 'dental_cavity_model (1).keras')
    )
    CAVITY_MODEL_THRESHOLD = float(os.environ.get('CAVITY_MODEL_THRESHOLD', '0.5'))
    PORT = int(os.environ.get('DENTAI_PORT', '5000'))
    
    # 32 MB max upload limit (suitable for high-res panoramic X-rays & 16-bit DICOM)
    MAX_CONTENT_LENGTH = 32 * 1024 * 1024
    
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'dicom'}
    
    # Quality Checker thresholds
    MIN_IMAGE_DIMENSION = 200
    LAPLACIAN_BLUR_THRESHOLD = 30.0  # Images with variance lower than this are flagged blurry
    
    # Default Demo Doctor account
    DEFAULT_DOCTOR = {
        'id': 1,
        'name': 'Dr. Sarah Smith, DDS',
        'email': 'dr.smith@dentai.clinic',
        'password': 'password123',
        'clinic': 'Metro Dental & Maxillofacial Diagnostic Center',
        'license_no': 'DEN-89412-NY'
    }

# Ensure required runtime folders exist
os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(Config.REPORT_FOLDER, exist_ok=True)
os.makedirs(Config.SAMPLE_FOLDER, exist_ok=True)
