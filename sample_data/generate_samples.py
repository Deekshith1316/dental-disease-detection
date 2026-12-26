import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config

try:
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

def generate_panoramic_xray(filepath: str, width: int = 800, height: int = 400):
    """
    Generates a realistic synthetic dental panoramic radiograph (OPG / Orthopantomogram).
    Shows upper and lower jaw curvature, mandibular canal, radiopaque tooth arches,
    pulp canals, restorations, and mild caries.
    """
    img = np.zeros((height, width), dtype=np.uint8)
    
    # 1. Background soft tissue & bone gradient
    y_coords, x_coords = np.mgrid[0:height, 0:width]
    # Jaw bone arch brightness
    jaw_glow = np.exp(-((y_coords - height * 0.52)**2) / (2 * (height * 0.28)**2))
    img = (jaw_glow * 75).astype(np.uint8)
    
    # Mandibular base radiopacity
    cv2.ellipse(img, (width//2, int(height*0.82)), (int(width*0.44), int(height*0.22)), 0, 0, 180, 110, -1)
    # Maxillary sinus radiolucency (dark cavities on left and right)
    cv2.ellipse(img, (int(width*0.28), int(height*0.30)), (65, 35), 0, 0, 360, 25, -1)
    cv2.ellipse(img, (int(width*0.72), int(height*0.30)), (65, 35), 0, 0, 360, 25, -1)
    
    # 2. Draw Teeth along upper and lower arches
    # Upper arch teeth (14 teeth across)
    for i in range(14):
        # Parametric curve for upper arcade
        t = (i - 6.5) / 6.5  # -1 to 1
        tx = int(width * 0.5 + t * (width * 0.40))
        ty = int(height * 0.40 + (t**2) * (height * 0.08))
        
        tw = int(width * 0.024)
        th = int(height * 0.16)
        
        # Draw tooth crown & root
        # Crown
        cv2.rectangle(img, (tx - tw, ty), (tx + tw, ty + int(th*0.4)), 200, -1)
        # Root apex pointing upwards
        root_pts = np.array([
            [tx - tw + 3, ty],
            [tx + tw - 3, ty],
            [tx, ty - int(th*0.6)]
        ], np.int32)
        cv2.fillPoly(img, [root_pts], 165)
        
        # Pulp canal (darker center)
        cv2.line(img, (tx, ty - int(th*0.45)), (tx, ty + int(th*0.2)), 60, 2)
        
        # Add a metallic restoration on tooth 16 (i = 3)
        if i == 3:
            cv2.rectangle(img, (tx - tw + 2, ty + 2), (tx + tw - 2, ty + int(th*0.22)), 255, -1)
            
        # Add a carious radiolucency on tooth 24 (i = 9)
        if i == 9:
            cv2.circle(img, (tx + tw - 2, ty + int(th*0.15)), 4, 45, -1)

    # Lower arch teeth (14 teeth across)
    for i in range(14):
        t = (i - 6.5) / 6.5
        tx = int(width * 0.5 + t * (width * 0.38))
        ty = int(height * 0.56 - (t**2) * (height * 0.06))
        
        tw = int(width * 0.022)
        th = int(height * 0.18)
        
        # Crown
        cv2.rectangle(img, (tx - tw, ty - int(th*0.4)), (tx + tw, ty), 195, -1)
        # Root apex pointing downwards
        root_pts = np.array([
            [tx - tw + 2, ty],
            [tx + tw - 2, ty],
            [tx, ty + int(th*0.6)]
        ], np.int32)
        cv2.fillPoly(img, [root_pts], 160)
        
        # Pulp canal
        cv2.line(img, (tx, ty - int(th*0.2)), (tx, ty + int(th*0.45)), 55, 2)
        
        # Add root canal filling on tooth 36 (i = 10)
        if i == 10:
            cv2.line(img, (tx, ty - int(th*0.2)), (tx, ty + int(th*0.52)), 250, 3)
            
        # Add periapical lesion (dark halo at root apex) on tooth 46 (i = 3)
        if i == 3:
            cv2.circle(img, (tx, ty + int(th*0.6)), 9, 35, -1)

    # Blur slightly for natural radiography appearance
    img = cv2.GaussianBlur(img, (5, 5), 1.2)
    # Add subtle radiological noise
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img_noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    cv2.imwrite(filepath, img_noisy)
    return filepath

def generate_intraoral_photo(filepath: str, width: int = 700, height: int = 500):
    """
    Generates a synthetic clinical intraoral camera photograph.
    Features realistic gingival mucosa (pink/red), teeth enamel (ivory/white),
    interdental papillae, and clinical signs of localized gingivitis & calculus.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 1. Background oral cavity / dark background
    img[:, :] = [25, 10, 20] # BGR dark maroon/shadow
    
    # 2. Gingiva (Gums) top band and bottom band
    # Pink gingiva: BGR ~ [120, 100, 215]
    cv2.rectangle(img, (0, 0), (width, int(height * 0.45)), (110, 90, 210), -1)
    cv2.rectangle(img, (0, int(height * 0.65)), (width, height), (110, 90, 210), -1)
    
    # Scalloped gingival margins (interdental papillae)
    teeth_centers = [int(width * (0.12 + 0.13 * i)) for i in range(7)]
    for cx in teeth_centers:
        # Upper papillae
        cv2.ellipse(img, (cx, int(height * 0.38)), (36, 32), 0, 0, 180, (230, 235, 240), -1)
        # Tooth body (Ivory/Enamel)
        cv2.rectangle(img, (cx - 32, int(height * 0.38)), (cx + 32, int(height * 0.62)), (220, 230, 240), -1)
        # Incisal edge translucency
        cv2.rectangle(img, (cx - 30, int(height * 0.60)), (cx + 30, int(height * 0.63)), (200, 210, 218), -1)
        
    # Localized Gingivitis (intense red marginal erythema along tooth 3 & 4)
    inflamed_color = (60, 40, 225) # Deep red in BGR
    cv2.ellipse(img, (teeth_centers[2], int(height * 0.37)), (34, 12), 0, 0, 180, inflamed_color, -1)
    cv2.ellipse(img, (teeth_centers[3], int(height * 0.37)), (34, 12), 0, 0, 180, inflamed_color, -1)
    
    # Supragingival calculus / plaque deposits (yellow/tan near cervical collar)
    calculus_color = (60, 150, 210) # Tan/yellowish in BGR
    cv2.rectangle(img, (teeth_centers[4] - 22, int(height * 0.37)), (teeth_centers[4] + 20, int(height * 0.41)), calculus_color, -1)
    
    # Small occlusal/incisal caries chip
    cv2.circle(img, (teeth_centers[1] + 12, int(height * 0.58)), 5, (20, 30, 45), -1)
    
    # Natural subtle smoothing and realistic enamel texture
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    # Add subtle clinical photography texture
    noise = np.random.normal(0, 3, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    cv2.imwrite(filepath, img)
    return filepath

def generate_dicom_file(filepath: str, width: int = 512, height: int = 512):
    """
    Generates a valid DICOM (.dcm) file using pydicom with standard
    dental radiographic metadata and 16-bit grayscale pixel data.
    """
    if not HAS_PYDICOM:
        return None
        
    # Create synthetic radiograph image
    gray_8bit = np.zeros((height, width), dtype=np.uint8)
    generate_panoramic_xray_patch(gray_8bit)
    
    # Scale to 16-bit (Hounsfield standard)
    pixel_array_16 = (gray_8bit.astype(np.uint16) * 256)
    
    # DICOM File Meta Information
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.1.1' # Digital X-Ray Image Storage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()
    
    # Main Dataset
    ds = Dataset()
    ds.file_meta = file_meta
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    
    # Clinical Tags
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = 'DX' # Digital Radiography
    ds.BodyPartExamined = 'JAW'
    ds.StudyDescription = 'Panoramic Dental Radiograph'
    ds.SeriesDescription = 'Full Mouth Survey'
    ds.PatientName = 'DOE^JOHN'
    ds.PatientID = 'DENT-PT-9801'
    ds.PatientBirthDate = '19880415'
    ds.PatientSex = 'M'
    ds.InstitutionName = 'Metropolitan Dental Imaging'
    ds.PhotometricInterpretation = 'MONOCHROME2'
    ds.SamplesPerPixel = 1
    ds.Rows = height
    ds.Columns = width
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0 # Unsigned integer
    ds.RescaleIntercept = "0"
    ds.RescaleSlope = "1"
    ds.WindowCenter = "32768"
    ds.WindowWidth = "65535"
    ds.PixelData = pixel_array_16.tobytes()
    
    pydicom.dcmwrite(filepath, ds, write_like_original=False)
    return filepath

def generate_panoramic_xray_patch(img: np.ndarray):
    h, w = img.shape
    # Draw simple arcade
    cv2.ellipse(img, (w//2, int(h*0.5)), (int(w*0.42), int(h*0.28)), 0, 0, 360, 90, 8)
    for i in range(12):
        angle = np.pi * 0.15 + (i / 11.0) * (np.pi * 0.70)
        tx = int(w//2 + np.cos(angle) * (w * 0.38))
        ty = int(h//2 + np.sin(angle) * (h * 0.24))
        cv2.circle(img, (tx, ty), 16, 210, -1)
        cv2.circle(img, (tx, ty), 4, 60, -1)

def generate_invalid_samples():
    """Generates invalid images for quality check verification"""
    # 1. Severely blurry image
    blurry_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_invalid_blurry.png')
    img = np.ones((400, 400, 3), dtype=np.uint8) * 128
    cv2.putText(img, "BLUR TEST", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (130, 130, 130), 2)
    img_blurred = cv2.GaussianBlur(img, (51, 51), 30)
    cv2.imwrite(blurry_path, img_blurred)
    
    # 2. Non-dental image (e.g. bright green and blue landscape)
    nondental_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_invalid_nondental.png')
    img_nature = np.zeros((400, 500, 3), dtype=np.uint8)
    # Bright blue sky
    img_nature[:200, :] = [235, 180, 50] # BGR for bright sky blue
    # Bright green grass
    img_nature[200:, :] = [40, 200, 60]  # BGR for vibrant green grass
    cv2.imwrite(nondental_path, img_nature)

def build_all_sample_files():
    os.makedirs(Config.SAMPLE_FOLDER, exist_ok=True)
    
    xray_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_panoramic_xray.png')
    generate_panoramic_xray(xray_path)
    
    periapical_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_periapical_xray.png')
    generate_panoramic_xray(periapical_path, width=500, height=500)
    
    intraoral_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_intraoral_photo.png')
    generate_intraoral_photo(intraoral_path)
    
    dicom_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_dental_radiograph.dcm')
    generate_dicom_file(dicom_path)
    
    generate_invalid_samples()
    print("All sample medical test images and DICOM files generated successfully!")

if __name__ == '__main__':
    build_all_sample_files()
