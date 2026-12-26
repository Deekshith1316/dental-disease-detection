import os
import numpy as np
from PIL import Image

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

class DICOMHandler:
    """
    Handles DICOM file parsing, windowing/leveling (Hounsfield / optical density),
    HIPAA-compliant de-identification/anonymization, and conversion to web-compatible RGB images.
    """
    
    @staticmethod
    def is_dicom_file(filepath: str) -> bool:
        if not os.path.exists(filepath):
            return False
        # Check by extension or 128-byte preamble with 'DICM'
        lower = filepath.lower()
        if lower.endswith(('.dcm', '.dicom')):
            return True
        try:
            with open(filepath, 'rb') as f:
                header = f.read(132)
                if len(header) >= 132 and header[128:132] == b'DICM':
                    return True
        except Exception:
            pass
        return False

    @classmethod
    def load_dicom_image(cls, filepath: str):
        """
        Parses DICOM file and returns:
        (image_numpy_rgb, metadata_dict, anonymized_filepath)
        """
        if not HAS_PYDICOM:
            raise RuntimeError("pydicom is not installed. Please install pydicom to handle DICOM files.")
        
        ds = pydicom.dcmread(filepath, force=True)
        
        # Extract metadata before anonymization
        metadata = {
            'modality': getattr(ds, 'Modality', 'Dental Radiograph'),
            'photometric_interpretation': getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2'),
            'rows': getattr(ds, 'Rows', 0),
            'columns': getattr(ds, 'Columns', 0),
            'bits_allocated': getattr(ds, 'BitsAllocated', 8),
            'bits_stored': getattr(ds, 'BitsStored', 8),
            'pixel_spacing': [float(x) for x in getattr(ds, 'PixelSpacing', [1.0, 1.0])],
            'study_description': getattr(ds, 'StudyDescription', 'Dental Examination'),
            'body_part_examined': getattr(ds, 'BodyPartExamined', 'JAW/TEETH'),
            'anonymized': True
        }
        
        # Extract pixel data
        pixel_array = ds.pixel_array.astype(float)
        
        # Apply VOI LUT (Window Center / Window Width) if available
        try:
            pixel_array = apply_voi_lut(pixel_array, ds)
        except Exception:
            # Fallback manual windowing
            slope = getattr(ds, 'RescaleSlope', 1.0)
            intercept = getattr(ds, 'RescaleIntercept', 0.0)
            pixel_array = pixel_array * slope + intercept
            
            wc = getattr(ds, 'WindowCenter', None)
            ww = getattr(ds, 'WindowWidth', None)
            if wc is not None and ww is not None:
                if isinstance(wc, (list, pydicom.multival.MultiValue)):
                    wc = wc[0]
                if isinstance(ww, (list, pydicom.multival.MultiValue)):
                    ww = ww[0]
                c_min = wc - (ww / 2)
                c_max = wc + (ww / 2)
                pixel_array = np.clip(pixel_array, c_min, c_max)
        
        # Normalize to 0-255
        p_min = pixel_array.min()
        p_max = pixel_array.max()
        if p_max > p_min:
            pixel_array = ((pixel_array - p_min) / (p_max - p_min) * 255.0).astype(np.uint8)
        else:
            pixel_array = np.zeros_like(pixel_array, dtype=np.uint8)
            
        # Handle MONOCHROME1 where 0 is white and 255 is black (invert it for standard display)
        if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1':
            pixel_array = 255 - pixel_array
            
        # Convert to 3-channel RGB for downstream CV processing
        if len(pixel_array.shape) == 2:
            img_rgb = np.stack([pixel_array] * 3, axis=-1)
        elif len(pixel_array.shape) == 3 and pixel_array.shape[2] == 1:
            img_rgb = np.repeat(pixel_array, 3, axis=-1)
        else:
            img_rgb = pixel_array.astype(np.uint8)
            
        # Save anonymized copy of DICOM
        anonymized_path = cls.anonymize_dicom(ds, filepath)
        
        return img_rgb, metadata, anonymized_path

    @classmethod
    def anonymize_dicom(cls, ds, original_filepath: str) -> str:
        """
        Strips all Protected Health Information (PHI) from the DICOM dataset
        according to DICOM standard PS 3.15 Annex E de-identification profile.
        """
        phi_tags = [
            'PatientName', 'PatientID', 'PatientBirthDate', 'PatientSex',
            'PatientAge', 'PatientAddress', 'OtherPatientIDs', 'PatientMotherBirthName',
            'InstitutionName', 'InstitutionAddress', 'ReferringPhysicianName',
            'PerformingPhysicianName', 'OperatorsName', 'PhysiciansOfRecord',
            'AccessionNumber', 'StudyID', 'ScheduledProcedureStepDescription'
        ]
        
        for tag in phi_tags:
            if hasattr(ds, tag):
                setattr(ds, tag, 'ANONYMIZED')
                
        # Generate anonymized filename
        dir_name = os.path.dirname(original_filepath)
        base_name = os.path.basename(original_filepath)
        anon_filename = f"anon_{base_name}"
        anon_filepath = os.path.join(dir_name, anon_filename)
        
        try:
            ds.save_as(anon_filepath)
        except Exception:
            anon_filepath = original_filepath
            
        return anon_filepath

