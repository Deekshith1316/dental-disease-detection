import os
import unittest
import numpy as np
from utils.dicom_handler import DICOMHandler
from config import Config

class TestDICOMHandler(unittest.TestCase):
    def setUp(self):
        self.sample_dcm = os.path.join(Config.SAMPLE_FOLDER, 'sample_dental_radiograph.dcm')
        self.assertTrue(os.path.exists(self.sample_dcm), "Sample DICOM file must exist")

    def test_is_dicom_file(self):
        self.assertTrue(DICOMHandler.is_dicom_file(self.sample_dcm))
        self.assertFalse(DICOMHandler.is_dicom_file("non_existent_file.png"))

    def test_load_and_anonymize_dicom(self):
        img_rgb, metadata, anon_path = DICOMHandler.load_dicom_image(self.sample_dcm)
        
        self.assertIsInstance(img_rgb, np.ndarray)
        self.assertEqual(len(img_rgb.shape), 3) # 3-channel RGB
        self.assertEqual(img_rgb.shape[2], 3)
        self.assertEqual(img_rgb.dtype, np.uint8)
        
        # Verify metadata extraction & anonymization
        self.assertTrue(metadata.get('anonymized'))
        self.assertEqual(metadata.get('modality'), 'DX')
        
        # Verify anonymized copy created on disk
        self.assertTrue(os.path.exists(anon_path))

if __name__ == '__main__':
    unittest.main()

