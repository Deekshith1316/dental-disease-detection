import os
import unittest
import cv2
import numpy as np
from config import Config
from models.quality_checker import QualityChecker
from models.segmenter import StructureSegmenter
from models.fdi_numbering import FDISystem
from models.detector import DentalDetector
from utils.image_processing import ImageProcessor

class TestInferencePipeline(unittest.TestCase):
    def setUp(self):
        self.xray_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_panoramic_xray.png')
        self.intraoral_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_intraoral_photo.png')
        self.blurry_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_invalid_blurry.png')
        self.nondental_path = os.path.join(Config.SAMPLE_FOLDER, 'sample_invalid_nondental.png')

    def test_quality_checker_valid_xray(self):
        img_rgb, _, _ = ImageProcessor.load_and_anonymize(self.xray_path)
        is_valid, msg, metrics = QualityChecker.evaluate_image(img_rgb, expected_type='xray')
        self.assertTrue(is_valid, f"Valid radiograph should pass quality check: {msg}")
        self.assertIn('blur_score', metrics)

    def test_quality_checker_valid_intraoral(self):
        img_rgb, _, _ = ImageProcessor.load_and_anonymize(self.intraoral_path)
        is_valid, msg, metrics = QualityChecker.evaluate_image(img_rgb, expected_type='intraoral')
        self.assertTrue(is_valid, f"Valid intraoral photo should pass quality check: {msg}")

    def test_quality_checker_rejects_blurry(self):
        img_rgb, _, _ = ImageProcessor.load_and_anonymize(self.blurry_path)
        is_valid, msg, metrics = QualityChecker.evaluate_image(img_rgb, expected_type='xray')
        self.assertFalse(is_valid, "Severely blurry image must be rejected")
        self.assertIn("blurry", msg.lower())

    def test_quality_checker_rejects_nondental(self):
        img_rgb, _, _ = ImageProcessor.load_and_anonymize(self.nondental_path)
        is_valid, msg, metrics = QualityChecker.evaluate_image(img_rgb, expected_type='xray')
        self.assertFalse(is_valid, "Non-dental colorful landscape must be rejected for X-ray")

    def test_structure_segmentation(self):
        img_rgb, _, _ = ImageProcessor.load_and_anonymize(self.xray_path)
        seg = StructureSegmenter()
        results = seg.segment_structures(img_rgb, image_type='xray')
        
        self.assertIn('teeth', results)
        self.assertIn('tissue_layers', results)
        self.assertGreater(len(results['teeth']), 0, "Must segment teeth")
        
        tissues = results['tissue_layers']
        self.assertIn('enamel', tissues)
        self.assertIn('pulp', tissues)
        self.assertIn('bone', tissues)

    def test_fdi_numbering(self):
        teeth_boxes = [
            {'box': [100, 100, 140, 180]},
            {'box': [250, 100, 290, 180]},
            {'box': [450, 100, 490, 180]},
            {'box': [100, 260, 140, 340]},
            {'box': [450, 260, 490, 340]}
        ]
        assigned = FDISystem.assign_fdi_numbers(teeth_boxes, (400, 800))
        self.assertEqual(len(assigned), len(teeth_boxes))
        for t in assigned:
            self.assertIn('fdi', t)
            self.assertTrue(11 <= t['fdi'] <= 48, f"FDI #{t['fdi']} must be within standard 11-48 range")

    def test_pathology_detection(self):
        img_rgb, _, _ = ImageProcessor.load_and_anonymize(self.xray_path)
        seg = StructureSegmenter()
        structures = seg.segment_structures(img_rgb, 'xray')
        teeth_with_fdi = FDISystem.assign_fdi_numbers(structures['teeth'], img_rgb.shape)
        
        det = DentalDetector()
        findings = det.detect(img_rgb, 'xray', teeth_with_fdi)
        self.assertIsInstance(findings, list)
        self.assertGreater(len(findings), 0)
        
        for f in findings:
            self.assertIn('disease_name', f)
            self.assertIn('severity', f)
            self.assertIn(f['severity'], ['mild', 'moderate', 'severe'])
            self.assertIn('confidence', f)
            self.assertTrue(0.0 <= f['confidence'] <= 1.0)
            self.assertIn('recommendation', f)

if __name__ == '__main__':
    unittest.main()

