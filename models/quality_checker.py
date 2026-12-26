import numpy as np
import cv2
from typing import Tuple, Dict, Any

class QualityChecker:
    """
    Validates clinical image quality:
    - Checks dimensions (minimum resolution)
    - Detects severe blur via Laplacian variance
    - Detects overexposure / underexposure / flat images
    - Validates dental domain characteristics (rejects non-dental pictures like landscapes/cars)
    """

    @classmethod
    def evaluate_image(cls, img_rgb: np.ndarray, expected_type: str = 'xray') -> Tuple[bool, str, Dict[str, Any]]:
        """
        Validates the image.
        Returns:
            is_valid (bool): True if passes quality checks, False if rejected
            message (str): Clinical feedback or reason for rejection
            metrics (dict): Numeric quality indicators (blur, contrast, brightness, dental_score)
        """
        if img_rgb is None or not isinstance(img_rgb, np.ndarray) or img_rgb.size == 0:
            return False, "Failed to decode image data. Please ensure the file is an intact JPG, PNG, or DICOM.", {}

        h, w = img_rgb.shape[:2]
        if h < 200 or w < 200:
            return False, f"Image resolution ({w}x{h}) is too low for diagnostic decision support. Minimum required: 200x200 px.", {
                'resolution': f"{w}x{h}", 'status': 'low_resolution'
            }

        # Convert to Grayscale & HSV
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        # 1. Blur evaluation using Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        is_blurry = laplacian_var < 15.0

        # 2. Exposure / Contrast analysis
        mean_brightness = float(np.mean(gray))
        std_contrast = float(np.std(gray))

        is_underexposed = mean_brightness < 15.0 or std_contrast < 12.0
        is_overexposed = mean_brightness > 245.0

        # 3. Saturation (colorfulness) check
        saturation = float(np.mean(hsv[:, :, 1])) / 255.0

        metrics = {
            'resolution': f"{w}x{h}",
            'blur_score': round(laplacian_var, 2),
            'mean_brightness': round(mean_brightness, 2),
            'contrast_std': round(std_contrast, 2),
            'color_saturation': round(saturation, 3),
            'expected_modality': expected_type
        }

        # Check blur rejection
        if is_blurry:
            return False, (
                f"Image is too blurry or out-of-focus for accurate tooth and lesion analysis "
                f"(Sharpness score: {round(laplacian_var, 1)}, threshold: 20.0). "
                f"Please upload a clearer radiograph or photograph."
            ), metrics

        # Check exposure rejection
        if is_underexposed:
            return False, (
                "Image appears severely underexposed or lacking contrast. "
                "Dental structures cannot be reliably discerned. Please upload an appropriately exposed image."
            ), metrics

        if is_overexposed:
            return False, (
                "Image is completely washed out / overexposed with blown highlights. "
                "Please upload a calibrated diagnostic image."
            ), metrics

        # 4. Modality-specific Dental Domain Heuristic Validation
        if expected_type == 'xray':
            # Dental radiographs are monochrome (grayscale) with low saturation
            if saturation > 0.22:
                return False, (
                    "Image has high color saturation, indicating a color photograph rather than a dental X-ray. "
                    "Please select 'Intraoral photo' mode or upload a grayscale panoramic/periapical/bitewing radiograph."
                ), metrics

            # Check for high-contrast radiopaque dental structures (teeth/bone) vs background
            # Typically has tooth crowns (bright >= 150) and pulp/air spaces
            high_intensity_ratio = float(np.sum(gray > 160)) / gray.size
            low_intensity_ratio = float(np.sum(gray < 70)) / gray.size

            if high_intensity_ratio < 0.02 and low_intensity_ratio < 0.05:
                return False, (
                    "Image does not display characteristic radiopacity distributions of dental X-rays "
                    "(missing enamel/bone density signatures). Please verify the file is a dental radiograph."
                ), metrics

        elif expected_type == 'intraoral':
            # Intraoral photos must show oral colors: gingiva/mucosa (reds/pinks) and teeth (white/enamel)
            # Hue in OpenCV is 0..180: Red/Pink is around 0..20 and 160..180
            h_channel = hsv[:, :, 0]
            s_channel = hsv[:, :, 1]
            v_channel = hsv[:, :, 2]

            # Red/Pink mask for gum tissue (H in [0, 22] or [160, 180], S > 40, V > 50)
            gum_mask = (((h_channel <= 22) | (h_channel >= 155)) & (s_channel > 35) & (v_channel > 40))
            gum_ratio = float(np.sum(gum_mask)) / gray.size

            # Tooth mask (low-to-moderate saturation, high brightness: V > 120, S < 90)
            tooth_mask = ((s_channel < 90) & (v_channel > 110))
            tooth_ratio = float(np.sum(tooth_mask)) / gray.size

            # Check if predominantly green/blue (e.g. landscape grass, blue sky)
            nature_mask = ((h_channel >= 35) & (h_channel <= 130) & (s_channel > 70))
            nature_ratio = float(np.sum(nature_mask)) / gray.size

            metrics['gum_tissue_ratio'] = round(gum_ratio, 3)
            metrics['enamel_ratio'] = round(tooth_ratio, 3)

            if nature_ratio > 0.35 and gum_ratio < 0.05:
                return False, (
                    "Image does not appear to be an intraoral dental view (detected outdoor/non-biological color spectrum). "
                    "Please upload a clear intraoral clinical photograph of teeth and gingiva."
                ), metrics

            if gum_ratio < 0.01 and tooth_ratio < 0.05:
                return False, (
                    "Image lacks oral tissue and enamel color characteristics. "
                    "Please provide an intraoral photograph showing teeth and gum margins."
                ), metrics

        return True, "Image passed clinical quality verification.", metrics
