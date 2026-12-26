import os
import cv2
import numpy as np
from PIL import Image, ImageOps
from typing import Dict, Any, List, Tuple
from utils.dicom_handler import DICOMHandler

class ImageProcessor:
    """
    Image loading, preprocessing, EXIF metadata anonymization,
    and clinical visualization rendering (bounding boxes, segmentation masks, FDI tags).
    """

    @classmethod
    def load_and_anonymize(cls, filepath: str) -> Tuple[np.ndarray, Dict[str, Any], str]:
        """
        Loads image (JPG, PNG, or DICOM), strips PHI/EXIF metadata,
        and returns: (image_rgb, metadata, clean_image_path)
        """
        metadata = {'original_path': filepath}
        
        # Check if DICOM
        if DICOMHandler.is_dicom_file(filepath):
            img_rgb, dcm_meta, anon_path = DICOMHandler.load_dicom_image(filepath)
            metadata.update(dcm_meta)
            # Save anonymized PNG copy for browser rendering
            browser_path = os.path.splitext(anon_path)[0] + "_preview.png"
            Image.fromarray(img_rgb).save(browser_path, "PNG")
            return img_rgb, metadata, browser_path
        
        # Standard JPG/PNG: Strip EXIF to ensure patient privacy
        try:
            with Image.open(filepath) as pil_img:
                # Transpose according to EXIF orientation then strip EXIF
                pil_img = ImageOps.exif_transpose(pil_img)
                # Convert to RGB
                if pil_img.mode != 'RGB':
                    pil_img = pil_img.convert('RGB')
                
                # Save sanitized copy without EXIF data
                dir_name = os.path.dirname(filepath)
                base_name = os.path.basename(filepath)
                anon_path = os.path.join(dir_name, f"anon_{base_name}")
                
                img_rgb = np.array(pil_img)
                # Save sanitized RGB clean image
                clean_img = Image.fromarray(img_rgb)
                clean_img.save(anon_path, quality=95)
                metadata.update({
                    'width': pil_img.width,
                    'height': pil_img.height,
                    'format': pil_img.format or 'JPEG',
                    'anonymized': True
                })
                return img_rgb, metadata, anon_path
        except Exception as e:
            # Fallback to OpenCV
            bgr = cv2.imread(filepath)
            if bgr is None:
                raise ValueError(f"Could not load image from {filepath}")
            img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return img_rgb, metadata, filepath

    @classmethod
    def render_clinical_overlay(
        cls,
        base_rgb: np.ndarray,
        findings: List[Dict[str, Any]],
        teeth: List[Dict[str, Any]],
        tissue_overlay_rgba: np.ndarray = None,
        show_boxes: bool = True,
        show_masks: bool = True,
        show_teeth: bool = True
    ) -> np.ndarray:
        """
        Renders multi-layer clinical annotations onto the radiograph/photo:
        - Semi-transparent tissue masks (enamel, dentin, pulp, root, bone)
        - Tooth segmentation boundaries and FDI number badges
        - Disease bounding boxes with confidence and severity color badges
        """
        annotated = base_rgb.copy()
        h, w = base_rgb.shape[:2]

        # 1. Blend tissue segmentation mask if enabled
        if show_masks and tissue_overlay_rgba is not None:
            # Alpha blending
            alpha = (tissue_overlay_rgba[:, :, 3] / 255.0) * 0.45
            for c in range(3):
                annotated[:, :, c] = (
                    annotated[:, :, c] * (1.0 - alpha) + 
                    tissue_overlay_rgba[:, :, c] * alpha
                ).astype(np.uint8)

        # 2. Draw Tooth FDI badges & outlines if enabled
        if show_teeth and teeth:
            for t in teeth:
                bx = t['box']
                fdi = t.get('fdi', '')
                # Subtle dashed/thin box around tooth
                cv2.rectangle(annotated, (bx[0], bx[1]), (bx[2], bx[3]), (59, 130, 246), 1, cv2.LINE_AA)
                
                # Badge with tooth number
                if fdi:
                    badge_text = f"#{fdi}"
                    font_scale = max(0.4, min(0.65, w / 1600.0))
                    thickness = 1
                    (tw, th_box), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                    
                    # Position badge at top or bottom depending on arch
                    arch = t.get('arch', '')
                    if 'Maxillary' in arch:
                        by1 = max(0, bx[1] - th_box - 4)
                        by2 = bx[1]
                    else:
                        by1 = bx[3]
                        by2 = min(h, bx[3] + th_box + 4)
                    
                    bx1 = bx[0]
                    bx2 = bx[0] + tw + 6
                    
                    # Blue badge background
                    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (37, 99, 235), -1)
                    cv2.putText(
                        annotated, badge_text, (bx1 + 3, by2 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
                    )

        # 3. Draw Pathology Findings Bounding Boxes
        if show_boxes and findings:
            for item in findings:
                box = item.get('box', [])
                if len(box) != 4:
                    continue
                x1, y1, x2, y2 = box
                
                # Get color
                hex_color = item.get('color', '#ef4444')
                color_bgr = cls._hex_to_bgr(hex_color)
                color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
                
                # Bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color_rgb, 2, cv2.LINE_AA)
                
                # Semi-transparent lesion highlight interior
                sub_img = annotated[y1:y2, x1:x2]
                if sub_img.size > 0:
                    overlay_rect = np.full_like(sub_img, color_rgb)
                    cv2.addWeighted(overlay_rect, 0.22, sub_img, 0.78, 0, sub_img)
                    annotated[y1:y2, x1:x2] = sub_img
                
                # Label tag: "Finding Name [Sev] (Conf%)"
                disease_name = item.get('disease_name', 'Finding')
                fdi_str = f"T#{item['tooth_number']} " if item.get('tooth_number') else ""
                conf_str = f"{int(item.get('confidence', 0.9) * 100)}%"
                sev_str = item.get('severity', '').capitalize()
                
                label = f"{fdi_str}{disease_name} [{sev_str} {conf_str}]"
                font_scale = max(0.42, min(0.68, w / 1500.0))
                thickness = 1
                (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                
                # Tag placement
                tag_y1 = max(0, y1 - lh - 6)
                tag_y2 = y1
                tag_x1 = x1
                tag_x2 = min(w, x1 + lw + 8)
                
                cv2.rectangle(annotated, (tag_x1, tag_y1), (tag_x2, tag_y2), color_rgb, -1)
                cv2.putText(
                    annotated, label, (tag_x1 + 4, tag_y2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
                )

        return annotated

    @staticmethod
    def _hex_to_bgr(hex_str: str) -> Tuple[int, int, int]:
        hex_str = hex_str.lstrip('#')
        if len(hex_str) == 6:
            r = int(hex_str[0:2], 16)
            g = int(hex_str[2:4], 16)
            b = int(hex_str[4:6], 16)
            return (b, g, r)
        return (68, 68, 239)
