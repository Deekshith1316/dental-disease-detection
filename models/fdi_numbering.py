import numpy as np
from typing import List, Dict, Any, Tuple

FDI_TOOTH_NAMES = {
    # Quadrant 1: Maxillary (Upper) Right (Viewer's Left on radiograph)
    18: "Maxillary Right Third Molar (Wisdom Tooth)",
    17: "Maxillary Right Second Molar",
    16: "Maxillary Right First Molar",
    15: "Maxillary Right Second Premolar",
    14: "Maxillary Right First Premolar",
    13: "Maxillary Right Canine",
    12: "Maxillary Right Lateral Incisor",
    11: "Maxillary Right Central Incisor",
    
    # Quadrant 2: Maxillary (Upper) Left (Viewer's Right on radiograph)
    21: "Maxillary Left Central Incisor",
    22: "Maxillary Left Lateral Incisor",
    23: "Maxillary Left Canine",
    24: "Maxillary Left First Premolar",
    25: "Maxillary Left Second Premolar",
    26: "Maxillary Left First Molar",
    27: "Maxillary Left Second Molar",
    28: "Maxillary Left Third Molar (Wisdom Tooth)",
    
    # Quadrant 3: Mandibular (Lower) Left (Viewer's Right on radiograph)
    31: "Mandibular Left Central Incisor",
    32: "Mandibular Left Lateral Incisor",
    33: "Mandibular Left Canine",
    34: "Mandibular Left First Premolar",
    35: "Mandibular Left Second Premolar",
    36: "Mandibular Left First Molar",
    37: "Mandibular Left Second Molar",
    38: "Mandibular Left Third Molar (Wisdom Tooth)",
    
    # Quadrant 4: Mandibular (Lower) Right (Viewer's Left on radiograph)
    48: "Mandibular Right Third Molar (Wisdom Tooth)",
    47: "Mandibular Right Second Molar",
    46: "Mandibular Right First Molar",
    45: "Mandibular Right Second Premolar",
    44: "Mandibular Right First Premolar",
    43: "Mandibular Right Canine",
    42: "Mandibular Right Lateral Incisor",
    41: "Mandibular Right Central Incisor"
}

FDI_QUADRANTS = {
    1: "Upper Right (Maxillary)",
    2: "Upper Left (Maxillary)",
    3: "Lower Left (Mandibular)",
    4: "Lower Right (Mandibular)"
}

class FDISystem:
    """
    Implements universal FDI two-digit tooth numbering, spatial quadrant mapping,
    and automatic matching between pathology lesions and host teeth.
    """
    
    @staticmethod
    def get_tooth_info(fdi_num: int) -> Dict[str, Any]:
        num = int(fdi_num)
        quad = num // 10
        pos = num % 10
        name = FDI_TOOTH_NAMES.get(num, f"Tooth #{num}")
        quad_name = FDI_QUADRANTS.get(quad, "Unknown Quadrant")
        
        is_molar = pos in [6, 7, 8]
        is_premolar = pos in [4, 5]
        is_anterior = pos in [1, 2, 3]
        
        return {
            'fdi': num,
            'name': name,
            'quadrant': quad,
            'quadrant_name': quad_name,
            'type': 'Molar' if is_molar else ('Premolar' if is_premolar else 'Anterior')
        }

    @classmethod
    def assign_fdi_numbers(cls, tooth_boxes: List[Dict[str, Any]], image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """
        Takes detected tooth bounding boxes `[{'box': [x1, y1, x2, y2], 'confidence': ...}]`,
        partitions them into Maxillary (Upper) and Mandibular (Lower) arches,
        and assigns standard FDI notation according to spatial sequence.
        """
        if not tooth_boxes:
            return []
            
        h, w = image_shape[:2]
        midline_x = w / 2.0
        midline_y = h / 2.0
        
        # Calculate centroids
        processed_teeth = []
        for i, t in enumerate(tooth_boxes):
            box = t.get('box', [0, 0, 10, 10])
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            processed_teeth.append({
                'id': i,
                'box': box,
                'centroid': (cx, cy),
                'confidence': t.get('confidence', 0.95),
                'raw_item': t
            })
            
        # Separate into upper and lower arches based on median of y coordinates
        y_coords = [item['centroid'][1] for item in processed_teeth]
        median_y = float(np.median(y_coords))
        
        upper_teeth = [t for t in processed_teeth if t['centroid'][1] <= median_y]
        lower_teeth = [t for t in processed_teeth if t['centroid'][1] > median_y]
        
        # If all teeth clustered in one vertical band (like bitewing or single periapical),
        # split by relative vertical centroid
        if not upper_teeth or not lower_teeth:
            sorted_by_y = sorted(processed_teeth, key=lambda t: t['centroid'][1])
            split_idx = len(sorted_by_y) // 2
            upper_teeth = sorted_by_y[:split_idx]
            lower_teeth = sorted_by_y[split_idx:]

        # Sort left-to-right (viewer's left to right in radiograph)
        # In dental radiology:
        # Viewer's Left = Patient's Right (Quadrant 1 upper, Quadrant 4 lower)
        # Viewer's Right = Patient's Left (Quadrant 2 upper, Quadrant 3 lower)
        upper_teeth.sort(key=lambda t: t['centroid'][0])
        lower_teeth.sort(key=lambda t: t['centroid'][0])
        
        # Assign FDI for Upper:
        # 18 down to 11 on the left side of midline, 21 up to 28 on the right side of midline
        result = []
        
        # Helper to assign upper arch
        for t in upper_teeth:
            cx = t['centroid'][0]
            # Standard panoramic distribution estimate
            normalized_x = cx / w  # 0.0 (far right of patient, viewer's left) to 1.0 (far left of patient)
            if normalized_x < 0.5:
                # Quadrant 1 (18, 17, 16, 15, 14, 13, 12, 11)
                # Position from 8 down to 1
                pos = int(np.clip(round(8 - (normalized_x / 0.5) * 7), 1, 8))
                fdi = 10 + pos
            else:
                # Quadrant 2 (21, 22, 23, 24, 25, 26, 27, 28)
                pos = int(np.clip(round(1 + ((normalized_x - 0.5) / 0.5) * 7), 1, 8))
                fdi = 20 + pos
                
            info = cls.get_tooth_info(fdi)
            t['fdi'] = fdi
            t['tooth_name'] = info['name']
            t['quadrant'] = info['quadrant']
            t['quadrant_name'] = info['quadrant_name']
            t['arch'] = 'Maxillary (Upper)'
            result.append(t)
            
        # Helper to assign lower arch
        for t in lower_teeth:
            cx = t['centroid'][0]
            normalized_x = cx / w
            if normalized_x < 0.5:
                # Quadrant 4 (48 down to 41)
                pos = int(np.clip(round(8 - (normalized_x / 0.5) * 7), 1, 8))
                fdi = 40 + pos
            else:
                # Quadrant 3 (31 up to 38)
                pos = int(np.clip(round(1 + ((normalized_x - 0.5) / 0.5) * 7), 1, 8))
                fdi = 30 + pos
                
            info = cls.get_tooth_info(fdi)
            t['fdi'] = fdi
            t['tooth_name'] = info['name']
            t['quadrant'] = info['quadrant']
            t['quadrant_name'] = info['quadrant_name']
            t['arch'] = 'Mandibular (Lower)'
            result.append(t)
            
        return result

    @classmethod
    def match_finding_to_tooth(cls, finding_box: List[int], teeth: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Associates a detected disease bounding box with the closest host tooth.
        """
        if not teeth:
            return {'fdi': None, 'tooth_name': 'Unspecified Tooth Location'}
            
        fx1, fy1, fx2, fy2 = finding_box
        fcx = (fx1 + fx2) / 2.0
        fcy = (fy1 + fy2) / 2.0
        
        best_tooth = None
        min_dist = float('inf')
        
        for t in teeth:
            tx1, ty1, tx2, ty2 = t['box']
            tcx = (tx1 + tx2) / 2.0
            tcy = (ty1 + ty2) / 2.0
            
            # Check for bounding box overlap first
            overlap_x = max(0, min(fx2, tx2) - max(fx1, tx1))
            overlap_y = max(0, min(fy2, ty2) - max(fy1, ty1))
            overlap_area = overlap_x * overlap_y
            
            # Euclidean distance between centers
            dist = np.sqrt((fcx - tcx)**2 + (fcy - tcy)**2)
            
            if overlap_area > 0:
                dist -= 1000.0  # Priority to overlapping boxes
                
            if dist < min_dist:
                min_dist = dist
                best_tooth = t
                
        if best_tooth:
            return {
                'fdi': best_tooth.get('fdi'),
                'tooth_name': best_tooth.get('tooth_name'),
                'quadrant': best_tooth.get('quadrant'),
                'quadrant_name': best_tooth.get('quadrant_name')
            }
        return {'fdi': None, 'tooth_name': 'Adjacent alveolar region'}
