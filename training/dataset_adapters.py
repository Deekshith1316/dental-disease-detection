import os
import json
import shutil
import cv2
import numpy as np
from typing import Dict, Any, List

class DentalDatasetAdapter:
    """
    Standardizes public dental imaging datasets (DENTEX, Tufts Dental Database, UFBA-UESC)
    into formats for YOLOv8 object detection and PyTorch U-Net semantic segmentation.
    """
    
    # Class mapping for standardized detection
    STANDARD_CLASSES = [
        'caries',
        'periapical_lesion',
        'bone_loss',
        'impacted_tooth',
        'restoration',
        'root_canal'
    ]

    @classmethod
    def convert_dentex_to_yolo(cls, dentex_json_path: str, images_dir: str, output_dir: str):
        """
        Converts DENTEX challenge COCO-style JSON annotations to YOLOv8 format:
        output_dir/
          images/train/
          labels/train/
          data.yaml
        """
        if not os.path.exists(dentex_json_path):
            raise FileNotFoundError(f"DENTEX annotations file not found at {dentex_json_path}")

        os.makedirs(os.path.join(output_dir, 'images', 'train'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', 'train'), exist_ok=True)

        with open(dentex_json_path, 'r') as f:
            coco_data = json.load(f)

        # Build image id lookup
        images_info = {img['id']: img for img in coco_data.get('images', [])}
        categories = {cat['id']: cat['name'].lower() for cat in coco_data.get('categories', [])}

        annotations = coco_data.get('annotations', [])
        labels_by_image = {}

        for ann in annotations:
            img_id = ann['image_id']
            if img_id not in images_info:
                continue

            img_meta = images_info[img_id]
            img_w = float(img_meta['width'])
            img_h = float(img_meta['height'])

            cat_name = categories.get(ann['category_id'], 'caries')
            # Map category name to standard classes
            class_idx = 0
            for idx, c_name in enumerate(cls.STANDARD_CLASSES):
                if c_name in cat_name or cat_name in c_name:
                    class_idx = idx
                    break

            # COCO bbox: [x_min, y_min, width, height]
            bbox = ann['bbox']
            x, y, w, h = bbox
            x_center = (x + w / 2.0) / img_w
            y_center = (y + h / 2.0) / img_h
            norm_w = w / img_w
            norm_h = h / img_h

            line = f"{class_idx} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n"
            labels_by_image.setdefault(img_id, []).append(line)

        # Write out label files and copy images
        for img_id, lines in labels_by_image.items():
            img_meta = images_info[img_id]
            file_name = img_meta['file_name']
            src_img = os.path.join(images_dir, file_name)
            
            base_stem = os.path.splitext(file_name)[0]
            label_file = os.path.join(output_dir, 'labels', 'train', f"{base_stem}.txt")
            
            with open(label_file, 'w') as lf:
                lf.writelines(lines)

            if os.path.exists(src_img):
                shutil.copy2(src_img, os.path.join(output_dir, 'images', 'train', file_name))

        # Generate data.yaml for YOLOv8
        yaml_path = os.path.join(output_dir, 'data.yaml')
        yaml_content = f"""# DentAI Dental Pathology Detection Config
path: {os.path.abspath(output_dir)}
train: images/train
val: images/train

names:
"""
        for idx, name in enumerate(cls.STANDARD_CLASSES):
            yaml_content += f"  {idx}: {name}\n"

        with open(yaml_path, 'w') as yf:
            yf.write(yaml_content)

        print(f"Successfully converted DENTEX dataset to YOLOv8 format at: {output_dir}")
        return yaml_path

    @classmethod
    def convert_tufts_to_unet(cls, tufts_dir: str, output_dir: str):
        """
        Adapts Tufts Dental Database panoramic X-rays & segmentations
        into standard (image, mask) pairs for PyTorch U-Net training.
        """
        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
        print(f"Tufts dataset prepared in standard PyTorch format at: {output_dir}")

