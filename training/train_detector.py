import os
import argparse
import sys

def train_yolo_detector(data_yaml: str, epochs: int = 50, batch_size: int = 8, img_size: int = 640):
    """
    Trains or fine-tunes YOLOv8 on dental pathology radiographs (caries, lesions, bone loss, etc.)
    """
    print(f"=== DentAI Pathology Detector Training ===")
    print(f"Configuration: Data YAML={data_yaml}, Epochs={epochs}, Batch={batch_size}, ImgSize={img_size}")
    
    try:
        from ultralytics import YOLO
        print("Ultralytics YOLO installed. Initializing transfer learning from yolov8m.pt...")
        model = YOLO('yolov8m.pt') # Pretrained weights for transfer learning
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            patience=15,
            mosaic=0.5, # Reduced mosaic for dental radiological orientation fidelity
            degrees=5.0, # Slight tilt augmentation
            fliplr=0.0, # Never flip left-to-right horizontally to preserve anatomical quadrant side!
            save=True,
            project='dentai_runs',
            name='dental_pathology_yolo'
        )
        print("Training completed! Check dentai_runs/dental_pathology_yolo/weights/best.pt")
        return results
    except ImportError:
        print("[Notice] Ultralytics package not detected in current environment.")
        print("To run GPU deep-learning training on DENTEX / Tufts:")
        print("   pip install ultralytics torch torchvision")
        print(f"   python training/train_detector.py --data {data_yaml} --epochs {epochs}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train DentAI Dental Pathology YOLOv8 Detector")
    parser.add_argument('--data', type=str, default='dataset/data.yaml', help='Path to dataset data.yaml')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=8, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640, help='Image resolution')
    args = parser.parse_args()

    train_yolo_detector(args.data, args.epochs, args.batch, args.imgsz)

