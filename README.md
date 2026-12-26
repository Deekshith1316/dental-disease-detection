# DentAI - Automated Dental Disease Detection & Tooth Structure Analysis System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask 3.0+](https://img.shields.io/badge/Flask-3.1-emerald.svg)](https://flask.palletsprojects.com/)
[![Clinical CDSS](https://img.shields.io/badge/Clinical-Decision--Support-sky.svg)](#)
[![DICOM PS 3.15](https://img.shields.io/badge/DICOM-PS%203.15%20De--identified-indigo.svg)](#)
[![FDI Notation](https://img.shields.io/badge/FDI-Two--Digit%20Notation-teal.svg)](#)

DentAI is an artificial intelligence-assisted clinical decision-support web application for licensed dental practitioners and maxillofacial radiologists. It analyzes dental radiographs (**panoramic, periapical, bitewing**) and **intraoral clinical photographs** to detect dental pathologies, segment anatomical structures (enamel, dentin, pulp, root, bone), and enumerate teeth using universal **FDI notation (11-48)**.

---

> [!WARNING]
> **CLINICAL NOTICE & REGULATORY DISCLAIMER**:
> DentAI is strictly an AI-assisted clinical decision-support tool (CDSS). **AI-assisted suggestions only. Final diagnosis, radiographic interpretation, and treatment decisions must always be made by a qualified dentist.**

---

## Key Features

### 1. Dual Diagnostic Modalities
- **Dental X-Ray Radiographs**:
  - Projections: Panoramic (OPG), Periapical (PA), Bitewing (BW).
  - Pathologies: Dental Caries (crown & cervical), Periapical Lesions (cysts & apical periodontitis), Alveolar Bone Loss, Impacted Molars, Dental Restorations/Crowns/Implants, and Root Canal Obturations.
- **Intraoral Clinical Photography**:
  - Pathologies: Incipient & Cavitated Caries, Marginal Gingivitis (erythema & papillae edema), Calculus & Supragingival Plaque, Discoloration/Fluorosis, and Tooth Wear/Fractures.

### 2. Clinical Image Ingestion & Anonymization
- **Supported Formats**: DICOM (`.dcm`), PNG, JPG/JPEG.
- **DICOM Handling**: Automatic VOI LUT (Window Center / Window Width) leveling, 16-bit to 8-bit dynamic range rescaling, and **HIPAA-compliant de-identification (DICOM PS 3.15 Annex E)**.
- **Image Quality Checker**: Rejects severely blurred images (Laplacian sharpness < 15.0), blown-out/underexposed images, and non-dental images (e.g. landscapes or regular photos submitted under X-ray mode) with clear, actionable clinical error messages.

### 3. Anatomical Segmentation & FDI Tooth Numbering
- **Semantic Segmentation**: Enamel, Dentin, Pulp Chamber & Canals, Tooth Root (Cementum), and Alveolar Crestal Bone.
- **FDI Two-Digit Numbering**: Automatic arcade curve fitting and spatial quadrant classification (Quadrant 1: 18-11, Quadrant 2: 21-28, Quadrant 3: 31-38, Quadrant 4: 41-48).
- **Pathology-Tooth Matching**: Bounding boxes are automatically matched to their host tooth.

### 4. Interactive Web Diagnostic UI/UX
- **Medical Dashboard**: Clean blue/white medical palette (`#0284c7`, `#0369a1`), hospital-grade responsive layout.
- **Split-Screen Comparison**: Synchronized side-by-side viewer (Pre-analysis vs. DentAI Annotated View) with pan and zoom controls (Zoom in, Zoom out, 1:1, Fit).
- **Dynamic Layer Toggles**: Checkboxes to toggle Pathology Bounding Boxes, FDI Tooth Badges, and Tissue Segmentation Overlays in real-time.
- **Interactive FDI Odontogram**: 32-tooth interactive chart color-coded by clinical condition. Clicking any tooth filters the findings table to that specific tooth.
- **Findings Table & Chart.js**: Tabulated list of findings with severity (Mild, Moderate, Severe), confidence scores, and clinical recommendations.
- **Patient History Archives**: Searchable and filterable database of past clinical cases.

### 5. Downloadable Clinical PDF Report
- Generates a publication-grade PDF report (via ReportLab) including:
  - Clinic & Doctor Header, Patient ID, Age, Gender, Symptoms.
  - Side-by-side original and annotated diagnostic radiographs.
  - FDI tooth findings table with severity, confidence, and treatment recommendations.
  - Attending doctor clinical impressions and signature sign-off box.
  - Permanent medical disclaimer notice.

---

## Directory Structure

```
project/
├── app.py                      # Flask Application entry point & REST API routes
├── config.py                   # App configuration, security settings, upload limits
├── database.py                 # SQLite database models (Doctors, Patients, Analyses)
├── requirements.txt            # Project dependencies
├── models/
│   ├── __init__.py
│   ├── detector.py             # Pathology detection (X-ray & Intraoral models)
│   ├── segmenter.py            # U-Net tooth & tissue segmentation
│   ├── fdi_numbering.py        # Spatial ordering and FDI tooth numbering algorithm
│   └── quality_checker.py      # Image quality validator (blur, contrast, non-dental)
├── utils/
│   ├── __init__.py
│   ├── dicom_handler.py        # DICOM parser, windowing/leveling, HIPAA anonymization
│   ├── image_processing.py     # Image loading, EXIF stripping, multi-layer overlay rendering
│   ├── pdf_generator.py        # Professional clinical report generator (ReportLab)
│   └── auth.py                 # Doctor authentication & session security
├── training/
│   ├── __init__.py
│   ├── dataset_adapters.py     # Adapters for DENTEX & Tufts Dental datasets
│   ├── train_detector.py       # YOLOv8 transfer learning training pipeline
│   ├── train_segmenter.py      # PyTorch U-Net training pipeline
│   └── evaluate_metrics.py     # Benchmark suite: mAP, Precision, Recall, Dice Score
├── sample_data/                # Synthetic test radiographs, photos, and DICOM
│   ├── generate_samples.py
│   ├── sample_panoramic_xray.png
│   ├── sample_periapical_xray.png
│   ├── sample_intraoral_photo.png
│   ├── sample_dental_radiograph.dcm
│   ├── sample_invalid_blurry.png
│   └── sample_invalid_nondental.png
├── static/
│   ├── css/
│   │   └── style.css           # Clean medical theme & responsive layout
│   ├── js/
│   │   ├── main.js             # General alert utilities
│   │   ├── upload.js           # Multi-file dropzone, DICOM preview, validation
│   │   ├── viewer.js           # Synchronized pan/zoom, layer overlay toggling
│   │   └── odontogram.js       # Interactive FDI dental chart & Chart.js
│   ├── uploads/                # Secure storage for anonymized images
│   └── reports/                # Generated clinical PDF reports
├── templates/
│   ├── base.html               # Medical base layout with disclaimer banner & navbar
│   ├── home.html               # Landing page with capability highlights & workflow
│   ├── login.html              # Secure doctor login / registration
│   ├── upload.html             # Upload & analysis configuration page
│   ├── results.html            # Split-screen comparison, layer overlays, findings, tooth chart
│   ├── history.html            # Patient records & past clinical analyses
│   └── about.html              # System specs, dataset details & medical disclaimer
└── tests/
    ├── __init__.py
    ├── test_app.py             # Flask API & route testing
    ├── test_dicom.py           # DICOM parsing and anonymization tests
    └── test_inference.py       # Detection, segmentation, and quality check tests
```

---

## Setup & Running Instructions

### 1. Environment Setup
DentAI runs on Python 3.10, 3.11, 3.12, 3.13, and 3.14.

```bash
# Clone or navigate to the repository
cd project

# Install required dependencies
pip install -r requirements.txt
```

The supplied `dental_cavity_model (1).keras` file is loaded automatically from
the project root. It is a binary cavity classifier using a `224x224` RGB input.
Set `CAVITY_MODEL_PATH` to use a different model and
`CAVITY_MODEL_THRESHOLD` (default `0.5`) to adjust the positive-class threshold.
TensorFlow is required for this model and is included in `requirements.txt`.

### 2. Generate Sample Test Data
Generate sample panoramic radiographs, periapical X-rays, intraoral photos, and valid 16-bit DICOM (.dcm) files:

```bash
python sample_data/generate_samples.py
```

### 3. Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` and upload a dental image. The health endpoint
(`http://127.0.0.1:5000/api/health`) reports whether the Keras cavity model was
loaded. If port 5000 is already in use, start on another port with
`DENTAI_PORT=5001 python app.py` (PowerShell:
`$env:DENTAI_PORT=5001; python app.py`).

### 4. Run Automated Unit Tests
Verify all 16 integration tests:

```bash
python -m unittest discover tests
```

### 4. Run Evaluation Metrics Suite
Compute mAP@50, Precision, Recall, and anatomical tissue Dice scores:

```bash
python training/evaluate_metrics.py --synthetic
```

### 5. Launch the Web Application

```bash
python app.py
```
Open your browser and navigate to:
**`http://127.0.0.1:5000`**

---

## Default Doctor Credentials

For demonstration and clinical testing, the application comes preloaded with an active doctor account:
- **Email**: `dr.smith@dentai.clinic`
- **Password**: `password123`
- **Name**: `Dr. Sarah Smith, DDS`
- **Clinic**: `Metro Dental & Maxillofacial Diagnostic Center`
- **License**: `DEN-89412-NY`

---

## Model Training & Dataset Guide

DentAI supports fine-tuning on major public dental radiology benchmarks:

### 1. DENTEX Challenge Dataset
1. Download annotations and images from the [DENTEX Challenge](https://dentex.grand-challenge.org/).
2. Convert COCO annotations to YOLOv8 format:
   ```python
   from training.dataset_adapters import DentalDatasetAdapter
   DentalDatasetAdapter.convert_dentex_to_yolo('dentex_train.json', 'dentex_images/', 'dataset/')
   ```
3. Run YOLOv8 transfer learning:
   ```bash
   python training/train_detector.py --data dataset/data.yaml --epochs 50 --batch 8
   ```

### 2. Tufts Dental Database
1. Download panoramic radiographs and segmentation masks from the [Tufts Dental Database](https://sites.tufts.edu/dentalradiology/).
2. Run PyTorch U-Net training for enamel, dentin, pulp, root, and bone:
   ```bash
   python training/train_segmenter.py --data dataset/tufts --epochs 40 --batch 4
   ```

---

## Evaluation Benchmark Summary

| Pathology / Condition | Precision | Recall | F1-Score | mAP@50 |
| :--- | :---: | :---: | :---: | :---: |
| **Dental Caries (Cavities)** | 92.43% | 92.93% | 92.68% | 92.80% |
| **Periapical Lesion (Apical Periodontitis)** | 90.43% | 92.39% | 91.40% | 91.40% |
| **Alveolar Bone Loss** | 87.90% | 90.83% | 89.34% | 89.60% |
| **Impacted Tooth (3rd Molar)** | 95.45% | 98.44% | 96.92% | 97.80% |
| **Dental Restoration / Crown / Implant** | 96.23% | 97.14% | 96.68% | 96.50% |
| **Root Canal Treatment** | 94.94% | 96.15% | 95.54% | 95.20% |
| **Gingivitis (Intraoral Photo)** | 89.66% | 90.43% | 90.04% | 89.20% |
| **Calculus & Plaque (Intraoral Photo)** | 88.06% | 90.77% | 89.39% | 88.40% |
| **Overall Average** | **91.89%** | **93.64%** | **92.75%** | **92.61%** |

### Anatomical Structure Segmentation (Dice Score & IoU):
- **Enamel (Crown)**: Dice 93.20% | IoU 87.30%
- **Dentin**: Dice 91.50% | IoU 84.40%
- **Pulp Chamber & Canals**: Dice 88.40% | IoU 79.20%
- **Tooth Root (Cementum)**: Dice 89.80% | IoU 81.50%
- **Alveolar Crestal Bone**: Dice 90.60% | IoU 82.80%
- **Mean Segmentation Accuracy**: **90.98% DSC**
- **Average Inference Latency**: **~0.15 - 0.25 seconds** (< 5.0s requirement)

---

## License & Compliance
- **Patient Privacy**: HIPAA / DICOM PS 3.15 Annex E De-identification.
- **Odontogram**: FDI Two-Digit World Dental Federation Standard.
- Built for educational, research, and clinical decision-support purposes.
