<h1 align="center">SmartOCR Studio V2</h1>

<h3 align="center">
AI-Powered Optical Character Recognition & Computer Vision Platform
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?style=for-the-badge&logo=opencv"/>
  <img src="https://img.shields.io/badge/MATLAB-R2018a-0076A8?style=for-the-badge"/>
</p>

## Project Overview

SmartOCR Studio V2 is an intelligent document recognition
platform designed to extract, process, analyze, and evaluate
text from images using computer vision and artificial
intelligence.

The project combines image preprocessing, multiple OCR
engines, document analysis, and performance evaluation
through an interactive Streamlit application.

Developed as a collaborative engineering project at SUPMTI Rabat.

## Key Features

- Multi-engine OCR recognition
- Image preprocessing and enhancement
- Handwritten text recognition
- Multilingual text recognition
- Table extraction
- Intelligent text correction
- OCR engine comparison
- Interactive performance dashboard
- MATLAB-based OCR demonstration

## Technologies

| Category | Technologies |
|---|---|
| Programming | Python, MATLAB |
| Computer Vision | OpenCV, Pillow |
| OCR Engines | Tesseract, EasyOCR, PaddleOCR |
| Artificial Intelligence | TrOCR, FLAN-T5, PP-StructureV3 |
| Data Analysis | Pandas, NumPy |
| Visualization | Streamlit, Plotly |
| Testing | Unit tests, OCR benchmarks |
## Application Screenshots

### Home Interface
![Home](screenshots/home.png)

### Image Preprocessing
![Preprocessing](screenshots/preprocessing.png)

### OCR Engine Comparison
![OCR Comparison](screenshots/ocr-comparison.png)

### Table Extraction & CSV Export
![Table Extraction](screenshots/table-extraction.png)

### Intelligent Text Correction
![Text Correction](screenshots/text-correction.png)

### OCR Performance Dashboard
![Performance Dashboard](screenshots/dashboard-performance.png)

### Processing Time & Error Analysis
![Error Analysis](screenshots/dashboard-errors.png)
## System Architecture

```mermaid
flowchart TD
    A[Input Document] --> B[Image Preprocessing]
    B --> C[OCR Engines]
    C --> D[Text Extraction]
    D --> E[Text Correction]
    D --> F[Performance Evaluation]
    E --> G[Recognition Results]
    F --> H[Interactive Dashboard]
```

## Performance Evaluation

The platform evaluates OCR performance using established
metrics:

- Character Error Rate (CER)
- Word Error Rate (WER)
- Precision
- Recall
- F1-Score
- Intersection over Union (IoU)
- Processing time

### Experimental Resources

| Resource | Description |
|---|---|
| Synthetic dataset | 25 annotated images |
| Additional test set | 6 documents used in historical experiments |
| Historical experiments | 536 OCR benchmark records |
| Automated testing | 5 successful core unit tests |

Historical benchmark results are available in `results/`.

The original experiments involved FUNSD, ICDAR, IAM,
and an additional test dataset.

These results should not be interpreted as guaranteed
performance on all types of documents.

## Repository Structure

```text
SmartOCR-Studio-V2/
│
├── app.py
├── core.py
├── engines.py
├── benchmark.py
├── generate_dataset.py
├── prepare_datasets.py
├── demo_ocr_R2018a.m
│
├── dataset/
├── external/
├── results/
├── tests/
├── matlab/
├── docs/
├── .streamlit/
│
├── requirements.txt
├── requirements-ai.txt
├── requirements-paddle.txt
├── constraints-windows.txt
├── INSTALLER.bat
├── LANCER.bat
└── README.md
```

## Installation

### Prerequisites

- Windows
- Python 3.12 (64-bit)
- Tesseract OCR
- Internet connection for installation and model downloads

### Quick Start

Clone the repository:

```powershell
git clone https://github.com/moncef123321/SmartOCR-Studio-V2.git
cd SmartOCR-Studio-V2
```

Install the required software:

- [Python](https://www.python.org/downloads/windows/)
- [Tesseract OCR](https://tesseract-ocr.github.io/tessdoc/Installation.html)

Install the English, French, and Arabic language packs
for Tesseract.

If Tesseract is not detected automatically, define
`TESSERACT_CMD` with the full executable path.

Run:

```powershell
.\INSTALLER.bat
```

Launch the application:

```powershell
.\LANCER.bat
```

Open the following address in your browser:

http://localhost:8501

Keep the terminal open while using the application.

### Compatibility

The Windows dependency constraints include:

- NumPy 1.26.4
- PyArrow 20.0.0
- PaddlePaddle 3.2.0
- OpenCV below 4.12

Do not upgrade NumPy independently of the other
dependencies.

If the virtual environment was created using a different
Python version, rename it before running the installer again.

AI model weights are downloaded during their first use.
Full offline operation requires the necessary models to be
downloaded in advance.

## Application Demonstration

1. Open the image preprocessing interface.
2. Select the synthetic image `dataset/doc3_4.png`.
3. Apply complete preprocessing with scale 1 and CLAHE disabled.
4. Open the OCR comparison interface.
5. Select English and Tesseract.
6. Use PSM 6 and compare Original and Complete modes.
7. Load the reference text from `dataset/ref3.txt`.
8. Analyze recognition results and performance metrics.
9. Explore historical benchmark results in the Dashboard.

## Running Benchmarks

Run a local Tesseract benchmark:

```powershell
.\.venv\Scripts\python.exe benchmark.py --engines Tesseract --limit 1 --output results/test_local.csv
```

If the additional test dataset is available and authorized
for use:

```powershell
.\.venv\Scripts\python.exe benchmark.py --manifest dataset/personal/manifest.csv --engines Tesseract EasyOCR PaddleOCR --modes Original Complet --output results/personal_local.csv
```

The official FUNSD, ICDAR, and IAM datasets are not
redistributed with this repository.

To reproduce experiments, obtain the official datasets
under their respective access conditions and use
`prepare_datasets.py`.

Exact reproduction of the original official dataset
subsets requires additional verification because their
original sample identifiers were not preserved.

## MATLAB Demonstration

The project includes a standalone MATLAB R2018a
demonstration requiring:

- Image Processing Toolbox
- Computer Vision Toolbox

Open MATLAB in the project directory and execute:

```matlab
demo_ocr_R2018a
```

Select `dataset/doc3_4.png` and enter `-9` for
the manual rotation angle.

The optional `matlab/ocr_file.m` integration requires
a newer MATLAB version supporting `detectTextCRAFT`.

## Testing & Validation

During project assembly:

- Five core unit tests passed.
- The 536 historical benchmark records were checked.
- A supplementary Tesseract test on `doc0_0.png`
  returned CER and WER values of zero in both Original
  and Complete modes.

This supplementary result applies only to the tested image.

Complete installation on a clean Windows environment,
all optional AI engines, and MATLAB integration were
not fully retested during assembly.

TrOCR is intended for single-line English recognition
rather than full-page recognition.

## Authors

- **Moncef El Madi**
- **Ayoub Benyane**

**Academic Supervisor:** Omari Mounir

**Institution:** SUPMTI Rabat

**Academic Year:** 2026–2027

**Specialization:** Data Science & IoT Engineering

---

<p align="center">
Computer Vision • Artificial Intelligence • Data Science • OCR
</p>
