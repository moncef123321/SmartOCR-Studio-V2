@echo off
setlocal
cd /d "%~dp0"
title SmartOCR Studio V2 - Installation
 echo =====================================================
 echo SmartOCR Studio V2 - Installation Windows (CPU)
 echo Internet requis. Python 3.12 64 bits recommande.
 echo =====================================================
if not exist "app.py" goto badfolder
where py >nul 2>&1
if errorlevel 1 goto nopython
py -3.12 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto nopython
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto fail
)
set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto wrongvenv
 echo [1/5] Bibliotheques principales et moteurs EasyOCR / TrOCR...
"%PY%" -m pip install -c constraints-windows.txt -r requirements-ai.txt pyarrow==20.0.0
if errorlevel 1 goto fail
 echo [2/5] PaddlePaddle CPU...
"%PY%" -m pip install -c constraints-windows.txt paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
if errorlevel 1 goto fail
 echo [3/5] PaddleOCR et extraction de tableaux...
"%PY%" -m pip install -c constraints-windows.txt -r requirements-paddle.txt
if errorlevel 1 goto fail
 echo [4/5] Verification des bibliotheques...
"%PY%" -m pip check
if errorlevel 1 goto fail
"%PY%" -c "import streamlit, numpy, pyarrow, cv2, pandas, fitz, plotly, core; print('Base OK:',numpy.__version__,pyarrow.__version__)"
if errorlevel 1 goto fail
"%PY%" -c "import easyocr; print('EasyOCR OK')"
if errorlevel 1 goto fail
"%PY%" -c "import torch; import paddle; from paddleocr import PaddleOCR, PPStructureV3; print('PaddleOCR OK:',paddle.__version__)"
if errorlevel 1 goto fail
"%PY%" -c "from transformers import TrOCRProcessor, VisionEncoderDecoderModel, AutoTokenizer, AutoModelForSeq2SeqLM; print('TrOCR / correction : imports OK')"
if errorlevel 1 goto fail
"%PY%" -m unittest discover -s tests
if errorlevel 1 goto fail
 echo [5/5] Verification de Tesseract...
"%PY%" -c "import core,pytesseract; print(pytesseract.get_tesseract_version()); print('Langues:',pytesseract.get_languages(config=''))"
if errorlevel 1 (
 echo ATTENTION : Tesseract OCR est absent ou introuvable.
 echo Installer Tesseract pour Windows selon README.md.
 echo Les autres moteurs et le Dashboard restent accessibles.
)
 echo.
 echo Installation Python terminee. Double-cliquer sur LANCER.bat.
 echo Les modeles IA seront telecharges lors de leur premiere utilisation.
 echo Les imports sont verifies, pas la reconnaissance de tous les modeles.
 pause
 exit /b 0
:nopython
 echo Python 3.12 64 bits est requis. Installer depuis https://www.python.org/downloads/windows/
 echo Cocher Add Python to PATH et installer le lanceur py.
 pause
 exit /b 1
:wrongvenv
 echo Le .venv existant ne contient pas Python 3.12 64 bits.
 echo Renommer .venv en .venv_ancien puis relancer INSTALLER.bat.
 pause
 exit /b 1
:badfolder
 echo Extraire tout le ZIP avant de lancer ce fichier.
 pause
 exit /b 1
:fail
 echo.
 echo Installation interrompue : voir le message d'erreur ci-dessus.
 echo Ne pas supprimer les fichiers du projet. Relancer apres correction.
 pause
 exit /b 1
