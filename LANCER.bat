@echo off
setlocal
cd /d "%~dp0"
title SmartOCR Studio V2
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" -c "import torch; import streamlit, numpy, pyarrow, cv2, pandas, fitz, plotly, core"
if errorlevel 1 goto missing
 echo SmartOCR Studio V2 - Ouverture de l'application
 echo Si le navigateur ne s'ouvre pas, utiliser http://localhost:8501
 echo Garder cette fenetre ouverte. Ctrl+C pour arreter.
".venv\Scripts\python.exe" -c "import torch; import sys; from streamlit.web import cli; import threading, webbrowser; t=threading.Timer(4, webbrowser.open, args=('http://localhost:8501',)); t.daemon=True; t.start(); sys.argv=['streamlit','run','app.py','--server.headless=true','--server.address=localhost','--server.port=8501','--browser.gatherUsageStats=false']; sys.exit(cli.main())"
pause
exit /b
:missing
 echo Executer INSTALLER.bat avant le premier lancement.
 pause
 exit /b 1
