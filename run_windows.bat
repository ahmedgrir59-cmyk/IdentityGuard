@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo First create your virtual environment and install requirements.
    echo py -3.11 -m venv .venv
    echo .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)
.venv\Scripts\python -m streamlit run app.py
pause
