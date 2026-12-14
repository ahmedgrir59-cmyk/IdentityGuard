@echo off
setlocal
cd /d "%~dp0"
set "IDENTITYGUARD_LOCAL_DEMO=1"
if defined IDENTITYGUARD_PYTHON (
 set "IG_PYTHON=%IDENTITYGUARD_PYTHON%"
) else (
 set "IG_PYTHON=%~dp0.venv\Scripts\python.exe"
)
if not exist "%IG_PYTHON%" (
 echo Python environment is missing: "%IG_PYTHON%"
 exit /b 1
)
call "%IG_PYTHON%" -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
exit /b %errorlevel%
