@echo off
setlocal
cd /d "%~dp0"
if defined IDENTITYGUARD_PYTHON goto existing
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 exit /b 1
set "IDENTITYGUARD_PYTHON=%~dp0.venv\Scripts\python.exe"
:existing
if not exist "%IDENTITYGUARD_PYTHON%" exit /b 1
"%IDENTITYGUARD_PYTHON%" -m pip install -r requirements.txt pytest
exit /b %errorlevel%
