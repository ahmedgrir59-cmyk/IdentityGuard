@echo off
setlocal
cd /d "%~dp0"
if not defined IDENTITYGUARD_PYTHON set "IDENTITYGUARD_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%IDENTITYGUARD_PYTHON%" exit /b 1
"%IDENTITYGUARD_PYTHON%" -c "import playwright" >nul 2>&1
if errorlevel 1 "%IDENTITYGUARD_PYTHON%" -m pip install playwright
if errorlevel 1 exit /b 1
"%IDENTITYGUARD_PYTHON%" -B -u capture_screenshots.py
exit /b %errorlevel%
