@echo off
setlocal
cd /d "%~dp0"
set "IDENTITYGUARD_LOCAL_DEMO=1"
if not defined IDENTITYGUARD_PYTHON set "IDENTITYGUARD_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%IDENTITYGUARD_PYTHON%" (
 echo Python environment missing. Run Setup.cmd or set IDENTITYGUARD_PYTHON.
 exit /b 1
)
"%IDENTITYGUARD_PYTHON%" -B -u launch_local.py
exit /b %errorlevel%
