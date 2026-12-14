@echo off
setlocal
cd /d "%~dp0"
if not defined IDENTITYGUARD_PYTHON set "IDENTITYGUARD_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%IDENTITYGUARD_PYTHON%" exit /b 1
"%IDENTITYGUARD_PYTHON%" -B -m pytest -q tests/test_core.py tests/test_splits.py tests/test_commands_auth.py tests/test_data_isolation.py
exit /b %errorlevel%
