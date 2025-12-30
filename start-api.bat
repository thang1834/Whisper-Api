@echo off
set "VENV_DIR=%~dp0venv"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_DIR%" (
    set "PYTHON=python"
)

"%PYTHON%" api_server.py %*
pause
