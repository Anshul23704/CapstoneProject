@echo off
REM ============================================================================
REM BACKUP SETUP SCRIPT (Windows)
REM ============================================================================
REM NOTE: This script is provided strictly as a BACKUP convenience wrapper.
REM The recommended primary installation method is creating a Python 3.12 venv
REM and running:
REM   pip install -r requirements.txt          (CPU)
REM   pip install -r requirements-cuda.txt     (NVIDIA CUDA 12.4 GPU)
REM
REM Optional usage:
REM   setup.bat          -> installs requirements.txt
REM   setup.bat cuda     -> installs requirements-cuda.txt
REM ============================================================================

setlocal enabledelayedexpansion
cd /d "%~dp0"

set "REQ_FILE=requirements.txt"
if /I "%~1"=="cuda" set "REQ_FILE=requirements-cuda.txt"
if /I "%~1"=="--cuda" set "REQ_FILE=requirements-cuda.txt"

echo [BACKUP SETUP] Using requirements file: %REQ_FILE%

where uv >nul 2>&1
if !ERRORLEVEL!==0 (
    echo [BACKUP SETUP] Found uv - creating .venv and installing dependencies...
    uv venv .venv --python 3.12
    if errorlevel 1 uv venv .venv
    call .venv\Scripts\activate.bat
    uv pip install -r %REQ_FILE%
) else (
    where py >nul 2>&1
    if !ERRORLEVEL!==0 (
        echo [BACKUP SETUP] Creating .venv with py -3.12...
        py -3.12 -m venv .venv
        if errorlevel 1 python -m venv .venv
    ) else (
        echo [BACKUP SETUP] Creating .venv with python...
        python -m venv .venv
    )
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r %REQ_FILE%
)

if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    exit /b 1
)

where npm >nul 2>&1
if !ERRORLEVEL!==0 (
    if exist frontend (
        echo [BACKUP SETUP] Installing frontend npm dependencies...
        pushd frontend
        call npm install
        popd
    )
) else (
    echo [BACKUP SETUP] Skipping frontend npm install - npm not found.
)

echo [BACKUP SETUP] Verifying configuration...
python config.py
echo [BACKUP SETUP] Done. Activate with: .venv\Scripts\activate.bat
endlocal
