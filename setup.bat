@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================================================
echo  VisionInspect AI - Clean Environment Setup
echo ========================================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH. Please install Python 3.11+ and retry.
    exit /b 1
)

python --version

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
) else (
    echo [1/3] Reusing existing virtual environment in .venv ...
)

echo [2/3] Upgrading pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERROR] Failed to upgrade pip.
    exit /b 1
)

echo [3/3] Installing pinned dependencies from requirements.txt ...
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies from requirements.txt.
    exit /b 1
)

echo.
echo [SUCCESS] Setup complete! Next commands:
echo   - Launch Web Dashboard : run.bat
echo   - Run Batch CLI        : run.bat --cli
echo   - Run Full Test Suite  : run.bat --test
exit /b 0

