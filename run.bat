@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment not found. Running setup.bat first ...
    call "%~dp0setup.bat"
    if errorlevel 1 exit /b 1
)

if /I "%~1"=="--cli" goto mode_cli
if /I "%~1"=="--test" goto mode_test
if /I "%~1"=="--qa" goto mode_qa

echo ========================================================================
echo  VisionInspect AI - Launching Streamlit Inspection Dashboard
echo  Open in browser: http://localhost:8501
echo ========================================================================
".venv\Scripts\streamlit.exe" run app.py --server.port 8501
exit /b %errorlevel%

:mode_cli
set "CLI_ARGS="
shift
:collect_args
if "%~1"=="" goto run_cli
set "CLI_ARGS=!CLI_ARGS! "%~1""
shift
goto collect_args
:run_cli
echo [VisionInspect AI] Running batch CAD-vs-Physical CLI inspection ...
".venv\Scripts\python.exe" main.py !CLI_ARGS!
exit /b %errorlevel%

:mode_test
echo [VisionInspect AI] Running automated pytest suite ...
".venv\Scripts\pytest.exe" -v
exit /b %errorlevel%

:mode_qa
echo [VisionInspect AI] Running independent QA benchmark and stress tests ...
".venv\Scripts\python.exe" scripts\evaluate_qa.py
exit /b %errorlevel%
