@echo off
TITLE Personalized News Aggregator Launcher
COLOR 0A

echo ========================================================
echo   Starting Personalized News Aggregator...
echo ========================================================

:: Navigate to the folder where this batch script lives
cd /d "%~dp0"

:: Check if the virtual environment exists
if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment 'venv' not found!
    echo Please make sure you created 'venv' in this folder.
    pause
    exit /b
)

:: Activate virtual environment and launch Streamlit
echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Launching Streamlit Dashboard...
streamlit run app.py

pause