@echo off
cd /d "%~dp0"
echo Starting NLP Intelligence System...

if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app.py
) else if exist "..\.venv\Scripts\streamlit.exe" (
    "..\.venv\Scripts\streamlit.exe" run app.py
) else (
    where streamlit >nul 2>nul
    if %errorlevel%==0 (
        streamlit run app.py
    ) else (
        echo [!] Streamlit not found. Creating .venv and installing requirements...
        python -m venv .venv
        call .venv\Scripts\activate.bat
        pip install -r requirements.txt
        streamlit run app.py
    )
)
pause
