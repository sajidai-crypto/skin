@echo off
REM ==========================================================================
REM  ESPACE - Lancement de l'application (http://localhost:8501)
REM ==========================================================================
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo [ERREUR] Environnement virtuel absent. Lancez d'abord scripts\install_windows.bat
    exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run app.py %*
endlocal
