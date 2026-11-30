@echo off
REM ==========================================================================
REM  ESPACE - Execution des tests avec couverture
REM  Prerequis : scripts\install_windows.bat --dev
REM  Usage    : scripts\run_tests.bat [options pytest supplementaires]
REM ==========================================================================
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo [ERREUR] Environnement virtuel absent. Lancez d'abord scripts\install_windows.bat --dev
    exit /b 1
)

".venv\Scripts\python.exe" -m pytest --cov=src --cov-report=term-missing %*
endlocal
