@echo off
REM ==========================================================================
REM  ESPACE - Installation de l'environnement (Windows 10/11)
REM  Usage :  scripts\install_windows.bat          (dependances d'execution)
REM           scripts\install_windows.bat --dev    (+ outils de test/dev)
REM ==========================================================================
setlocal
cd /d "%~dp0.."

where py >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] Le lanceur "py" est introuvable.
    echo          Installez Python 3.11 depuis https://www.python.org/downloads/windows/
    echo          en cochant "Add python.exe to PATH" et "py launcher".
    exit /b 1
)

py -3.11 --version >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] Python 3.11 est introuvable. Versions detectees :
    py -0
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creation de l'environnement virtuel .venv avec Python 3.11 ...
    py -3.11 -m venv .venv
    if errorlevel 1 exit /b 1
) else (
    echo [1/3] Environnement virtuel .venv deja present.
)

echo [2/3] Mise a jour de pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1

echo [3/3] Installation des dependances ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

if /i "%~1"=="--dev" (
    echo [+] Installation des outils de developpement ...
    ".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt
    if errorlevel 1 exit /b 1
)

echo.
echo Installation terminee. Lancez l'application avec : scripts\run_app.bat
endlocal
