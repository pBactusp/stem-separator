@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

echo ==================================================
echo   BassLab - Local AI Music Stem Separator
echo ==================================================
echo.

:: Find a real Python 3.10+ interpreter (skipping the Microsoft Store stub)
set "PY_CMD="

where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
    if !errorlevel!==0 set "PY_CMD=py -3"
)

if not defined PY_CMD (
    where python >nul 2>nul
    if !errorlevel!==0 (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
        if !errorlevel!==0 set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    for %%D in ("%LOCALAPPDATA%\Programs\Python\Python313" "%LOCALAPPDATA%\Programs\Python\Python312" "%LOCALAPPDATA%\Programs\Python\Python311" "%LOCALAPPDATA%\Programs\Python\Python310" "C:\Python313" "C:\Python312" "C:\Python311" "C:\Python310" "%ProgramFiles%\Python313" "%ProgramFiles%\Python312" "%ProgramFiles%\Python311" "%ProgramFiles%\Python310") do (
        if not defined PY_CMD if exist "%%~D\python.exe" (
            "%%~D\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
            if !errorlevel!==0 set "PY_CMD=%%~D\python.exe"
        )
    )
)

if not defined PY_CMD (
    echo ERROR: Python 3.10 or newer was not found on this computer.
    echo Please install Python from https://www.python.org/downloads/
    echo ^(Check "Add python.exe to PATH" during installation.^)
    echo.
    pause
    exit /b 1
)

:: Run first-time setup if needed
if not exist ".venv\Scripts\python.exe" (
    %PY_CMD% setup.py
    if errorlevel 1 (
        echo.
        echo Setup failed. See the message above.
        pause
        exit /b 1
    )
) else (
    ".venv\Scripts\python.exe" setup.py
    if errorlevel 1 (
        echo.
        echo Setup check failed. See the message above.
        pause
        exit /b 1
    )
)

echo.
echo Starting BassLab server... (Close this window or click "Shut Down" in the browser to stop.)
".venv\Scripts\python.exe" app.py %*
if errorlevel 1 (
    echo.
    echo BassLab exited with an error.
    pause
)
