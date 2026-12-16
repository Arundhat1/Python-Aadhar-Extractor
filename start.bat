@echo off
setlocal
pushd "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "REQ_FILE=%~dp0requirements.txt"

echo [Document AI] Preparing Local Document AI Backend on 127.0.0.1:8008...

if exist "%VENV_PY%" goto check_deps

echo [Document AI] Virtual environment not found. Searching for Python 3.12...
set "SYS_PY="
where py >nul 2>&1
if errorlevel 1 goto try_plain_python
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.12"
if defined SYS_PY goto create_venv

:try_plain_python
where python >nul 2>&1
if errorlevel 1 goto no_python_found
python -c "import sys; raise SystemExit(0 if sys.version_info.major == 3 and sys.version_info.minor == 12 else 1)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=python"
if defined SYS_PY goto create_venv

:no_python_found
echo ERROR: Python 3.12 is required to initialize .venv, but Python 3.12 was not found.
echo Install Python 3.12 from https://www.python.org/downloads/windows/ and retry.
goto fail

:create_venv
echo [Document AI] Creating virtual environment at "%~dp0.venv"...
%SYS_PY% -m venv "%~dp0.venv"
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment at "%~dp0.venv".
    goto fail
)
echo [Document AI] Installing runtime dependencies from requirements.txt...
"%VENV_PY%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 (
    echo ERROR: Failed to install dependencies from "%REQ_FILE%".
    goto fail
)

:check_deps
"%VENV_PY%" -c "import fastapi, uvicorn, cv2, pytesseract, pypdf, pypdfium2" >nul 2>&1
if not errorlevel 1 goto check_tesseract

echo [Document AI] Installing missing runtime packages from requirements.txt...
"%VENV_PY%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 (
    echo ERROR: Dependency check failed. Run: "%VENV_PY%" -m pip install -r requirements.txt
    goto fail
)

:check_tesseract
set "TESS_FOUND="
if defined TESSERACT_CMD (
    if exist "%TESSERACT_CMD%" set "TESS_FOUND=1"
)
if not defined TESS_FOUND (
    where tesseract >nul 2>&1
    if not errorlevel 1 set "TESS_FOUND=1"
)
if not defined TESS_FOUND (
    if exist "C:\Program Files\Tesseract-OCR\tesseract.exe" set "TESS_FOUND=1"
)
if not defined TESS_FOUND (
    if exist "C:\Program Files (x86)\Tesseract-OCR\tesseract.exe" set "TESS_FOUND=1"
)
if not defined TESS_FOUND (
    echo WARNING: Tesseract OCR executable was not detected on PATH or standard install folders.
    echo          OCR image extraction will fail until Tesseract with eng traineddata is installed.
)

"%VENV_PY%" -m src.server --ensure-token %*
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [Document AI] Backend stopped or failed to start [exit code %EXIT_CODE%].
    goto fail
)

popd
endlocal
exit /b 0

:fail
if "%DOCAI_NO_PAUSE%"=="" pause
popd
endlocal
exit /b 1
