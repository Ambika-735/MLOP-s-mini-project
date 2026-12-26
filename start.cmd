@echo off
setlocal EnableExtensions
cd /d "%~dp0"

title SecureDocVerify - Local Startup

echo ========================================================
echo   SecureDocVerify - Local Setup ^& Launcher
echo ========================================================
echo.

REM Parse optional flags: --reinstall, --train, --no-train, --no-browser
set "FORCE_REINSTALL=0"
set "TRAIN_MODE=ask"
set "OPEN_BROWSER=1"
for %%A in (%*) do (
    if /I "%%~A"=="--reinstall" set "FORCE_REINSTALL=1"
    if /I "%%~A"=="--train" set "TRAIN_MODE=yes"
    if /I "%%~A"=="--no-train" set "TRAIN_MODE=no"
    if /I "%%~A"=="--no-browser" set "OPEN_BROWSER=0"
)

REM 1. Verify Python is available
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    echo         Please install Python 3.11+ and check "Add Python to PATH".
    goto :fail
)

for /f "delims=" %%V in ('python --version 2^>^&1') do echo [INFO] Found %%V

REM 2. Create virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [1/5] Creating virtual environment ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        goto :fail
    )
) else (
    echo [1/5] Virtual environment ^(.venv^) already exists.
)

set "PY=.venv\Scripts\python.exe"

REM 3. Install dependencies once (or with --reinstall)
if "%FORCE_REINSTALL%"=="1" if exist ".venv\.deps_installed" del /f /q ".venv\.deps_installed"
if not exist ".venv\.deps_installed" (
    echo.
    echo [2/5] Installing Python dependencies ^(CPU-only PyTorch^)...
    "%PY%" -m pip install --upgrade pip
    if errorlevel 1 goto :fail
    "%PY%" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        goto :fail
    )
    echo installed> ".venv\.deps_installed"
) else (
    echo [2/5] Dependencies already installed ^(use "start.cmd --reinstall" to reinstall^).
)

REM 4. Create .env with strong local secrets if missing
if not exist ".env" (
    echo.
    echo [3/5] Creating local .env from .env.example...
    set "USER_ADMIN_PW="
    set /p "USER_ADMIN_PW=      Enter local admin password (press Enter to auto-generate): "
    "%PY%" -c "import os, pathlib, secrets; p=pathlib.Path('.env.example').read_text(encoding='utf-8'); pw=os.environ.get('USER_ADMIN_PW','').strip() or secrets.token_urlsafe(12); p=p.replace('replace-with-random-64-hex-string', secrets.token_hex(32)).replace('replace-with-strong-rsa-key-passphrase', secrets.token_urlsafe(24)).replace('replace-with-strong-admin-password', pw); pathlib.Path('.env').write_text(p, encoding='utf-8'); print('      Admin username: admin'); print('      Admin password: ' + pw); print('      (Saved in .env - keep this file private.)')"
    if errorlevel 1 (
        echo [ERROR] Failed to create .env file.
        goto :fail
    )
    set "USER_ADMIN_PW="
) else (
    echo [3/5] .env file already exists.
)

REM 5. Optionally generate dataset, run EDA, and train CNN checkpoint
if exist "models\tamper_cnn.pt" (
    echo [4/5] Trained CNN model found ^(models\tamper_cnn.pt^).
    goto :after_train
)
if /I "%TRAIN_MODE%"=="yes" goto :do_train
if /I "%TRAIN_MODE%"=="no" goto :skip_train

echo.
echo [4/5] Trained CNN checkpoint ^(models\tamper_cnn.pt^) not found.
echo       Crypto verification works without it; training enables AI visual screening.
choice /C YN /N /M "      Generate dataset, run EDA, and train CNN now (~3 min)? [Y/N]: "
if errorlevel 2 goto :skip_train

:do_train
echo.
echo [4/5] Generating synthetic dataset ^(1,200 images^)...
"%PY%" -m ml.generate_dataset --total 1200 --seed 42
if errorlevel 1 goto :fail
echo       Running EDA...
"%PY%" -m ml.eda
if errorlevel 1 goto :fail
echo       Training CNN models with MLflow tracking...
"%PY%" -m ml.train --epochs 6
if errorlevel 1 goto :fail
goto :after_train

:skip_train
echo [4/5] Skipping CNN training ^(run "start.cmd --train" anytime to train^).

:after_train

REM 6. Seed sample certificates on first run
if not exist "instance\registry.db" (
    echo.
    echo [5/5] Initializing database, RSA keys, and sample certificates...
    "%PY%" seed_data.py
    if errorlevel 1 (
        echo [ERROR] Failed to seed sample certificates.
        goto :fail
    )
) else (
    if not exist "sample_certificates\CERT-2024-001.pdf" (
        echo [5/5] Generating sample certificate PDFs...
        "%PY%" seed_data.py
        if errorlevel 1 goto :fail
    ) else (
        echo [5/5] Database and sample certificates already initialized.
    )
)

echo.
echo ========================================================
echo   Starting SecureDocVerify server...
echo   App URL:     http://127.0.0.1:5000
echo   Health URL:  http://127.0.0.1:5000/health
echo   Samples:     sample_certificates\
echo   Admin Login: see ADMIN_USERNAME / ADMIN_PASSWORD in .env
echo   Press Ctrl+C to stop the server.
echo ========================================================
echo.

if "%OPEN_BROWSER%"=="1" (
    start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:5000"
)

"%PY%" app.py
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo [FAILED] Startup stopped due to an error above.
pause
exit /b 1
