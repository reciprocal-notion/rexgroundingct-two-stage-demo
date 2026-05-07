@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

echo ============================================================
echo   Two-Stage Pipeline Data Preparation Script
echo   CT Images, STU-Net Weights, VoxTell Weights
echo ============================================================
echo.

set "PROJECT_DIR=%~dp0.."
cd /d "%PROJECT_DIR%"

echo [Step 1/5] Creating data directory structure...
echo ------------------------------------------------

if not exist "data" mkdir data
if not exist "data\rexgroundingct_stage1_subset" mkdir data\rexgroundingct_stage1_subset
if not exist "data\rexgroundingct_2d_repo" mkdir data\rexgroundingct_2d_repo

echo.
echo [Step 2/5] Building manifest file...
echo ------------------------------------------------
python scripts\build_subset_manifest.py ^
    --output data\rexgroundingct_stage1_subset\manifest_stage1_subset_50images.jsonl ^
    --limit 50

if errorlevel 1 (
    echo [ERROR] Manifest building failed
    pause
    exit /b 1
)

echo.
echo [Step 3/5] Downloading CT images (50 images)...
echo ------------------------------------------------
echo Note: This may take 10-30 minutes depending on network speed
echo.

python scripts\download_stage1_subset_images.py ^
    --manifest data\rexgroundingct_stage1_subset\manifest_stage1_subset_50images.jsonl ^
    --output-root data\rexgroundingct_2d_repo ^
    --retries 4 ^
    --skip-existing

if errorlevel 1 (
    echo [ERROR] CT image download failed
    pause
    exit /b 1
)

echo.
echo [Step 4/5] Downloading STU-Net-S model weights...
echo ------------------------------------------------
python scripts\download_stunet_weights.py ^
    --variant STU-Net-S ^
    --dataset TotalSegmentator ^
    --ckpt-dir data\medim_ckpt

if errorlevel 1 (
    echo [ERROR] STU-Net weights download failed
    pause
    exit /b 1
)

echo.
echo [Step 5/5] Checking VoxTell weights...
echo ------------------------------------------------
if exist "third_party\voxtell_pkg\voxtell_wheel" (
    echo VoxTell weights already exist, skipping
) else (
    echo Downloading VoxTell weights...
    python scripts\download_voxtell_checkpoint.py
    if errorlevel 1 (
        echo [WARNING] VoxTell weights may need manual download
    )
)

echo.
echo ============================================================
echo   Data Preparation Complete!
echo ============================================================
echo.
echo Verifying directory structure...
echo.

set CT_COUNT=0
if exist "data\rexgroundingct_2d_repo" (
    for /f %%i in ('dir /b /a-d "data\rexgroundingct_2d_repo\*.nii.gz" 2^>nul ^| find /c /v ""') do set CT_COUNT=%%i
    echo   CT image directory: OK (!CT_COUNT! files)
) else (
    echo   CT image directory: NOT FOUND
)

if exist "data\medim_ckpt" (
    echo   STU-Net weights directory: OK
) else (
    echo   STU-Net weights directory: NOT FOUND
)

if exist "third_party\voxtell_pkg\voxtell_wheel" (
    echo   VoxTell weights directory: OK
) else (
    echo   VoxTell weights directory: NOT FOUND
)

echo.
if !CT_COUNT! GTR 0 (
    echo Next step - Run tests:
    echo   python interfaces\test_interface.py --test all
) else (
    echo CT images not downloaded yet.
    echo Please run this script again or check network connection.
)

echo.
pause