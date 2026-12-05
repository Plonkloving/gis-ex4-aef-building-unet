@echo off
REM ============================================================
REM  labelme 5.11.4 + SAM2 launcher
REM  Env: C:\Users\q7894\.conda\envs\labelme-sam
REM  Usage:
REM    start_labelme.bat wuhua
REM    start_labelme.bat yunlong
REM ============================================================

setlocal

set "ENV=C:\Users\q7894\.conda\envs\labelme-sam"
set "ROOT=E:\GIS理论方法作业\EX4\data\esri\2025"

set "DOMAIN=%~1"
if "%DOMAIN%"=="" set "DOMAIN=wuhua"

if /i not "%DOMAIN%"=="wuhua" if /i not "%DOMAIN%"=="yunlong" (
    echo [ERROR] Unknown domain: %DOMAIN%
    echo         Use: wuhua or yunlong
    pause
    exit /b 1
)

set "TARGET=%ROOT%\%DOMAIN%\images"

if not exist "%TARGET%" (
    echo [ERROR] Directory not found:
    echo         %TARGET%
    pause
    exit /b 1
)

if not exist "%ENV%\Scripts\labelme.exe" (
    echo [ERROR] labelme.exe not found:
    echo         %ENV%\Scripts\labelme.exe
    echo         Run: conda env list
    pause
    exit /b 1
)

REM osam downloads SAM weights from GitHub Releases on first use
set "HTTPS_PROXY=http://127.0.0.1:7897"
set "HTTP_PROXY=http://127.0.0.1:7897"

echo ============================================================
echo  labelme 5.11.4 + SAM2 (CUDA)
echo  Domain : %DOMAIN%
echo  Folder : %TARGET%
echo ============================================================
echo.
echo  SAM workflow:
echo    1. In the AI/SAM panel choose model: sam2:latest
echo    2. First load takes ~5s; first click takes ~47s (CUDA warm-up)
echo    3. After that each click returns a mask in ~0.025s
echo    4. Confirm mask, convert to polygon, label = buildings
echo.
echo  Proxy: %HTTPS_PROXY%
echo.

"%ENV%\Scripts\labelme.exe" "%TARGET%" --nodata

if errorlevel 1 (
    echo.
    echo [ERROR] labelme exited with code %errorlevel%
    pause
)

endlocal
