@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title KKBox churn - official-label Feb to Mar benchmark
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%~dp0tools\find_python.cmd" || (pause & exit /b 1)

:menu
cls
echo ============================================================
echo   KKBox churn  -  official-label February to March benchmark
echo ============================================================
echo   Python: %PY%
echo.
echo   0  Environment info
echo   1  Fixture tests    (2 min, synthetic data, checks everything runs)
echo   2  Download data    (Kaggle API, needs your token + accepted rules)
echo   3  Smoke run        (real data, 2%% of customers)
echo   4  Full run         (real data, all customers)
echo   5  Open last report
echo   9  Exit
echo.
set /p CH="Choose: "
if "%CH%"=="0" ( %PY% tools\check_env.py & pause & goto menu )
if "%CH%"=="1" ( %PY% -m pytest -q -p no:cacheprovider tests & pause & goto menu )
if "%CH%"=="2" ( %PY% setup_data.py --download & pause & goto menu )
if "%CH%"=="3" set "CFG=smoke" & goto run
if "%CH%"=="4" set "CFG=full" & goto run
if "%CH%"=="5" goto open
if "%CH%"=="9" exit /b 0
goto menu

:run
%PY% setup_data.py --check || ( echo Data not ready. Choose 2 first. & pause & goto menu )
echo Starting run "%CFG%". Finished stages (extraction, Parquet buckets) are reused on the next run.
%PY% run_all.py --config configs\%CFG%.yaml
if exist "runs\%CFG%\index.html" start "" "runs\%CFG%\index.html"
pause & goto menu

:open
for %%R in (full smoke) do if exist "runs\%%R\index.html" ( start "" "runs\%%R\index.html" & goto menu )
echo No report yet. & pause & goto menu
