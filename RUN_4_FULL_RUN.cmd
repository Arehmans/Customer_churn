@echo off
chcp 65001 >nul
cd /d "%~dp0"
title KKBox churn - full run (all customers)
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%~dp0tools\find_python.cmd" || (pause & exit /b 1)
if not exist logs mkdir logs
set "LOG=logs\full_console.txt"
echo ==== %DATE% %TIME% ==== > "%LOG%"
echo Running: KKBox churn - full run (all customers)
echo Full output is written to %LOG%  (closing this window stops the run)
%PY% run_all.py --config configs\full.yaml >> "%LOG%" 2>&1
set RC=%ERRORLEVEL%
echo ==== FINISHED %DATE% %TIME% exit code %RC% ==== >> "%LOG%"
if exist "runs\full\index.html" start "" "runs\full\index.html"

echo.
echo Finished with exit code %RC%. See %LOG%
pause
