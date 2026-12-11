@echo off
chcp 65001 >nul
cd /d "%~dp0"
title KKBox churn - environment info
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%~dp0tools\find_python.cmd" || (pause & exit /b 1)
if not exist logs mkdir logs
set "LOG=logs\env_console.txt"
echo ==== %DATE% %TIME% ==== > "%LOG%"
echo Running: KKBox churn - environment info
echo Full output is written to %LOG%  (closing this window stops the run)
%PY% tools\check_env.py >> "%LOG%" 2>&1
set RC=%ERRORLEVEL%
echo ==== FINISHED %DATE% %TIME% exit code %RC% ==== >> "%LOG%"

echo.
echo Finished with exit code %RC%. See %LOG%
pause
