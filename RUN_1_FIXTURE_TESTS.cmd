@echo off
chcp 65001 >nul
cd /d "%~dp0"
title KKBox churn - fixture tests
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
call "%~dp0tools\find_python.cmd" || (pause & exit /b 1)
if not exist logs mkdir logs
set "LOG=logs\fixture_tests_console.txt"
echo ==== %DATE% %TIME% ==== > "%LOG%"
echo Running: KKBox churn - fixture tests
echo Full output is written to %LOG%  (closing this window stops the run)
%PY% -m pytest -q -p no:cacheprovider tests >> "%LOG%" 2>&1
set RC=%ERRORLEVEL%
echo ==== FINISHED %DATE% %TIME% exit code %RC% ==== >> "%LOG%"

echo.
echo Finished with exit code %RC%. See %LOG%
pause
