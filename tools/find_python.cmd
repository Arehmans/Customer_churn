@echo off
rem Sets PY to the project venv's python, creating the venv and installing requirements on first use.
set "ROOTDIR=%~dp0.."
if exist "%ROOTDIR%\.venv\Scripts\python.exe" goto found
set "BASEPY="
if exist "C:\Python313\python.exe" set "BASEPY=C:\Python313\python.exe"
if not defined BASEPY ( where py >nul 2>nul && set "BASEPY=py -3" )
if not defined BASEPY ( where python >nul 2>nul && set "BASEPY=python" )
if not defined BASEPY (
  echo Python not found. Install Python 3.10+ from python.org and run again.
  exit /b 1
)
echo Creating virtual environment in .venv ...
%BASEPY% -m venv "%ROOTDIR%\.venv" || exit /b 1
"%ROOTDIR%\.venv\Scripts\python.exe" -m pip install --upgrade pip
"%ROOTDIR%\.venv\Scripts\python.exe" -m pip install -r "%ROOTDIR%\requirements.txt" || exit /b 1
:found
set "PY="%ROOTDIR%\.venv\Scripts\python.exe""
exit /b 0
