@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0torch_interp\python\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0start_all.py" %*
set "CODE=%ERRORLEVEL%"
exit /b %CODE%
