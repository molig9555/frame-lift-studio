@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "FL_EXE=%ROOT%\FrameLift Studio.exe"
set "FL_ICO=%ROOT%\FrameLift Studio.ico"
if not exist "%FL_EXE%" (
    echo [ERROR] "FrameLift Studio.exe" not found next to this script.
    echo         Please keep this script in the FrameLift Studio folder.
    exit /b 1
)
if not exist "%FL_ICO%" set "FL_ICO=%FL_EXE%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $lnk=Join-Path $d 'FrameLift Studio.lnk'; $s=(New-Object -ComObject WScript.Shell).CreateShortcut($lnk); $s.TargetPath=$env:FL_EXE; $s.WorkingDirectory=$env:ROOT; $s.IconLocation=$env:FL_ICO; $s.Description='FrameLift Studio - Local Video Enhancement Workbench'; $s.Save(); Write-Host ('Created: ' + $lnk)"
if errorlevel 1 (
    echo [ERROR] Failed to create desktop shortcut.
    exit /b 1
)
echo [OK] Desktop shortcut created: FrameLift Studio.lnk
exit /b 0
