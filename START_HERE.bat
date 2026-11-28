@echo off
REM 01 | Windows one-command setup, training, and Streamlit launch.
REM 02 | Open a terminal in this project folder and run: .\START_HERE.bat
REM 03 | No activation, administrator rights, or compiler installation required.
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0START_HERE.ps1" %*
if errorlevel 1 (
  echo.
  echo [ERROR] Setup failed. Read the error message above.
  echo The troubleshooting guide is docs\DEPLOYMENT.md
  pause
  exit /b 1
)
endlocal
