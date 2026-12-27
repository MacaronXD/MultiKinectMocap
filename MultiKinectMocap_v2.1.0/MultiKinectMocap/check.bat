@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo æ‚É setup.bat ‚ğÀs‚µ‚Ä‚­‚¾‚³‚¢B
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m multikinectmocap --check
pause
