
@echo off
cd /d D:\Projects\revpulse-ai
call .venv\Scripts\activate.bat
python run.py
pause

@echo off
title RevPulse AI Launcher

cd /d "%~dp0"

echo Starting RevPulse AI...

start "RevPulse AI Server" /min cmd /k "cd /d "%~dp0" && .venv\Scripts\python.exe run.py"

timeout /t 7 /nobreak >nul

start "" "http://127.0.0.1:8000"

exit
