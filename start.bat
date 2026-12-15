@echo off
cd /d "%~dp0"
echo Starting ScrollVerse Server...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
python server.py
pause