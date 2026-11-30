@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0
echo Starting VoiceShield Studio on http://127.0.0.1:7860 ...
".venv\Scripts\python.exe" app.py
pause
