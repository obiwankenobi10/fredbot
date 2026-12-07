@echo off
rem Start Fred in the background (the supervisor keeps him alive). Stop him with /shutdown in Telegram.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (echo Run setup.cmd first. & exit /b 1)
start "" ".venv\Scripts\pythonw.exe" supervisor.py
echo Fred is starting. Logs: logs\agent.log
