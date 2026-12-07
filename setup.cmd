@echo off
rem Fred setup: one command. Creates the Python environment, installs the dependencies,
rem makes .env from .env.example on the first run, then checks .env and binds the bot to you.
setlocal
cd /d "%~dp0"
where py >nul 2>nul || (echo Python launcher "py" not found. Install Python 3.13 from python.org first. & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
  echo Creating the Python environment...
  py -3.13 -m venv .venv || exit /b 1
)
echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt || exit /b 1
if not exist ".env" (
  copy /y ".env.example" ".env" >nul
  echo.
  echo Created .env. Open it, set TELEGRAM_BOT_TOKEN and your model connection, then run setup.cmd again.
  exit /b 0
)
".venv\Scripts\python.exe" -m agent.setup_wizard --quick
exit /b %ERRORLEVEL%
