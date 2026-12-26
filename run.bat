@echo off
rem Set SKIP_INSTALL=1 to use the current Python environment.
cd /d "%~dp0"
if defined SKIP_INSTALL goto build
if not exist .venv python -m venv .venv || goto fail
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt || goto fail
:build
python cuda\build.py || echo Build failed: using the NumPy fallback.
python -m backend.app
goto :eof
:fail
echo Setup failed. See the messages above.
exit /b 1
