@echo off
setlocal
set ROOT=%~dp0..
if exist "%ROOT%\.venv_rt\Scripts\python.exe" (
  set PY=%ROOT%\.venv_rt\Scripts\python.exe
) else (
  set PY=%ROOT%\.venv_export\Scripts\python.exe
)
cd /d "%ROOT%"
"%PY%" -m app.gui %*
