@echo off
setlocal
set ROOT=%~dp0..
if exist "%ROOT%\.venv_rt\Scripts\python.exe" (
  set PY=%ROOT%\.venv_rt\Scripts\python.exe
) else (
  echo [ERROR] .venv_rt not found (aiohttp is required for bridge server)
  exit /b 1
)
cd /d "%ROOT%"
"%PY%" -m server.bridge --port 8765 %*
