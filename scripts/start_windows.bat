@echo off
setlocal enabledelayedexpansion

set ROOT_DIR=%~dp0..
cd /d "%ROOT_DIR%"

set LLAMA_BIN=%ROOT_DIR%\runtime\llama.cpp\llama-server.exe
if not exist "%LLAMA_BIN%" (
  for /f "delims=" %%i in ('where llama-server.exe 2^>nul') do set LLAMA_BIN=%%i
)

set GGUF_FILE=
for %%f in ("%ROOT_DIR%\models_cache\gemma-4-E2B-it-GGUF\*.gguf") do (
  set GGUF_FILE=%%f
  goto :found_gguf
)
:found_gguf

if defined LLAMA_BIN if defined GGUF_FILE (
  echo Starting local llama-server (Gemma 4 E2B) on 127.0.0.1:8080...
  start "TamilVoiceAI-Gemma4" "%LLAMA_BIN%" -m "%GGUF_FILE%" --alias gemma4:e2b --host 127.0.0.1 --port 8080 -c 2048 -np 1 --threads 4 --jinja --reasoning off --reasoning-budget 0
  timeout /t 3 /nobreak >nul
) else (
  echo WARNING: llama-server.exe or Gemma 4 E2B GGUF not found. Start llama-server manually on 127.0.0.1:8080.
)

echo Starting FastAPI backend on http://127.0.0.1:8000...
set PYTHONPATH=%ROOT_DIR%\backend
start "TamilVoiceAI-Backend" "%ROOT_DIR%\backend\.venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8000

echo Starting Vite frontend on http://localhost:5173...
start "TamilVoiceAI-Frontend" cmd /k "npm --prefix \"%ROOT_DIR%\frontend\" run dev"

echo.
echo Open http://localhost:5173 in Chrome to use Tamil Voice AI.
endlocal
