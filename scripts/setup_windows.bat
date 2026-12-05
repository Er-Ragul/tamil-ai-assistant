@echo off
setlocal enabledelayedexpansion

set ROOT_DIR=%~dp0..
cd /d "%ROOT_DIR%"

echo === Tamil Voice AI - Windows Setup ===

if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo Created .env from .env.example
)

echo [1/3] Creating Python virtual environment and installing backend packages...
python -m venv backend\.venv
if errorlevel 1 (
  echo ERROR: Python 3.11+ is required on PATH.
  exit /b 1
)
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\pip.exe install -r backend\requirements.txt

echo [2/3] Installing frontend dependencies (CPU-only)...
call npm --prefix frontend install --onnxruntime-node-install-cuda=skip

echo [3/3] Downloading exact pinned local AI models into models_cache...
set PYTHONPATH=%ROOT_DIR%\backend
backend\.venv\Scripts\python.exe -c "from app.models.manager import get_model_manager; mgr = get_model_manager(); [mgr.ensure_downloaded(m) for m in ['silero_vad','parakeet_tamil_stt','ninada_tts','gemma_llm']]"

echo.
echo Setup complete!
echo Download llama.cpp Windows CPU release (llama-server.exe) into runtime\llama.cpp\ or add it to PATH.
echo Then run scripts\start_windows.bat
endlocal
