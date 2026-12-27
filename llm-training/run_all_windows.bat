@echo off
REM Train, evaluate and export Qwen3-1.7B. Run setup_windows.bat once before this.
REM If it stops part-way, run:  python train_lora.py --resume   and then the remaining lines.
cd /d %~dp0
call .venv\Scripts\activate.bat
set HF_HOME=%~dp0hf-cache
set PYTHONUNBUFFERED=1
set USE_HUB_KERNELS=0
python check_gpu.py || exit /b 1
python train_lora.py || exit /b 1
python evaluate.py || exit /b 1
python evaluate.py --base-only --limit 200 || exit /b 1
python export_model.py || exit /b 1
call convert_gguf_windows.bat
python collect_results.py
echo.
echo All done. Upload the folder results-to-upload to Google Drive.
