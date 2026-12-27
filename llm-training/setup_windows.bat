@echo off
REM One-time setup on the college computer (Windows). Run from this folder.
cd /d %~dp0
python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM PyTorch with CUDA 12.6. If this fails, get the right command from https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu126 || goto :error
pip install -r requirements.txt || goto :error
python check_gpu.py
echo.
echo Setup finished. Next: run_all_windows.bat
goto :eof
:error
echo Setup failed. See README, "If something goes wrong".
exit /b 1
