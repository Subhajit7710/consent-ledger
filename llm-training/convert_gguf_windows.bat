@echo off
REM Convert the merged model to one GGUF file for Ollama on the laptop.
REM Usage: convert_gguf_windows.bat            (Qwen3-1.7B)
REM        convert_gguf_windows.bat Qwen3-4B
cd /d %~dp0
call .venv\Scripts\activate.bat
set RUN=%1
if "%RUN%"=="" set RUN=Qwen3-1.7B
if not exist llama.cpp git clone --depth 1 https://github.com/ggml-org/llama.cpp || goto :error
pip install gguf sentencepiece protobuf
python llama.cpp\convert_hf_to_gguf.py outputs\%RUN%\merged --outtype q8_0 --outfile outputs\%RUN%\ollama\consent-checker.gguf || goto :error
echo GGUF written to outputs\%RUN%\ollama\consent-checker.gguf
goto :eof
:error
echo GGUF conversion failed. Training results are safe; see README step 6.
exit /b 1
