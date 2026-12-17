@echo off
rem Usage: pbr_batch.bat "<input txd/folder>" "<output_dir>" [options]
rem Runs the models in-process on the GPU (no ComfyUI server needed).
rem Quote paths that contain spaces or brackets.
setlocal
set "PY=%~dp0ComfyUI_windows_portable\python_embeded\python.exe"
if not exist "%PY%" (
    echo ComfyUI Portable is missing. Run setup.bat first.
    exit /b 1
)
"%PY%" -I "%~dp0pbr_batch.py" %*
exit /b %errorlevel%
