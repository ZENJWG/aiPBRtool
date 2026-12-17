@echo off
setlocal
set "PY=%~dp0ComfyUI_windows_portable\python_embeded\python.exe"
if not exist "%PY%" (
    echo ComfyUI Portable is missing. Run setup.bat first.
    exit /b 1
)
"%PY%" -I "%~dp0repack_channels.py" %*
exit /b %errorlevel%
