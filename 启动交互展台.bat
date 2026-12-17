@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if exist "%~dp0.tools\tmp\" (
    set "TEMP=%~dp0.tools\tmp"
    set "TMP=%~dp0.tools\tmp"
    set "CUDA_CACHE_PATH=%~dp0.tools\cuda-cache"
    set "TORCH_HOME=%~dp0.tools\torch"
    set "TORCH_EXTENSIONS_DIR=%~dp0.tools\torch_extensions"
    set "YOLO_CONFIG_DIR=%~dp0.tools\ultralytics"
)
set "MPLCONFIGDIR=%~dp0.mpl_config"
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"
set "bind=127.0.0.1"
if /I "%~1"=="lan" set "bind=0.0.0.0"
echo LiteGS Studio 3.1
echo 加载 GPU 场景后将自动打开浏览器，端口占用时自动顺延。
echo 默认仅本机访问。需要手机上传时，请在可信网络下用 lan 参数启动。按 Ctrl+C 停止服务。
"%~dp0.venv\Scripts\python.exe" -B -X utf8 -m litegs.web.server --host %bind% --port 8081 --launch
pause
