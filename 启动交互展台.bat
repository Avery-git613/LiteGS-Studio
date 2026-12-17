@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "MPLCONFIGDIR=%~dp0.mpl_config"
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"
echo LiteGS Studio 3.1
echo 加载 GPU 场景后将自动打开浏览器，端口占用时自动顺延。
echo 手机上传仅限可信局域网。按 Ctrl+C 停止服务。
"%~dp0.venv\Scripts\python.exe" -m litegs.web.server --launch
pause
