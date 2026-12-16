@echo off
chcp 65001 >nul
cd /d "%~dp0"
set MPLCONFIGDIR=%~dp0.mpl_config
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"
echo ====================================================
echo   LiteGS-Studio 3DGS 高倍压缩与实时交互展台启动中...
echo   桌面端控制台: http://localhost:8080
echo   手机端扫码 H5: http://^<本机IP^>:8080/mobile
echo ====================================================
start "" http://localhost:8080
"%~dp0.venv\Scripts\python.exe" -m litegs.web.server
pause
