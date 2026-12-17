@echo off
chcp 65001 >nul
cd /d "%~dp0"
set MPLCONFIGDIR=%~dp0.mpl_config
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"
echo ====================================================
echo   LiteGS-Studio 3DGS 高倍压缩与实时交互展台启动中...
echo   正在加载 CUDA 与 3DGS 场景（约 8~15 秒），就绪后将自动打开浏览器...
echo   桌面端控制台: http://localhost:8080
echo   手机端扫码 H5: http://^<本机IP^>:8080/mobile
echo ====================================================
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 180;$i++){try{$c=New-Object System.Net.Sockets.TcpClient('127.0.0.1',8080);$c.Close();Start-Process 'http://localhost:8080';break}catch{Start-Sleep -Milliseconds 500}}"
"%~dp0.venv\Scripts\python.exe" -m litegs.web.server
pause
