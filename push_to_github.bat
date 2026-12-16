@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "GIT_EXE=%~dp0..\.tools\mingit\cmd\git.exe"
if not exist "%GIT_EXE%" (
    set "GIT_EXE=git"
)
echo ======================================================
echo   LiteGS-Studio 一键推送至 GitHub 助手
echo ======================================================
set /p REPO_URL=请粘贴你在 GitHub 新建的空仓库 HTTPS URL (例如 https://github.com/user/LiteGS-Studio.git): 
if "%REPO_URL%"=="" (
    echo 未输入仓库地址，已取消。
    pause
    exit /b 1
)
"%GIT_EXE%" remote remove origin 2>nul
"%GIT_EXE%" remote add origin "%REPO_URL%"
"%GIT_EXE%" branch -M main
"%GIT_EXE%" push -u origin main
echo.
if %ERRORLEVEL%==0 (
    echo [成功] 已推送到 %REPO_URL% !
) else (
    echo [提示] 推送失败，请检查网络连接或 GitHub 账号登录凭据。
)
pause
