# 推送 LiteGS-Studio 到 GitHub 指南

本仓库已配置好 `.gitignore`（自动排除 `.venv/`、`weights/`、`data/`、`outputs/` 等大体积缓存及二进制模型文件），仓库内所有源码、测试脚本与 `assets/` 展示图总大小控制在极轻量范围，可秒传 GitHub。

## 方式一：使用自带推送脚本（最简单）

1. 在 GitHub 网页右上角点击 **New repository**，新建空仓库（例如命名为 `LiteGS-Studio`，**不要勾选** Initialize with README / .gitignore）。
2. 复制你的仓库 HTTPS 地址（如 `https://github.com/<你的用户名>/LiteGS-Studio.git`）。
3. 双击运行本目录下的 `push_to_github.bat`，按提示粘贴仓库地址即可完成推送。

## 方式二：手动 PowerShell 命令推送

```powershell
cd "D:\计算机视觉\大作业\LiteGS-Studio"
$GIT = "D:\计算机视觉\大作业\.tools\mingit\cmd\git.exe"

& $GIT remote add origin https://github.com/<你的用户名>/LiteGS-Studio.git
& $GIT branch -M main
& $GIT push -u origin main
```

> 首次推送若弹出浏览器登录授权窗口（GitHub OAuth / Token），按页面提示登录授权即可。
