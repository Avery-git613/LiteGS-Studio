# LiteGS-Studio

**Edge-Aware & Size-Controlled 3D Gaussian Splatting Compression Studio**  
面向三维高斯泼溅（3DGS）的边缘保护与目标体积感知高倍压缩及实时交互系统

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-2.9.1%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

LiteGS-Studio 是一个集 **3DGS 后训练高倍二进制压缩**、**高频边缘与几何曲率联合保护**、**目标磁盘体积（MB）0-1 整数规划自动比特分配**、**桌面端 100+ FPS 实时卷帘诊断**、**手机扫码随手拍 5 秒转 3D 压缩** 以及 **零 CDN 单文件离线 WebGL2 导出** 于一体的全栈计算机视觉工程系统。

---

## 核心特性

1. **真实独立的 `.mesongs` 二进制编解码器**（复现 *MesonGS, ECCV 2024*）
   - **Morton 八叉树空间排序与变长差分编码**：将三维中心坐标量化到 $2^D$ 网格并沿 Z-order 曲线重排。
   - **四元数半球规范化与 ZYX 欧拉角降维**：消除 $q \equiv -q$ 双倍覆盖引起的符号跳变，旋转属性维度减少 25%，严格保持协方差矩阵正定性。
   - **正交加权 RAHT 分层小波变换**：沿 Morton 八叉树自底向上实现严格能量守恒变换（$Q^\top Q = I$），大幅压缩 AC 系数熵值。
   - **1~16 bit 紧凑位流打包 + GPU 球谐 VQ + LZMA**：支持磁盘独立落盘编码与无外部状态完全独立解码。
2. **二维渲染梯度 + 三维局部曲率双显著性保护**（参考 *AIVS, IEEE TIP 2021*）
   - 利用 `gsplat` 直接色渲染的线性对偶性，通过**双通道梯度探针**单次反向传播精确求取每高斯的二维边缘反投显著度，并融合点云 k-NN ($k=16$) 协方差本征曲率，防止高倍压缩下细小文字、测量刻度与锐利边缘被误删；同时对前 20% 高显著分块提升 `+2 bit` 量化位宽。
3. **0-1 ILP 目标体积预算自动分配 + 量化感知局部微调**（参考 *SizeGS, ACM MM 2025*）
   - 给定任意目标体积（如 `1.5 MB`、`2.0 MB`），在 50 ms 内通过 `scipy.optimize.milp` 求解最优保留率 $\tau$ 与各通道位宽分配；并冻结量化后的几何坐标、尺度、旋转及 VQ 码本，仅对 `sh0` 与 `opacity` 进行快速补偿微调。
4. **全栈交互工作台 & 手机扫码随手拍 3D 体验**
   - **桌面端总控台 (`/`)**：支持鼠标自由轨道 3D 漫游、Before/After 实时卷帘对比、4 种诊断视图（`真实光影 RGB`、`高斯椭球骨架`、`绿留/红删 3D 分布`、`5× 误差热力图`）、指定 MB 实时压缩与在线消融实验。
   - **手机端扫码 H5 (`/mobile`)**：局域网扫码直接调用手机相机拍 1 张照上传，后端同进程 GPU 运行 `YOLO26n-depth` 单目深度估计 → 构建各向异性三维高斯场 → 20× 以上实时压缩后回传手机端原生 WebGL2 触控旋转，并同步推送至讲台大屏。
   - **零依赖单文件离线 `.html` 导出**：内置 $O(N)$ 16-bit 桶排序原生 WebGL2 渲染器，无需 Python 与外部 CDN，双击即在任意浏览器 60 FPS 旋转浏览。

![系统整体架构](assets/fig01_pipeline_architecture.png)

---

## 实验效果预览

| Rate-Distortion 率失真曲线 | 同等体积文字细节 4× 放大对比 |
| :---: | :---: |
| ![RD Curves](assets/fig04_rd_curves_multi_scene.png) | ![Poster Zoom](assets/fig05_poster_text_zoom_comparison.png) |

| 单图单目深度秒建 3DGS 与压缩 | 桌面诊断视图与手机扫码总览 |
| :---: | :---: |
| ![Single Photo 3DGS](assets/fig10_single_photo_depth_3dgs.png) | ![Web Studio Overview](assets/fig11_web_studio_overview.png) |

---

## 目录结构

```text
LiteGS-Studio/
├── litegs/
│   ├── codec/
│   │   ├── importance.py       # 双通道梯度探针 + 三维 k-NN 曲率显著性评估
│   │   ├── transforms.py       # Morton 八叉树、半球规范化欧拉角、正交 RAHT
│   │   ├── quantizer.py        # 任意位宽 bit-packing、边缘混合量化、GPU shN VQ
│   │   ├── size_planner.py     # 0-1 ILP 目标体积比特分配器
│   │   ├── finetune.py         # 冻结态量化感知补偿微调
│   │   └── bitstream.py        # .mesongs 独立二进制文件编解码与预算闭环
│   ├── web/
│   │   ├── server.py           # FastAPI 全栈服务（桌面端 + 移动端 API）
│   │   ├── html_exporter.py    # 零依赖离线 WebGL2 单文件导出器
│   │   └── static/             # desktop.html & mobile.html
│   ├── experiments/plotting.py # 出版级 300 DPI 实验图表绘制
│   ├── data_utils.py           # COLMAP 二进制解析与多模型去畸变
│   ├── ply_io.py               # 标准 3DGS PLY 读写
│   ├── trainer.py              # GPU 3DGS 基准训练与评测
│   └── single_photo_3dgs.py    # 进程内 GPU YOLO26 深度推理与各向异性 3DGS 构建
├── scripts/
│   ├── prepare_datasets.py     # 下载并预处理 Poster_HD 与 Dozer_HD 多视角数据集
│   ├── train_baselines.py      # 训练基准 3DGS 模型
│   ├── run_full_experiments.py # 运行全套对比、消融、失效诊断与单图基准实验
│   ├── import_custom_scene.py  # 手机多视角实拍一键重建、压缩与入库脚本
│   └── build_final_report.py   # 自动生成排版规范的期末大作业 Word 报告
├── tests/
│   ├── test_codec_sanity.py    # 4 项手算级确定性单元测试
│   └── test_web_e2e.py         # Web 与移动端全链路自动化端到端测试
├── assets/                     # 展示图与示例照片
└── 启动交互展台.bat             # Windows 一键启动桌面与扫码交互服务
```

---

## 快速开始

### 1. 创建独立 GPU 虚拟环境（Windows + RTX 50 系列 / CUDA 12.8）

```powershell
# 1) 创建 Python 3.11 虚拟环境
uv venv .venv --python 3.11

# 2) 安装 PyTorch CUDA 12.8 与 gsplat
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128" torchvision
uv pip install --python .venv\Scripts\python.exe "https://github.com/nagadomi/gsplat-windows-builds/releases/download/v20251230_6/gsplat-1.5.3%2Bpt29cu128-cp311-cp311-win_amd64.whl"

# 3) 安装深度推理与 Web 交互依赖（保持 torch==2.9.1+cu128 不被替换）
uv pip install --python .venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match "torch==2.9.1+cu128" -r requirements.txt
```

> 将 `yolo26n-depth.pt` 放置于 `weights/yolo26n-depth.pt`（或留空由 `ultralytics` 自动下载）。

### 2. 运行单元测试与全量实验

```powershell
# 确定性单元测试（手算 RAHT 能量守恒、四元数往返、位流打包与 ILP 预算验证）
.\.venv\Scripts\python.exe tests/test_codec_sanity.py

# 准备数据集、训练基准 3DGS 并运行全量对比实验
.\.venv\Scripts\python.exe scripts/prepare_datasets.py
.\.venv\Scripts\python.exe scripts/train_baselines.py
.\.venv\Scripts\python.exe scripts/run_full_experiments.py

# 全栈 Web 与手机单图 3D 端到端测试
.\.venv\Scripts\python.exe tests/test_web_e2e.py
```

### 3. 启动桌面交互展台与手机扫码 H5

双击运行 `启动交互展台.bat`，或手动执行：

```powershell
.\.venv\Scripts\python.exe -m litegs.web.server
```

- 桌面工作台：`http://localhost:8080`
- 手机扫码端：在页面第 4 个标签页选择当前局域网/热点 IP 后扫码访问 `http://<本机IP>:8080/mobile`

### 4. 导入个人手机多视角实拍照片

```powershell
.\.venv\Scripts\python.exe scripts/import_custom_scene.py --images_dir data/my_scene/raw_images --scene_id my_scene --target_mb 2.0
```

---

## 致谢与参考文献

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, ACM TOG (SIGGRAPH), 2023.
- Xie et al., *MesonGS: Post-training Compression of 3D Gaussians via Efficient Attribute Transformation*, ECCV, 2024.
- Xie et al., *SizeGS: Size-aware Compression of 3D Gaussian Splatting via Mixed Integer Programming*, ACM MM, 2025.
- Lv et al., *Approximate Intrinsic Voxel Structure for Point Cloud Simplification*, IEEE TIP, 2021.
- Ye et al., *gsplat: An Open-Source Library for Gaussian Splatting*, JMLR, 2025.
