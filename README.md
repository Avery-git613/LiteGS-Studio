# LiteGS-Studio v2.0

**Interactive 3DGS Studio: Edge/ROI-Protected Compression, 3D Subject Editing, Progressive Streaming & Live Video-to-3D Creation**  
面向三维高斯泼溅（3DGS）的边缘/ROI 定向保护、三层渐进秒开、交互精修与全栈创作工作台

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-2.9.1%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Avery--git613%2FLiteGS--Studio-181717?logo=github)](https://github.com/Avery-git613/LiteGS-Studio)

LiteGS-Studio v2.0 在 **3DGS 后训练真实二进制压缩**（*MesonGS, ECCV 2024*）与 **0-1 ILP 定容规划**（*SizeGS, ACM MM 2025*）的基础上，升级构建为覆盖 **多通道三维创作 → 交互式 3D 精修 → ROI 硬锁渐进压缩 → 跨端秒开与对比视频交付** 的全栈三维视觉工作台。

---

## 核心特性 (v2.0)

1. **真实独立 `.mesongs` 与嵌入式三层渐进式 `.msgp` (MSGP v2) 双模式编解码器**
   - **空间几何与旋转紧缩**：Morton 八叉树定量体素化与 `uleb128` 差分编码；四元数半球规范化消除 $\pm q$ 符号跳变，ZYX 欧拉角降维减少 25% 旋转属性并严格保持协方差矩阵正定。
   - **正交 RAHT + 边缘混合位宽打包 + GPU SH VQ**：沿 Morton 树自底向上正交加权 Haar 变换（$Q^\top Q = I$），配合 1..16 bit 真实紧凑位流打包与 LZMA 熵编码。
   - **三层前缀可截断渐进码流 (`MSGP\x02`)**：将模型拆分为核心骨架首包 `L0`（15%）、边缘结构层 `ΔL1`（35%）与残差/高阶球谐层 `ΔL2`（50%），在 500 KB/s 弱网下仅接收首包 `L0` 即可实现 **0.2 秒级亮屏交互**。
2. **二维渲染梯度 + 三维曲率联合保护 + 交互式 3D ROI 金色硬锁**
   - 利用 `gsplat` 直接色线性对偶性与双通道梯度探针求取二维边缘反投显著度，融合 $k$-NN 局部表面曲率 $\kappa_i$。
   - 支持在 3D 视口直接拖拽拉框，通过 `RGB+ED` 期望表面深度门控精准锁定前景三维高斯子集（`🎯 金色保护区`），强制 100% 留存并自动补齐高达 12-bit 精度。
3. **零门槛三维交互精修与相机导览视频导出**
   - 悬浮修图工具栏：`✨ 一键 k-NN SOR 清理漂浮噪点`、`✂️ 2D→3D 拉框抠主体（剥离桌面/房间背景）`、`🧽 拉框擦杂物`、`📍 点击表面贴三维空间跟随标签`、`↩️ 一键还原`。
   - 支持保存关键机位实现平滑三维飞行巡游，并可一键由 GPU 渲染带动态青色卷帘与参数角标的 **360° 对比 `.mp4` 视频与 `.gif` 动图**（可直接嵌入汇报 PPT）。
4. **全通道创作输入 & 手机扫码双模式联动**
   - 桌面端直接上传 **5~10 秒环绕短视频（或一键试跑内置样本视频）**、**多视角照片** 或 **任意外部 `.ply` 模型（含部分阶 SH 与彩色点云）**，后端自动完成拉普拉斯抗模糊挑帧、增量 SfM + `YOLO26n-depth` 稠密深度融合并在大屏实时直播 3DGS 生长过程。
   - 手机扫码 `/mobile` 同时支持 **拍 1 张照（~2 秒秒建 20× 压缩 3D）** 与 **录 5~10 秒环绕小视频（实时推流生成 360° 3DGS）**。
   - 导出的单文件零依赖离线 `.html` 同步升级为 **`L0 → L1 → L2` 渐进解压渲染**，并完整保留您标记的 3D 空间标签与关键机位按钮。

![LiteGS-Studio v2.0 系统架构](assets/fig01_pipeline_architecture.png)

---

## 效果与实测展示

| 360° 动态卷帘对比动图预览 | 桌面实拍精修：SOR 去噪 + 3D 拉框抠主体 |
| :---: | :---: |
| ![Split Curtain GIF](assets/showcase_split_curtain.gif) | ![Bonsai Subject Crop](assets/fig11_bonsai_visual_and_subject_crop.png) |

| 三场景率失真曲线 (Poster / Dozer / Bonsai) | 极限体积下 3D ROI 金色锁区对比 |
| :---: | :---: |
| ![RD Curves](assets/fig04_rd_curves_multi_scene.png) | ![ROI Foveated](assets/fig12_interactive_roi_foveated_protection.png) |

| MSGP v2 三层渐进前缀解码与弱网秒开 | 环绕短视频抗模糊挑帧与实时生长 |
| :---: | :---: |
| ![Progressive Streaming](assets/fig13_progressive_streaming_ttff.png) | ![Video Creation](assets/fig14_video_creation_live_growth.png) |

---

## 目录结构

```text
LiteGS-Studio/
├── litegs/
│   ├── codec/
│   │   ├── importance.py       # 双通道梯度探针 + 三维 k-NN 曲率显著性评估
│   │   ├── transforms.py       # Morton 八叉树、半球规范化欧拉角、正交 RAHT
│   │   ├── quantizer.py        # 1..16 bit 打包、边缘/ROI 混合量化、GPU shN VQ
│   │   ├── size_planner.py     # 0-1 ILP 目标体积比特分配器
│   │   ├── finetune.py         # 冻结态量化感知补偿微调
│   │   ├── bitstream.py        # .mesongs 独立编解码器 + ROI 硬锁闭环
│   │   └── progressive.py      # MSGP v2 三层不交并前缀可截断渐进编解码器
│   ├── web/
│   │   ├── server.py           # FastAPI v2 全栈服务（编辑/渐进/创作/手机联动）
│   │   ├── html_exporter.py    # L0->L2 渐进离线 WebGL2 单文件导出器（含3D标签/机位）
│   │   ├── video_exporter.py   # GPU 360° 动态卷帘对比 MP4/GIF 渲染器
│   │   └── static/             # desktop.html & mobile.html
│   ├── scene_editor.py         # SOR 离群噪点清理、RGB+ED 2D->3D 反投影抠图与 3D 标签
│   ├── creator.py              # 短视频抗模糊挑帧、SfM+深度融合实时生长、外源 PLY 导入
│   ├── single_photo_3dgs.py    # 进程内 GPU YOLO26n-depth 推理与各向异性 3DGS 构建
│   ├── experiments/plotting.py # 出版级 300 DPI 实验图表绘制
│   ├── data_utils.py           # COLMAP 二进制解析与多相机模型去畸变
│   ├── ply_io.py               # 通用 3DGS/点云 PLY 读写（支持部分阶 SH 与多种标量类型）
│   └── trainer.py              # GPU 3DGS 基准训练与评测
├── scripts/
│   ├── prepare_datasets.py     # 准备 Poster_HD、Dozer_HD、Bonsai_HD 与内置环绕示例视频
│   ├── train_baselines.py      # 训练三场景基准 3DGS 模型
│   ├── run_full_experiments.py # 运行三场景全量实验 + v2.0 四大专项定量评测
│   ├── import_custom_scene.py  # 手机多视角照片命令行一键重建脚本
│   ├── build_final_report.py   # 自动生成排版规范的期末大作业 Word 报告 (15图7表)
│   └── audit_compliance.py     # 隔离环境、规范引用与成果全自动审计
├── tests/
│   ├── test_codec_sanity.py    # 6 项手算级与 v2.0 确定性单元测试
│   └── test_web_e2e.py         # Web v2.0 全链路自动化端到端测试
└── 启动交互展台.bat             # Windows 一键启动桌面与手机扫码交互工作台
```

---

## 快速开始

```bash
git clone https://github.com/Avery-git613/LiteGS-Studio.git
cd LiteGS-Studio
```

### 1. 一键启动完整交互工作台

双击运行项目根目录的 [启动交互展台.bat](启动交互展台.bat)，或执行：

```powershell
.\.venv\Scripts\python.exe -m litegs.web.server
```

- 桌面工作台：`http://localhost:8080`
- 手机扫码端：在桌面端第 5 标签页选择当前局域网/手机热点 IP 后扫码访问 `http://<本机IP>:8080/mobile`

### 2. 运行全量测试与实验

```powershell
# 6 项核心编解码与渐进/ROI/SOR 单元测试
.\.venv\Scripts\python.exe tests/test_codec_sanity.py

# 全量三场景 + v2.0 实验与 14 张高清图表生成
.\.venv\Scripts\python.exe scripts/run_full_experiments.py

# 全栈 Web / 视频创作 / 渐进 PK / 手机端 E2E 测试
.\.venv\Scripts\python.exe tests/test_web_e2e.py
```

---

## 参考文献

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, ACM TOG (SIGGRAPH), 2023.
- Xie et al., *MesonGS: Post-training Compression of 3D Gaussians via Efficient Attribute Transformation*, ECCV, 2024.
- Xie et al., *SizeGS: Size-aware Compression of 3D Gaussian Splatting via Mixed Integer Programming*, ACM MM, 2025.
- Lv et al., *Approximate Intrinsic Voxel Structure for Point Cloud Simplification*, IEEE TIP, 2021.
- Barron et al., *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*, CVPR, 2022.
- Ye et al., *gsplat: An Open-Source Library for Gaussian Splatting*, JMLR, 2025.
