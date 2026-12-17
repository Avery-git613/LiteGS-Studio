# LiteGS Studio 3.1

**交互式三维高斯编辑与压缩工作台**

从视频、多视角照片、单张手机照片或 PLY 开始，精修三维场景，决定有限空间优先保留哪些细节。输入一块想保护的区域，查看不同策略的真实文件体积、局部误差和背景损失，再导出需要的版本。

[五分钟答辩手册](答辩现场手册.md) · [算法与实验](算法与实验.md) · [限体积回放](assets/adaptive_replay.html) · [等点数回放](assets/roi_replay.html) · [离线三维盆栽](assets/bonsai_preview.html) · [手机预览](assets/mobile_v3.png)

![三维工作台](assets/studio_v31.png)

## 动手试一次

1. 在已配置环境和模型的电脑上双击 [启动交互展台.bat](启动交互展台.bat)，默认端口 8080，占用时自动顺延。仅在可信网络开放上传。仓库不包含训练数据、模型、虚拟环境或全部依赖权重。
2. 在「编辑」选择海报，保持「限体积」、10%、0.3 dB，点击「示例 · 文字」。点击「放大卷帘对照」，拖动分隔线，切换补点比例和误差图。再用「框选对照」自行选区。
3. 点击「在三维视口对比 A / B」，用方向键切机位，空格切换放大镜跟随。下载 B 的码流或 PLY。切换「等点数」可运行原来的控制实验。
4. 需要指定主包 MB 时，用左侧「锁区」或实验结果里的「整框加入定容压缩」，再到「压缩」指定预算。这会按整框重新编码。渐进流和导出网页另计。
5. 「评测」支持开关消融、原有率失真曲线和模拟弱网下的真实前缀解码。「交付」可选择版本，预览、下载或打包成独立 WebGL2 网页。「重建」支持拖放素材和内置样例。
6. 去噪、抠主体、擦除支持最近八步撤销及重做。编辑会使旧的实验和压缩版本失效，请先导出。F 切换演示，S 扫过卷帘，1–4 切诊断模式，0 复位。

![限体积对照](assets/adaptive_v31.png)

在[限体积主实验](assets/adaptive.csv)的 9 个预设条件下，框内 PSNR 相对边缘基准平均提升 4.24 dB，其他机位对实拍图平均下降 0.043 dB。单独替换排序依据的[消融](assets/residual_ablation.csv)平均只贡献约 0.08 dB。见[实验口径和复现步骤](算法与实验.md)。

### 等点数实验

3.0 版界面存档见 [工作台](assets/studio_v3.png) 和 [等点数对照](assets/roi_trial_v3.png)。

相同点数、编码参数和视角，A 开启边缘保护，B 额外对本次 ROI 优先保点和提高局部精度。PSNR 参考图是未压缩模型同机位渲染，控制点数时不保证两个文件等大。三个场景 × 三种保留率的预设实验里，局部增益为 0.93–9.10 dB，8 组的整图 PSNR 下降，9 组字节数增加。结论限于给定场景和选区。

预设取自当前基准场景。重新生成回放时请在未编辑场景上运行以下命令，将端口换成启动窗口显示的值。脚本会更新各场景的实验 A / B 槽位和回放文件。

```powershell
.\.venv\Scripts\python.exe scripts/build_roi_replay.py --port 8080
.\.venv\Scripts\python.exe tests/test_codec_sanity.py
.\.venv\Scripts\python.exe tests/test_web_e2e.py --skip-figure
```

现场实验 JSON 包含相机、框坐标、参数、字节数、裁剪图和指标。离线回放需下载 HTML 后用浏览器打开。静态回放不需要显卡服务，实时编码需要本地 CUDA 环境。手机与离线 WebGL2 使用简化的预览数据。

## 技术基础与原有实验

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-2.9.1%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Avery--git613%2FLiteGS--Studio-181717?logo=github)](https://github.com/Avery-git613/LiteGS-Studio)

LiteGS-Studio 在 **3DGS 后训练真实二进制压缩**（*MesonGS, ECCV 2024*）与 **0-1 ILP 定容规划**（*SizeGS, ACM MM 2025*）的基础上，升级构建为覆盖 **多通道三维创作 → 交互式 3D 精修 → 选区优先渐进压缩 → 跨端预览与对比视频交付** 的全栈三维视觉工作台。

---

## 核心特性 (v2.0)

1. **真实独立 `.mesongs` 与嵌入式三层渐进式 `.msgp` (MSGP v2) 双模式编解码器**
   - **空间几何与旋转紧缩**：Morton 八叉树定量体素化与 `uleb128` 差分编码；四元数半球规范化消除 $\pm q$ 符号跳变，ZYX 欧拉角降维减少 25% 旋转属性并严格保持协方差矩阵正定。
   - **正交 RAHT + 边缘混合位宽打包 + GPU SH VQ**：沿 Morton 树自底向上正交加权 Haar 变换（$Q^\top Q = I$），配合 1..16 bit 真实紧凑位流打包与 LZMA 熵编码。
   - **三层前缀可截断渐进码流 (`MSGP\x02`)**：将模型拆分为核心骨架首包 `L0`（15%）、边缘结构层 `ΔL1`（35%）与残差/高阶球谐层 `ΔL2`（50%），在 500 KB/s 弱网下仅接收首包 `L0` 即可实现 首层预览，延时取决于首层字节数、带宽与解码性能。
2. **二维渲染梯度 + 三维曲率联合保护 + 交互式 3D ROI 优先保护**
   - 利用 `gsplat` 直接色线性对偶性与双通道梯度探针求取二维边缘反投显著度，融合 $k$-NN 局部表面曲率 $\kappa_i$。
   - 支持在 3D 视口直接拖拽拉框，通过 `RGB+ED` 期望表面深度门控精准锁定前景三维高斯子集（`🎯 金色保护区`），在保留点数允许时优先保留，混合量化块的最高位宽上限为 12 bit。
3. **零门槛三维交互精修与相机导览视频导出**
   - 编辑工具栏：`✨ 一键 k-NN SOR 清理漂浮噪点`、`✂️ 2D→3D 拉框抠主体（剥离桌面/房间背景）`、`🧽 拉框擦杂物`、`📍 点击表面贴三维空间跟随标签`、`↩️ 一键还原`。
   - 支持保存关键机位实现平滑三维飞行巡游，并可一键由 GPU 渲染带动态青色卷帘与参数角标的 **360° 对比 `.mp4` 视频与 `.gif` 动图**（可直接嵌入汇报 PPT）。
4. **全通道创作输入 & 手机扫码双模式联动**
   - 桌面端直接上传 **5~10 秒环绕短视频（或一键试跑内置样本视频）**、**多视角照片** 或 **外部 `.ply` 模型（含部分阶 SH 与彩色点云）**，后端自动完成拉普拉斯抗模糊挑帧、增量 SfM + `YOLO26n-depth` 稠密深度融合并在大屏实时直播 3DGS 生长过程。
   - 手机扫码 `/mobile` 同时支持 **拍 1 张照（单目深度推断，支持小角度观察）** 与 **录 5~10 秒环绕小视频（多视角重建）**。
   - 导出的单文件零依赖离线 `.html` 同步升级为 **`L0 → L1 → L2` 渐进解压渲染**，并携带已标记的 3D 空间标签与关键机位按钮。

![LiteGS-Studio v2.0 系统架构](assets/fig01_pipeline_architecture.png)

---

## 效果与实测展示

| 360° 动态卷帘对比动图预览 | 桌面实拍精修：SOR 去噪 + 3D 拉框抠主体 |
| :---: | :---: |
| ![Split Curtain GIF](assets/showcase_split_curtain.gif) | ![Bonsai Subject Crop](assets/fig11_bonsai_visual_and_subject_crop.png) |

| 三场景率失真曲线 (Poster / Dozer / Bonsai) | 极限体积下 3D ROI 金色锁区对比 |
| :---: | :---: |
| ![RD Curves](assets/fig04_rd_curves_multi_scene.png) | ![ROI Foveated](assets/fig12_interactive_roi_foveated_protection.png) |

| MSGP v2 三层渐进前缀解码与弱网预览 | 环绕短视频抗模糊挑帧与实时生长 |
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
│   │   ├── bitstream.py        # .mesongs 独立编解码器 + ROI 优先保护
│   │   └── progressive.py      # MSGP v2 三层不交并前缀可截断渐进编解码器
│   ├── web/
│   │   ├── server.py           # FastAPI 工作台服务（编辑、压缩、创作与手机联动）
│   │   ├── adaptive.py         # 限体积与背景损失的选区保护
│   │   ├── roi_trial.py        # 等点数选区对照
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
│   ├── check_adaptive.py       # 九组限体积复测与字节核对
│   ├── ablate_residual.py      # 误差权重配对消融
│   ├── build_adaptive_replay.py # 限体积离线回放
│   ├── build_roi_replay.py     # 等点数离线回放
│   ├── prepare_datasets.py     # 准备 Poster_HD、Dozer_HD、Bonsai_HD 与内置环绕示例视频
│   ├── train_baselines.py      # 训练三场景基准 3DGS 模型
│   ├── run_full_experiments.py # 运行三场景全量实验 + v2.0 四大专项定量评测
│   ├── import_custom_scene.py  # 手机多视角照片命令行一键重建脚本
│   ├── build_final_report.py   # 自动生成排版规范的期末大作业 Word 报告 (15图7表)
│   └── audit_compliance.py     # 隔离环境、规范引用与成果全自动审计
├── tests/
│   ├── test_codec_sanity.py    # 6 项手算级与 v2.0 确定性单元测试
│   └── test_web_e2e.py         # Web 端到端测试，覆盖限体积选区、撤销和文件下载
└── 启动交互展台.bat             # Windows 一键启动桌面与手机扫码交互工作台
```

---

## 快速开始

```bash
git clone https://github.com/Avery-git613/LiteGS-Studio.git
cd LiteGS-Studio
```

### 1. 启动交互工作台

运行环境为 Python 3.11 和 NVIDIA CUDA。依赖版本见 [requirements.txt](requirements.txt)。请先在项目根目录准备 .venv，安装与本机兼容的 PyTorch、torchvision 和 gsplat，再安装其余依赖。三场景演示和完整测试还需本地数据、基准模型和权重。仅查看实测结果时，可下载 [限体积回放](assets/adaptive_replay.html) 后用浏览器打开。

双击运行项目根目录的 [启动交互展台.bat](启动交互展台.bat)，或执行：

```powershell
.\.venv\Scripts\python.exe -m litegs.web.server
```

- 桌面工作台：`http://localhost:8080`
- 手机扫码端：在桌面端「交付」选择当前局域网或手机热点 IP 后扫码，以页面显示的端口为准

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
