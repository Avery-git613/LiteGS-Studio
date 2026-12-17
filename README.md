# LiteGS Studio 3.1

**面向三维高斯泼溅（3D Gaussian Splatting, 3DGS）的交互式三维精修、受约束局部保护压缩与跨端交付工作台**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-2.9.1%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Avery--git613%2FLiteGS--Studio-181717?logo=github)](https://github.com/Avery-git613/LiteGS-Studio)

> [五分钟答辩现场手册](答辩现场手册.md) ｜ [算法原理与实验口径](算法与实验.md) ｜ [限体积实验离线回放](assets/adaptive_replay.html) ｜ [等点数对照离线回放](assets/roi_replay.html) ｜ [离线三维盆栽预览](assets/bonsai_preview.html) ｜ [手机采集端预览](assets/mobile_v3.png)

![LiteGS Studio 3.1 交互工作台](assets/studio_v31.png)

---

## 目录

- [1. 项目背景与解决痛点](#1-项目背景与解决痛点)
- [2. 系统整体架构](#2-系统整体架构)
- [3. 核心方法与功能特性](#3-核心方法与功能特性)
  - [3.1 三种压缩模式一眼分清](#31-三种压缩模式一眼分清)
  - [3.2 局部重点保护：看误差补点 + 双底线筛选](#32-局部重点保护看误差补点--双底线筛选)
  - [3.3 底层高倍压缩：如何把上百 MB 压到 1~2 MB](#33-底层高倍压缩如何把上百-mb-压到-12-mb)
  - [3.4 全栈交互功能：多源建模、三维修图与一键交付](#34-全栈交互功能多源建模三维修图与一键交付)
- [4. 定量实验结果与可视化展示](#4-定量实验结果与可视化展示)
- [5. 快速开始与使用指南](#5-快速开始与使用指南)
  - [5.1 免显卡离线体验（推荐先看）](#51-免显卡离线体验推荐先看)
  - [5.2 本地 GPU 完整工作台部署与启动](#52-本地-gpu-完整工作台部署与启动)
  - [5.3 五大标签页功能与快捷键速查](#53-五大标签页功能与快捷键速查)
- [6. 测试验证与实验复现](#6-测试验证与实验复现)
- [7. 项目目录结构](#7-项目目录结构)
- [8. 参考文献与致谢](#8-参考文献与致谢)

---

## 1. 项目背景与解决痛点

标准 3D Gaussian Splatting（3DGS）为每个高斯基元存储 62 个单精度浮点属性（248 字节/点），高清实拍场景原始 `.ply` 文件动辄 **61~173 MB**，严重制约了网页即时加载与移动端分享。

在实际工程压缩中，单纯的全局压缩或局部优先往往面临**两难困境**：
1. **全局均匀/边缘压缩保不住小目标**：高倍率压缩下，海报文字、仪器刻度或精细花瓣等小面积高频结构仍容易糊掉；
2. **一味全区锁死会超体积或伤背景**：若强行保留选区内的全部高斯并提高精度，在总点数或文件字节受限的情况下，要么导致熵编码后的实际文件膨胀，要么把其余背景区域的高斯“挤没”，造成背景画面严重退化。

**LiteGS Studio 3.1** 围绕这一核心矛盾，构建了一套“**多源获取与 3D 精修 → 感知显著性与双约束选区规划 → 正交变换双格式真实编解码 → 全栈交互评测与零依赖交付**”的完整桌面/移动端工程系统：在严格不增加真实文件字节、且将框外背景画质退化控制在用户容差 $\delta$ 以内的前提下，把有限码率精确投放到用户关心的局部区域。

---

## 2. 系统整体架构

![LiteGS Studio 3.1 系统整体架构](assets/fig01_pipeline_architecture.png)

系统围绕 **“(a)→(b)→(c)→(d) 前向编码链 + 底部双路径闭环反馈”** 设计，各阶段职责与核心模块对应如下：

| 流程阶段 | 一句话分工 | 关键源码 |
| :--- | :--- | :--- |
| **(a) 多源输入与几何精修** | 从视频/照片/单图/PLY 生成初始底稿 $\mathcal{G}_0$，完成去噪、修图并把二维框映射到三维前景 | `creator.py`, `single_photo_3dgs.py`, `scene_editor.py`, `ply_io.py` |
| **(b) 显著性与残差剪枝** | 兼顾全局边缘曲率与选区残差反投影，对模糊区域关键点提权后执行重要性剪枝（输出 $\mathcal{G}'$） | `importance.py`, `adaptive.py`, `roi_trial.py` |
| **(c) 分通道变换与量化** | 对几何、旋转、常规属性与高阶球谐四路并行压缩编码（八叉树、欧拉角、RAHT、VQ + LZMA） | `transforms.py`, `quantizer.py`, `finetune.py`, `bitstream.py` |
| **(d) 码流打包与交互交付** | 输出 `.mesongs` 单文件或 `.msgp` 三层渐进流，支撑实时卷帘核验、离线网页及多端展示 | `progressive.py`, `server.py`, `html_exporter.py`, `video_exporter.py` |
| **底部双模式反馈控制** | 根据真实字节与背景失真筛选最优局部方案，或按目标体积求解 `0-1 ILP` 剪枝与位宽配置 | `adaptive.py`, `size_planner.py`, `bitstream.py` |

---

## 3. 核心方法与功能特性

### 3.1 三种压缩模式一眼分清

工作台将三种不同目标的压缩模式彻底分开，互不混用：

| 模式名称 | 界面位置 | 锁住什么不变 | 选区怎么处理 | 用来解决什么问题 |
| :--- | :--- | :--- | :--- | :--- |
| **限体积自适应** *(v3.1 主线)* | 编辑页「局部保护 → 限体积」 | **文件字节 $\le B$** 且 **框外退化 $\le \delta$** | 按误差反投影排序，实测 `5% / 15% / 35% / 100%` 候选后择优 | 不涨文件大小、不伤背景，把局部细节尽量救回来 |
| **等点数对照** | 编辑页「局部保护 → 等点数」 | **保留高斯点数固定**，参数相同 | 直接对比无选区与整框 ROI 优先（锁点 + 最高 `12-bit`） | 单独检验选区优先带来的局部收益与文件膨胀代价 |
| **指定 MB 定容** | 顶部标签页「压缩」 | **目标主包大小 $S_T$（MB）** | 先在场景锁好保护区，再通过 `0-1 ILP` 联合定剪枝率与位宽 | 按指定存储或传输预算，生成 `.mesongs` 与 `.msgp` 文件 |

---

### 3.2 局部重点保护：看误差补点 + 双底线筛选

用户框出一块想保住细节的区域（如海报文字）后，程序不盲目把框内点全锁死，而是由 [adaptive.py](litegs/web/adaptive.py) 分四步找到**“既不超体积、又不伤背景”**的最佳补点方案：

1. **先跑基准定上限**：不做局部照顾，先编出边缘保护基准 `A`（固定种子 `42`、关闭微调），记下它的**真实文件字节数 $B$** 与**框外画质 $\text{PSNR}_{\text{out}}(A)$**。
2. **反查哪些被删的点最该补回**：对比原稿渲染 $I_0$ 与基准 $I_A$ 在框内的像素误差 $E(p)$。当几何固定时，像素颜色是各高斯颜色的线性叠加；只需对框内误差做一次 `gsplat` 反向传播，就能算出每个被删前景点覆盖了多少高误差像素：
   $$s_i = \sum_{p \in \Omega} E(p)\, T_i(p)\, \alpha_i(p)$$
   （$T_i$ 为透射率，$\alpha_i$ 为不透明度；$s_i$ 越大，说明这个点越正对着糊掉的细节。）
3. **分档补点并真实编成文件**：在框内被删的前景点中，按 $s_i$ 从高到低依次提高前 `5%`、`15%`、`35%` 的优先级，外加一组 `100%` 整框优先对比。每组都**真正编码成 `.mesongs` 再解码测画质**；若超出字节上限 $B$，自动微调保留率重编（最多 4 次）。
4. **双底线筛选最优解**：同时卡死 **文件字节 $\le B$** 和 **框外画质下降 $\le \delta$**（默认 `0.3 dB`），在达标方案中选框内最清晰的一版（基准 `A` 始终保底）。选定后再用其余实拍测试机位独立算分，避免测试集泄露到筛选过程。

---

### 3.3 底层高倍压缩：如何把上百 MB 压到 1~2 MB

底层编解码器参考 *MesonGS* 与 *SizeGS* 思路独立实现，核心在于“**少删重要细节 + 消除属性冗余 + 真二进制紧缩**”：

1. **保细小边缘的智能剪枝**（[importance.py](litegs/codec/importance.py)）：传统按体积剪枝容易误删细小文字和薄边。我们通过单次双通道梯度探针提取二维边缘强度，再结合三维 `k-NN` 局部表面曲率算出显著度 $\eta_i$，对高边缘/高曲率点放宽体积惩罚（指数从 $\gamma$ 调至 $\gamma(1 - 0.85\eta_i)$）。
2. **八叉树空间压缩**（[transforms.py](litegs/codec/transforms.py)、[bitstream.py](litegs/codec/bitstream.py)）：将三维坐标量化到 `12~16 bit` 八叉树网格并按 Morton 曲线排序，相邻叶节点做 `ULEB128` 差值编码（解码后严格对齐原始点序与选区掩码）。
3. **消除跳变的旋转降维**（[transforms.py](litegs/codec/transforms.py)）：四元数 $q$ 与 $-q$ 表示同一旋转，直接压缩会产生伪高频跳变；编码前统一翻到 $w \ge 0$ 半球，再转为 3 维 ZYX 欧拉角，直接省掉 25% 旋转通道且保持协方差矩阵正定。
4. **正交小波、混合位宽与球谐码本**（[quantizer.py](litegs/codec/quantizer.py)、[finetune.py](litegs/codec/finetune.py)）：沿八叉树自底向上做正交加权 Haar 变换（RAHT，$Q^\top Q = I$）把能量集中到低频；常规属性按 `1~16 bit` 打包，边缘与选区块最高给到 `12 bit`；占原体积逾七成的高阶球谐（`shN`）用 GPU 聚类码本（VQ）压缩，再经 `LZMA` 熵编码（并可选冻结几何后微调基色与不透明度）。
5. **单文件与三层渐进双格式**（[progressive.py](litegs/codec/progressive.py)）：除脱离原模型独立解码的 `.mesongs` 单文件外，还可输出互不重复的三层渐进流 `.msgp`（骨架 `L0` 15% + 边缘 `ΔL1` 35% + 细节 `ΔL2` 50%）——弱网下只收到首包 15% 字节即可先解码出画面，后续边收边锐化。

---

### 3.4 全栈交互功能：多源建模、三维修图与一键交付

- **四种素材直接建 3D**（[creator.py](litegs/creator.py)、[single_photo_3dgs.py](litegs/single_photo_3dgs.py)）：支持环绕短视频（自动剔除模糊帧、SfM + 深度融合并在网页实时直播生长）、多视角照片、局域网手机 `/mobile` 拍单图（深度推定生成近似 3D 视图）或拍视频，以及外部 `.ply` 直接导入压缩。
- **像修图一样编辑三维场景**（[scene_editor.py](litegs/scene_editor.py)）：内置一键 `k-NN SOR` 去噪、2D 拉框基于 `RGB+ED` 期望深度的 **抠主体 / 擦杂物 / 锁保护区**、三维表面随转标注、关键机位巡游，以及最近 8 步撤销/重做（`Ctrl+Z / Ctrl+Y`）。
- **多形态零依赖交付**（[html_exporter.py](litegs/web/html_exporter.py)、[video_exporter.py](litegs/web/video_exporter.py)）：可直接下载 `.mesongs / .ply`、由 GPU 一键渲染 `360° MP4 / GIF` 动态卷帘对比短片，或导出**无外部依赖、支持 `L0→L2` 分层加载**的离线 WebGL2 单文件 `.html`（带空间标签与机位书签，默认上限 `85,000` 点）。

---

## 4. 定量实验结果与可视化展示

### 4.1 限体积双约束实验核心实测（v3.1 主线）

| 实测表与关键指标汇总 | 放大卷帘逐字清晰度核验 |
| :---: | :---: |
| ![限体积对照实测](assets/adaptive_v31.png) | ![放大卷帘对照](assets/zoom_v31.png) |

以 **海报（`poster_hd`）机位 9、基准保留率 10%、框外允许下降 $\delta = 0.30\text{ dB}$** 为例（来自 [assets/adaptive.csv](assets/adaptive.csv)）：

| 候选版本 | 真实 `.mesongs` 字节 | 保留点数 | 框内 PSNR (dB) | 框外 PSNR (dB) | 整图 PSNR (dB) | 其余 13 机位均值 (dB) | 约束判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **边缘基准 (`edge`)** | `340,971` | `25,865` | `21.86` | `22.35` | `22.33` | `22.39` | 基准边界 |
| **全区优先 (`100%`)** | `338,929` | `24,557` | `32.45` | `20.97` *(−1.38)* | `21.10` | `21.57` | **淘汰**（框外超限） |
| **自适应保护 (`补回 35%`)** | **`340,003`** | `25,865` | **`30.33` *(+8.48)*** | **`22.23` *(−0.12)*** | **`22.35`** | `22.24` *(−0.14)* | **通过**（最优可行解） |

> **跨三场景与消融统计汇总（实验口径透明说明）**
> - **9 组主实验**（海报、盆栽、工程车 × `10% / 20% / 34%`，见 [assets/adaptive.csv](assets/adaptive.csv)）：9 组均严格满足字节上限与框外失真约束；相对内部边缘基准，框内 PSNR 提升 `0.22 ~ 8.48 dB`（等权平均 **`+4.24 dB`**），框外平均 **`−0.017 dB`**，其余保留测试机位相对实拍照片平均 **`−0.043 dB`**。
> - **误差权重配对消融**（见 [assets/residual_ablation.csv](assets/residual_ablation.csv)）：固定完全相同的基准与全区文件，仅将排序依据从“可见度权重”切换为“渲染误差加权 $s_i$”，9 组中 **7 胜 1 平 1 负**，框内平均净提升约 **`+0.08 dB`**。
> - **等点数控制对照**（见 [assets/roi_trials.csv](assets/roi_trials.csv)）：9 组框内收益为 `+0.93 ~ +9.10 dB`，但 **9 组文件字节全部增加**（`+4.48% ~ +7.01%`）且 8 组整图 PSNR 下降——从实验上验证了**“不能只控点数、必须引入限体积与背景容差双约束”**的设计必要性。
> - *指标参考口径*：框内、框外与整图 PSNR 对照同机位未压缩模型渲染图（浮点 RGB）；“其余机位 dB”对照实拍测试照片。所有实验结论基于当前实拍数据集与预设选区，不将项目内部基准等价为顶会论文原表成绩。完整口径详见 [算法与实验.md](算法与实验.md)。

### 4.2 多维度效果与功能图库

| 360° 动态卷帘对比动图 | 桌面精修：SOR 去噪 + 3D 拉框抠主体 |
| :---: | :---: |
| ![360° 动态卷帘对比](assets/showcase_split_curtain.gif) | ![Bonsai 抠主体精修](assets/fig11_bonsai_visual_and_subject_crop.png) |
| **三场景率失真曲线 (Poster / Dozer / Bonsai)** | **定容预算下 3D ROI 金色锁区保护** |
| ![三场景 RD 曲线](assets/fig04_rd_curves_multi_scene.png) | ![ROI 保护对比](assets/fig12_interactive_roi_foveated_protection.png) |
| **MSGP v2 三层前缀渐进解码过程** | **环绕短视频抗模糊挑帧与实时生长** |
| ![MSGP 渐进传输](assets/fig13_progressive_streaming_ttff.png) | ![视频重建实时生长](assets/fig14_video_creation_live_growth.png) |

---

## 5. 快速开始与使用指南

### 5.1 免显卡离线体验（推荐先看）

无需配环境或 NVIDIA 显卡，将以下仓库内置静态网页下载到本地后直接用 Chrome / Edge 浏览器打开即可交互体验：
- [限体积自适应保护离线回放](assets/adaptive_replay.html) — 切换场景、保留率、查看实测裁剪图、放大卷帘与误差热力图
- [等点数对照离线回放](assets/roi_replay.html) — 对比固定点数下的局部收益与真实字节代价
- [离线三维盆栽 WebGL2 预览](assets/bonsai_preview.html) — 零依赖分层解压并自由旋转交互的 3DGS 模型

### 5.2 本地 GPU 完整工作台部署与启动

> **环境与数据说明**：完整工作台需要 Windows + NVIDIA CUDA GPU 与 Python 3.11。为保持仓库轻量，GitHub 仓库本身**不包含** `.venv` 虚拟环境、训练数据集、预训练权重及大型场景缓存。

1. **克隆仓库并安装依赖**
   ```powershell
   git clone https://github.com/Avery-git613/LiteGS-Studio.git
   cd LiteGS-Studio
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   # 请先安装与本机 CUDA 版本匹配的 PyTorch / torchvision 及 gsplat，再安装其余依赖：
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **准备演示数据集与基准模型** *(首次运行约需拉取公开数据与训练 3DGS 底稿)*
   ```powershell
   .\.venv\Scripts\python.exe scripts/prepare_datasets.py
   .\.venv\Scripts\python.exe scripts/train_baselines.py
   ```
3. **一键启动工作台**
   - 直接双击根目录 [启动交互展台.bat](启动交互展台.bat)（自动检测空闲端口、加载完 GPU 场景后自动弹出浏览器），或运行：
   ```powershell
   .\.venv\Scripts\python.exe -m litegs.web.server --launch
   ```
   - **安全提示**：工作台面向实验与课堂演示设计，无登录鉴权，`/mobile` 局域网扫码上传功能请**仅在可信局域网或自建手机热点内开启**。

### 5.3 五大标签页功能与快捷键速查

- **「编辑」**：左栏选场景与 A/B 对照版本，移动光标即在 `2×/4×/8×` 同步放大镜看像素差异；使用「限体积 / 等点数」测试局部保护；顶部工具栏支持 `漫游 / 去噪 / 抠主体 / 擦除 / 锁区 / 标注` 与 8 步撤销重做。
- **「重建」**：拖放 `5~10s` 环绕视频、多视角照片或外部 `.ply`，或直接点击「运行内置样例」实时观看重建渲染画面与 PSNR 曲线增长。
- **「压缩」**：拖动目标主包滑块（`0.35~12.0 MB`），结合在编辑页「锁区」的保护点，一键求解 `0-1 ILP` 离散规划并写入 `.mesongs` 与 `.msgp`，右侧实时查看 7 通道位宽与字节分布。
- **「评测」**：在模拟弱网带宽（`300 KB/s`、`500 KB/s`、`1.0 MB/s`）下实时对比“整包下载”与“MSGP 前缀按层解码”，支持五开关在线消融重编码与三场景 RD 曲线查看。
- **「交付」**：导出选中版本的 `.mesongs` / `.ply`、生成零 CDN 离线 `.html` 网页，以及通过局域网二维码打开 `/mobile` 手机拍照/录视频端。

| 快捷键 | 功能说明 | 快捷键 | 功能说明 |
| :---: | :--- | :---: | :--- |
| `F` | 切换专注演示全屏视图 | `1` / `2` / `3` / `4` | 切换 原色 / 椭球 / 剪枝 / 误差 图层 |
| `S` | 开启或暂停卷帘自动扫描 | `0` | 一键复位相机视角 |
| `空格 (Space)` | 固定或恢复双放大镜采样位置 | `←` / `→` | 切换预设参考相机机位 |
| `Ctrl+Z` / `Ctrl+Y` | 几何编辑撤销 / 重做（最近 8 步） | `Esc` | 关闭弹出的实验结果弹窗 |

---

## 6. 测试验证与实验复现

运行以下脚本可在本地复现全部单元测试、端到端接口检查、三场景对比与离线回放文件生成（若启动端口非 `8080`，请将 `--port` 改为启动控制台显示的端口号）：

```powershell
# 1. 编解码核心逻辑确定性单元测试（6 项全覆盖：RAHT 正交守恒、位打包、ILP、渐进截断、SOR/ROI 对齐）
.\.venv\Scripts\python.exe tests/test_codec_sanity.py

# 2. 全栈 Web 接口、撤销栈、文件下载与创作流程端到端测试
.\.venv\Scripts\python.exe tests/test_web_e2e.py --skip-figure

# 3. 限体积九组主实验复测、误差权重配对消融与离线回放重建（需本地服务处于运行状态）
.\.venv\Scripts\python.exe scripts/check_adaptive.py --port 8080
.\.venv\Scripts\python.exe scripts/build_adaptive_replay.py --port 8080
.\.venv\Scripts\python.exe scripts/build_roi_replay.py --port 8080
.\.venv\Scripts\python.exe scripts/ablate_residual.py

# 4. 三场景全量率失真曲线与 v2/v3 架构组图生成
.\.venv\Scripts\python.exe scripts/run_full_experiments.py
```

---

## 7. 项目目录结构

```text
LiteGS-Studio/
├── litegs/
│   ├── codec/
│   │   ├── importance.py          # 双通道梯度探针 + 三维 k-NN 局部曲率显著性
│   │   ├── transforms.py          # Morton 八叉树、半球规范化欧拉角、正交 RAHT
│   │   ├── quantizer.py           # 1..16 bit 紧凑位打包、边缘/ROI 混合量化、GPU shN VQ
│   │   ├── size_planner.py        # 0-1 整数线性规划 (ILP) 目标体积分配器
│   │   ├── finetune.py            # 冻结几何/码本的量化感知补偿微调
│   │   ├── bitstream.py           # .mesongs (MSGS v1) 独立编解码器与 ROI 顺序对齐
│   │   └── progressive.py         # .msgp (MSGP v2) 三层不交并前缀可截断渐进编解码器
│   ├── web/
│   │   ├── server.py              # FastAPI 主服务（五合一工作台、移动联动与自动选口启动）
│   │   ├── adaptive.py            # v3.1 限体积与背景失真双约束选区自适应保护引擎
│   │   ├── roi_trial.py           # 等点数控制实验与 ROI 区域指标统计
│   │   ├── html_exporter.py       # 零 CDN 依赖 L0→L2 渐进 WebGL2 单文件导出器
│   │   ├── video_exporter.py      # GPU 360° 动态卷帘对比 MP4 / GIF 渲染器
│   │   └── static/                # desktop.html, mobile.html, studio.css/js, workspace.js, camera.js
│   ├── scene_editor.py            # SOR 统计去噪、RGB+ED 深度反投影选区与 3D 表面锚点标签
│   ├── creator.py                 # 短视频抗模糊挑帧、增量 SfM+深度融合实时生长、外源 PLY 导入
│   ├── single_photo_3dgs.py       # 进程内 GPU YOLO26n-depth 推理与各向异性 3DGS 生成
│   ├── experiments/plotting.py    # 出版级 300 DPI 系统架构图与实验图表绘制
│   ├── data_utils.py              # COLMAP 二进制解析与多相机去畸变
│   ├── ply_io.py                  # 通用 3DGS/彩色点云 PLY 读写（支持部分阶 SH 与多标量类型）
│   └── trainer.py                 # GPU 3DGS 基准训练与评测工具
├── scripts/
│   ├── prepare_datasets.py        # 准备 Poster_HD、Dozer_HD、Bonsai_HD 与内置环绕示例视频
│   ├── train_baselines.py         # 训练三场景基准 3DGS 模型
│   ├── check_adaptive.py          # 九组限体积复测与真实字节核对
│   ├── ablate_residual.py         # 误差权重 vs 可见度权重配对消融
│   ├── build_adaptive_replay.py   # 生成限体积实验静态离线回放 HTML
│   ├── build_roi_replay.py        # 生成等点数实验静态离线回放 HTML
│   ├── run_full_experiments.py    # 运行三场景全量对比与专项实验
│   ├── import_custom_scene.py     # 多视角照片命令行一键建模与导入脚本
│   ├── build_final_report.py      # 课程设计论文报告自动排版脚本
│   └── audit_compliance.py        # 虚拟环境隔离与成果合规性自动校验
├── tests/
│   ├── test_codec_sanity.py       # 6 项核心编解码与 ROI 索引对齐单元测试
│   └── test_web_e2e.py            # Web 工作台全链路集成测试
├── assets/                        # 实验 CSV、实测图表、演示动图与免显卡静态回放 HTML
├── 答辩现场手册.md                  # 五分钟现场演示路线、快捷键与 QA 应对手册
├── 算法与实验.md                    # 核心公式推导、实验口径定义与可复现说明
├── 启动交互展台.bat                # Windows 一键启动服务与浏览器助手
├── requirements.txt               # Python 运行依赖清单
└── LICENSE                        # MIT 开源许可证
```

---

## 8. 参考文献与致谢

- **3DGS**: Kerbl B, Kopanas G, Leimkühler T, et al. *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. ACM Transactions on Graphics (SIGGRAPH), 2023.
- **MesonGS**: Xie S, Zhang W, Tang C, et al. *MesonGS: Post-training Compression of 3D Gaussians via Efficient Attribute Transformation*. ECCV, 2024.
- **SizeGS**: Xie S, Liu J, Zhang W, et al. *SizeGS: Size-aware Compression of 3D Gaussian Splatting via Mixed Integer Programming*. ACM MM, 2025.
- **AIVS (3D Curvature Saliency)**: Lv C, Lin W, Zhao B. *Approximate Intrinsic Voxel Structure for Point Cloud Simplification*. IEEE Transactions on Image Processing, 2021.
- **Mip-NeRF 360 Dataset**: Barron J T, Mildenhall B, Verbin D, et al. *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*. CVPR, 2022.
- **gsplat**: Ye V, Li R, Kerr J, et al. *gsplat: An Open-Source Library for Gaussian Splatting*. JMLR, 2025.

本项目基于 [MIT License](LICENSE) 开源。
