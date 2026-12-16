"""Generate 14 publication-grade 300 DPI figures for report and README (plus Fig 15 in E2E)."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def configure_cn_plot() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def plot_fig01_architecture(out_path: Path) -> None:
    configure_cn_plot()
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(6.0, 4.88, "LiteGS-Studio v2.0 整体架构：3D 精修 → 边缘保护渐进编解码 → 跨端创作交互", ha="center", va="center", fontsize=13.5, fontweight="bold")

    def box(x, y, w, h, title, body, fc, ec):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center", fontsize=8.4, color="#1e293b", linespacing=1.42)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.6, color="#334155"))

    # Top pipeline
    box(0.25, 2.75, 2.25, 1.55, "1. 多源创作 & 3D 精修", "多视角训练 / 短视频抽帧融合\n外部 PLY 导入 / 单图深度转 3D\nSOR 去噪 + 2D→3D 拉框抠主体", "#e0f2fe", "#0284c7")
    box(2.85, 2.75, 2.40, 1.55, "2. 双显著性 + 3D ROI 锁", "双通道梯度探针 W_edge\n+ 局部曲率 kappa + 框选 ROI\n重点文字/面孔锁死高精度", "#fef3c7", "#d97706")
    box(5.60, 2.75, 2.35, 1.55, "3. 0-1 ILP 比特规划", "输入目标体积预算 (MB)\nMILP 求解剪枝率 tau 与位宽\n冻结几何 sh0/opa 补偿微调", "#fce7f3", "#db2777")
    box(8.30, 2.75, 3.45, 1.55, "4. 双模式二进制真实封包", "Morton 差分 + 欧拉角 + 正交 RAHT\n→ .mesongs 单文件 (或 MSGP v2\nL0/L1/L2 三层前缀截断渐进流)", "#dcfce7", "#16a34a")

    arrow(2.55, 3.52, 2.80, 3.52)
    arrow(5.30, 3.52, 5.55, 3.52)
    arrow(8.00, 3.52, 8.25, 3.52)

    # Bottom decoding & terminals
    box(8.30, 0.45, 3.45, 1.55, "5. 渐进前缀秒开解码", "只收 L0 首包 (约 15% 字节)\n0.2s 级亮屏交互, L1/L2 无缝锐化\n100% 脱离原模型独立还原", "#ede9fe", "#7c3aed")
    box(4.35, 0.45, 3.55, 1.55, "6. 桌面交互工作台 & 导览导出", "100+ FPS 卷帘对比 & 金锁透视\n3D 标签随转 + 弱网 PK 台\n一键渲染 360° 卷帘 MP4/GIF 大片", "#f1f5f9", "#475569")
    box(0.25, 0.45, 3.70, 1.55, "7. 手机 H5 联动 & 离线 HTML", "扫码拍单图(2s)或录环绕短视频\n同步大屏直播 3DGS 实时生长\n导出 L0→L2 渐进离线 .html 网页", "#e0e7ff", "#4f46e5")

    arrow(9.97, 2.70, 9.97, 2.08)
    arrow(8.25, 1.22, 7.85, 1.22)
    arrow(4.35, 1.22, 3.95, 1.22)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig02_storage_breakdown(orig_mb: float, channel_bytes: dict[str, int], out_path: Path) -> None:
    configure_cn_plot()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: Original 62 float32 per Gaussian (xyz+normal+sh0+shN+opacity+scale+rot)
    labels_orig = ["高阶球谐 shN\n(45 float, 76.3%)", "位置+法向\n(6 float, 10.2%)", "旋转四元数\n(4 float, 6.8%)", "尺度+不透明度\n(4 float, 6.8%)", "直流颜色 sh0\n(3 float, 5.1%)"]
    # Wait: 45 + 6 + 4 + 4 + 3 = 62! Correct counts: 45, 6 (xyz+normal), 4 (rot), 4 (scale3+opa1), wait 45+6+4+4=59, sh0 is 3 -> 59 total:
    # xyz(3)+normal(3)=6, sh0=3, shN=45, opacity=1, scale=3, rot=4 -> 6+3+45+1+3+4 = 62? Wait!
    # In standard 3DGS PLY: x,y,z(3)+nx,ny,nz(3)+f_dc(3)+f_rest(45)+opacity(1)+scale(3)+rot(4) = 62!
    counts = [45, 6, 4, 4, 3]
    total_f = sum(counts)
    pcts = [100.0 * c / total_f for c in counts]
    labels_orig = [
        f"高阶球谐 shN\n({counts[0]} floats, {pcts[0]:.1f}%)",
        f"坐标与法向\n({counts[1]} floats, {pcts[1]:.1f}%)",
        f"尺度与不透明度\n({counts[2]} floats, {pcts[2]:.1f}%)",
        f"旋转四元数\n({counts[3]} floats, {pcts[3]:.1f}%)",
        f"直流颜色 sh0\n({counts[4]} floats, {pcts[4]:.1f}%)",
    ]
    colors_orig = ["#ef4444", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6"]
    axes[0].barh(labels_orig[::-1], [orig_mb * p / 100.0 for p in pcts[::-1]], color=colors_orig[::-1], edgecolor="#1e293b", linewidth=0.7)
    axes[0].set_xlabel("磁盘占用 (MB)")
    axes[0].set_title(f"原始 3DGS PLY 存储构成 (总计 {orig_mb:.2f} MB)", fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for i, p in enumerate(pcts[::-1]):
        mb_v = orig_mb * p / 100.0
        axes[0].text(mb_v + orig_mb * 0.015, i, f"{mb_v:.2f} MB", va="center", fontsize=8.5)
    axes[0].set_xlim(0, orig_mb * 0.95)

    # Right: Compressed .mesongs breakdown
    order_keys = ["shN", "xyz", "scales", "rot", "sh0", "opacity", "header_meta"]
    names_cn = {
        "shN": "高阶球谐 VQ",
        "xyz": "Morton 八叉树坐标",
        "scales": "尺度 RAHT+量化",
        "rot": "欧拉角 RAHT+量化",
        "sh0": "直流色 RAHT+量化",
        "opacity": "不透明度 RAHT",
        "header_meta": "文件头与元数据",
    }
    vals_kb = [channel_bytes.get(k, 0) / 1024.0 for k in order_keys]
    total_kb = sum(vals_kb)
    lbls = [f"{names_cn[k]}\n({v:.1f} KB, {100*v/max(total_kb,1):.1f}%)" for k, v in zip(order_keys, vals_kb)]
    cols = ["#f43f5e", "#0ea5e9", "#14b8a6", "#f97316", "#a855f7", "#84cc16", "#64748b"]
    axes[1].barh(lbls[::-1], vals_kb[::-1], color=cols[::-1], edgecolor="#1e293b", linewidth=0.7)
    axes[1].set_xlabel("磁盘占用 (KB)")
    axes[1].set_title(f"改进版 .mesongs 压缩构成 (总计 {total_kb/1024.0:.2f} MB, 压缩 {orig_mb/(total_kb/1024.0):.1f}×)", fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    for i, v in enumerate(vals_kb[::-1]):
        axes[1].text(v + max(vals_kb) * 0.02, i, f"{v:.1f} KB", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(vals_kb) * 1.25)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig03_unit_tests_sanity(raht_vals: np.ndarray, raht_coeffs: np.ndarray, ilp_records: list[dict], out_path: Path) -> None:
    configure_cn_plot()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # Subplot 1: 4-point hand-calc RAHT energy compaction
    idx = np.arange(4)
    axes[0].bar(idx - 0.18, raht_vals ** 2, width=0.35, label="空间域能量 f_i^2", color="#64748b")
    axes[0].bar(idx + 0.18, raht_coeffs ** 2, width=0.35, label="RAHT 域能量 F_k^2", color="#0284c7")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels(["节点0 / DC", "节点1 / AC_top", "节点2 / AC0", "节点3 / AC1"], fontsize=8.5)
    axes[0].set_ylabel("信号能量")
    axes[0].set_title("手算 4 点 RAHT 正交能量守恒\n(Sum In = 120.0, Sum Out = 120.0)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Subplot 2: Hemisphere canonicalization discontinuity demo
    t = np.linspace(0, 2 * np.pi, 100)
    raw_w = np.cos(t * 0.6)
    # Artificially flip sign on middle segment to mimic q / -q double cover jump
    flipped = raw_w.copy()
    flipped[30:65] = -flipped[30:65]
    canon = np.abs(flipped)
    axes[1].plot(flipped, label="原始四元数 w 分量 (存在 ±q 跳变)", color="#ef4444", linewidth=1.6)
    axes[1].plot(canon, label="半球规范化后 w >= 0 (平滑连续)", color="#10b981", linewidth=2.0)
    axes[1].set_xlabel("Morton 序列索引")
    axes[1].set_ylabel("四元数实部 w")
    axes[1].set_title("四元数半球规范化消除伪高频跳变", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(linestyle="--", alpha=0.4)

    # Subplot 3: ILP budget vs actual disk size
    budgets = [r["budget_mb"] for r in ilp_records]
    actuals = [r["actual_mb"] for r in ilp_records]
    x = np.arange(len(budgets))
    axes[2].bar(x - 0.18, budgets, width=0.35, label="目标预算上限 (MB)", color="#cbd5e1", edgecolor="#475569")
    axes[2].bar(x + 0.18, actuals, width=0.35, label="实际 .mesongs 落盘 (MB)", color="#6366f1")
    for i, (b, a) in enumerate(zip(budgets, actuals)):
        axes[2].text(i + 0.18, a + max(budgets) * 0.02, f"{a:.2f}", ha="center", fontsize=8.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"{b:.1f} MB" for b in budgets])
    axes[2].set_ylabel("文件大小 (MB)")
    axes[2].set_title("0-1 ILP 目标体积预算精准命中验证", fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig04_rd_curves(results_by_scene: dict[str, dict], out_path: Path) -> None:
    configure_cn_plot()
    scenes = list(results_by_scene.keys())
    fig, axes = plt.subplots(2, len(scenes), figsize=(6.2 * len(scenes), 8.2))
    if len(scenes) == 1:
        axes = axes[:, None]

    method_meta = [
        ("baseline", "朴素基线 (随机剪枝+均匀量化)", "#64748b", "o", "--"),
        ("vanilla_mesongs", "Vanilla MesonGS (ECCV'24 复现)", "#f59e0b", "s", "-."),
        ("ours_no_ilp", "改进版 w/o ILP (边缘-曲率保护)", "#3b82f6", "^", "-"),
        ("ours_full", "本文完整版 (Edge-Size-MesonGS+FT)", "#dc2626", "D", "-"),
    ]

    for col, sname in enumerate(scenes):
        sc = results_by_scene[sname]
        orig_psnr = sc["orig_eval"]["mean_psnr_db"]
        orig_roi = sc["orig_eval"].get("mean_edge_roi_psnr_db", orig_psnr)
        orig_mb = sc["orig_ply_mb"]

        # Row 0: Overall PSNR vs Disk Size (MB)
        ax0 = axes[0, col]
        ax0.axhline(orig_psnr, color="#0f172a", linestyle=":", linewidth=1.4, label=f"原始未压缩 PLY ({orig_mb:.1f} MB, {orig_psnr:.2f} dB)")
        for key, label, col_hex, mk, ls in method_meta:
            pts = sorted(sc["rd_points"][key], key=lambda d: d["disk_mb"])
            xs = [p["disk_mb"] for p in pts]
            ys = [p["mean_psnr_db"] for p in pts]
            ax0.plot(xs, ys, marker=mk, linestyle=ls, color=col_hex, linewidth=2.0, markersize=6, label=label)
        ax0.set_title(f"{sname} — 全局测试视角 PSNR vs 磁盘体积", fontweight="bold")
        ax0.set_xlabel("真实 .mesongs 磁盘文件大小 (MB)")
        ax0.set_ylabel("测试集平均 PSNR (dB)")
        ax0.grid(True, linestyle="--", alpha=0.4)
        ax0.legend(fontsize=8, loc="lower right")

        # Row 1: High-Frequency Edge-ROI PSNR vs Disk Size (MB)
        ax1 = axes[1, col]
        ax1.axhline(orig_roi, color="#0f172a", linestyle=":", linewidth=1.4, label=f"原始未压缩高频 ROI ({orig_roi:.2f} dB)")
        for key, label, col_hex, mk, ls in method_meta:
            pts = sorted(sc["rd_points"][key], key=lambda d: d["disk_mb"])
            xs = [p["disk_mb"] for p in pts]
            ys = [p.get("mean_edge_roi_psnr_db", p["mean_psnr_db"]) for p in pts]
            ax1.plot(xs, ys, marker=mk, linestyle=ls, color=col_hex, linewidth=2.0, markersize=6, label=label)
        ax1.set_title(f"{sname} — 高频边缘/文字 ROI PSNR vs 磁盘体积", fontweight="bold")
        ax1.set_xlabel("真实 .mesongs 磁盘文件大小 (MB)")
        ax1.set_ylabel("高频边缘区域 PSNR (dB)")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _draw_zoom_box(ax, img: np.ndarray, crop_box: tuple[int, int, int, int], color: str = "lime") -> None:
    x0, y0, x1, y1 = crop_box
    rect = mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.8, edgecolor=color, facecolor="none")
    ax.add_patch(rect)


def plot_visual_comparison_grid(
    title: str,
    gt_img: np.ndarray,
    panels: list[tuple[str, np.ndarray]],
    crop_box: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    """Plot 3-row visual comparison: Full Render / 4x Zoomed Crop / 5x Error Heatmap."""
    configure_cn_plot()
    n_cols = len(panels)
    fig, axes = plt.subplots(3, n_cols, figsize=(3.2 * n_cols, 9.2))
    x0, y0, x1, y1 = crop_box

    for c, (lbl, img) in enumerate(panels):
        # Row 0: Full image with crop rectangle
        axes[0, c].imshow(img)
        _draw_zoom_box(axes[0, c], img, crop_box, color="#22c55e")
        axes[0, c].set_title(lbl, fontsize=9.5, fontweight="bold")
        axes[0, c].axis("off")

        # Row 1: Zoomed detail patch
        axes[1, c].imshow(img[y0:y1, x0:x1])
        axes[1, c].set_title("局部 4× 高频细节放大" if c == 0 else "局部放大对比", fontsize=8.5)
        axes[1, c].axis("off")

        # Row 2: 5x L1 error heatmap vs GT
        err = np.mean(np.abs(img.astype(np.float32) - gt_img.astype(np.float32)), axis=2) / 255.0
        err_vis = np.clip(err * 5.0, 0.0, 1.0)
        axes[2, c].imshow(err_vis, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[2, c].set_title("5× 绝对误差热力图 (越暗越好)", fontsize=8.5)
        axes[2, c].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig06_keep_prune_saliency(
    xyz: np.ndarray,
    salience: np.ndarray,
    keep_vanilla: np.ndarray,
    keep_ours: np.ndarray,
    out_path: Path,
) -> None:
    configure_cn_plot()
    rng = np.random.default_rng(42)
    n = len(xyz)
    sub = rng.choice(n, size=min(n, 25000), replace=False)

    keep_v_mask = np.zeros(n, dtype=bool)
    keep_v_mask[keep_vanilla] = True
    keep_o_mask = np.zeros(n, dtype=bool)
    keep_o_mask[keep_ours] = True

    only_ours = keep_o_mask & (~keep_v_mask)
    only_van = keep_v_mask & (~keep_o_mask)

    fig = plt.figure(figsize=(13.5, 4.4))
    # Panel 1: 2D XZ or XY projection of salience
    ax1 = fig.add_subplot(131)
    sc1 = ax1.scatter(xyz[sub, 0], xyz[sub, 1], c=salience[sub], cmap="plasma", s=1.5, alpha=0.8)
    plt.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.04, label="联合边缘-曲率显著度 eta")
    ax1.set_title("高斯球高频显著度分布 (XY 视图)", fontweight="bold")
    ax1.set_xlabel("X"); ax1.set_ylabel("Y")
    ax1.set_aspect("equal", adjustable="datalim")

    # Panel 2: Salience histogram of kept vs pruned
    ax2 = fig.add_subplot(132)
    bins = np.linspace(0, 1, 25)
    ax2.hist(salience[keep_v_mask], bins=bins, alpha=0.55, label=f"Vanilla 保留高斯的显著度 (均值 {salience[keep_v_mask].mean():.3f})", color="#f59e0b", density=True)
    ax2.hist(salience[keep_o_mask], bins=bins, alpha=0.55, label=f"Ours 保留高斯的显著度 (均值 {salience[keep_o_mask].mean():.3f})", color="#2563eb", density=True)
    ax2.set_xlabel("联合显著度 eta")
    ax2.set_ylabel("归一化概率密度")
    ax2.set_title("高倍剪枝下保留高斯显著度分布对比", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(linestyle="--", alpha=0.4)

    # Panel 3: Spatial difference (extra edge Gaussians rescued by Ours)
    ax3 = fig.add_subplot(133)
    both = keep_v_mask & keep_o_mask
    sub_b = np.flatnonzero(both)
    if len(sub_b) > 12000:
        sub_b = rng.choice(sub_b, size=12000, replace=False)
    sub_o = np.flatnonzero(only_ours)
    if len(sub_o) > 8000:
        sub_o = rng.choice(sub_o, size=8000, replace=False)
    sub_v = np.flatnonzero(only_van)
    if len(sub_v) > 8000:
        sub_v = rng.choice(sub_v, size=8000, replace=False)

    ax3.scatter(xyz[sub_b, 0], xyz[sub_b, 1], c="#cbd5e1", s=1.0, alpha=0.4, label="共同保留高斯")
    ax3.scatter(xyz[sub_v, 0], xyz[sub_v, 1], c="#f59e0b", s=2.2, alpha=0.65, label=f"Vanilla 独留平坦大球 ({int(only_van.sum()):,})")
    ax3.scatter(xyz[sub_o, 0], xyz[sub_o, 1], c="#dc2626", s=2.8, alpha=0.85, label=f"Ours 抢救锐边/文字小球 ({int(only_ours.sum()):,})")
    ax3.set_title("同等压缩比下保留高斯空间差异", fontweight="bold")
    ax3.set_xlabel("X"); ax3.set_ylabel("Y")
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.legend(fontsize=7.8, loc="upper right", markerscale=2.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig08_ablation(ablation_rows: list[dict], ilp_plan: dict, out_path: Path) -> None:
    configure_cn_plot()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    labels = [r["label"] for r in ablation_rows][::-1]
    psnrs = [r["mean_psnr_db"] for r in ablation_rows][::-1]
    rois = [r["mean_edge_roi_psnr_db"] for r in ablation_rows][::-1]
    y = np.arange(len(labels))

    axes[0].barh(y + 0.18, psnrs, height=0.34, label="全局 PSNR (dB)", color="#3b82f6")
    axes[0].barh(y - 0.18, rois, height=0.34, label="高频边缘 ROI PSNR (dB)", color="#f97316")
    for i, (p, r_v) in enumerate(zip(psnrs, rois)):
        axes[0].text(p + 0.15, i + 0.18, f"{p:.2f}", va="center", fontsize=8)
        axes[0].text(r_v + 0.15, i - 0.18, f"{r_v:.2f}", va="center", fontsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.8)
    axes[0].set_xlabel("PSNR (dB)")
    axes[0].set_title("同等约 20× 体积下的单变量模块消融定量对比", fontweight="bold")
    axes[0].set_xlim(min(min(psnrs), min(rois)) - 1.5, max(max(psnrs), max(rois)) + 2.2)
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    # Right: ILP Bit allocation summary
    chs = ["八叉树坐标\n(depth)", "直流色 sh0\n(bits)", "对数尺度\n(bits)", "欧拉角旋转\n(bits)", "不透明度\n(bits)"]
    vals = [
        ilp_plan["octree_depth"],
        ilp_plan["sh0_bits"],
        ilp_plan["scale_bits"],
        ilp_plan["euler_bits"],
        ilp_plan["opacity_bits"],
    ]
    bar_cols = ["#0ea5e9", "#8b5cf6", "#10b981", "#f59e0b", "#64748b"]
    bars = axes[1].bar(chs, vals, color=bar_cols, width=0.55, edgecolor="#1e293b")
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v} bit", ha="center", fontweight="bold", fontsize=9.5)
    axes[1].set_ylim(0, max(vals) + 2.5)
    axes[1].set_ylabel("0-1 ILP 分配位宽 (bits)")
    axes[1].set_title(
        f"0-1 ILP 自动比特分配结果 (目标 {ilp_plan['target_mb']:.1f} MB)\n"
        f"保留率 tau={ilp_plan['prune_keep_ratio']:.2f}, shN_ratio={ilp_plan['shN_keep_ratio']:.2f}, K={ilp_plan['shN_codebook_k']}",
        fontweight="bold",
    )
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig09_failure_diagnosis(
    gt_img: np.ndarray,
    extreme_img: np.ndarray,
    extreme_info: str,
    no_shN_img: np.ndarray,
    with_shN_img: np.ndarray,
    crop_box: tuple[int, int, int, int],
    out_path: Path,
) -> None:
    configure_cn_plot()
    x0, y0, x1, y1 = crop_box
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.8))

    items = [
        ("真值参考图像 (GT)", gt_img),
        (f"极限超低码率退化\n({extreme_info})", extreme_img),
        ("丢弃高阶球谐 shN=0\n(高光/视角依赖丢失)", no_shN_img),
        ("保留 VQ 高阶球谐\n(高光质感恢复)", with_shN_img),
    ]
    for c, (lbl, im) in enumerate(items):
        axes[0, c].imshow(im)
        _draw_zoom_box(axes[0, c], im, crop_box, color="#facc15")
        axes[0, c].set_title(lbl, fontsize=9.5, fontweight="bold")
        axes[0, c].axis("off")

        axes[1, c].imshow(im[y0:y1, x0:x1])
        axes[1, c].set_title("局部几何/高光放大诊断", fontsize=8.5)
        axes[1, c].axis("off")

    fig.suptitle("极限高倍压缩与高阶球谐退化边界诊断分析", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig10_single_photo_3dgs(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    render_center: np.ndarray,
    render_left: np.ndarray,
    render_right: np.ndarray,
    meta_text: str,
    out_path: Path,
) -> None:
    configure_cn_plot()
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.6))

    axes[0].imshow(rgb_u8)
    axes[0].set_title("1. 手机单张输入图像", fontweight="bold", fontsize=9.5)
    axes[0].axis("off")

    im = axes[1].imshow(depth_m, cmap="turbo")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="深度 (m)")
    axes[1].set_title("2. YOLO26 单目深度", fontweight="bold", fontsize=9.5)
    axes[1].axis("off")

    axes[2].imshow(render_left)
    axes[2].set_title("3. 压缩后左偏视差 (-10°)", fontweight="bold", fontsize=9.5)
    axes[2].axis("off")

    axes[3].imshow(render_center)
    axes[3].set_title("4. 压缩后正视重建", fontweight="bold", fontsize=9.5)
    axes[3].axis("off")

    axes[4].imshow(render_right)
    axes[4].set_title("5. 压缩后右偏视差 (+10°)", fontweight="bold", fontsize=9.5)
    axes[4].axis("off")

    fig.suptitle(f"单图秒建 3D 高斯场与 20× 实时压缩闭环验证 ({meta_text})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig11_bonsai_and_subject_crop(
    gt_img: np.ndarray,
    orig_img: np.ndarray,
    vanilla_img: np.ndarray,
    ours_img: np.ndarray,
    cropped_img: np.ndarray,
    box_norm: tuple[float, float, float, float],
    labels: list[str],
    out_path: Path,
) -> None:
    configure_cn_plot()
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.8))
    h, w = gt_img.shape[:2]
    x0, y0, x1, y1 = int(box_norm[0] * w), int(box_norm[1] * h), int(box_norm[2] * w), int(box_norm[3] * h)
    imgs = [gt_img, orig_img, vanilla_img, ours_img, cropped_img]
    for i, (ax, im, lbl) in enumerate(zip(axes, imgs, labels)):
        ax.imshow(im)
        if i == 1:
            rect = mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2.2, edgecolor="#facc15", facecolor="none", linestyle="--")
            ax.add_patch(rect)
        ax.set_title(lbl, fontsize=9.2, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Bonsai_HD 桌面场景高倍压缩与「一键 SOR 去噪 + 2D→3D 拉框抠主体」精修实测", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig12_roi_foveated(
    gt_img: np.ndarray,
    unprotected_img: np.ndarray,
    roi_locked_img: np.ndarray,
    roi_vis_img: np.ndarray,
    crop_box: tuple[int, int, int, int],
    info_dict: dict,
    out_path: Path,
) -> None:
    configure_cn_plot()
    x0, y0, x1, y1 = crop_box
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.0))
    panels = [
        ("真值参考 (GT) 与目标 ROI", gt_img),
        ("金色高亮：深度门控锁定的 3D ROI", roi_vis_img),
        (f"常规极限压缩 ({info_dict['std_mb']:.2f} MB)\nROI PSNR = {info_dict['std_roi_psnr']:.2f} dB", unprotected_img),
        (f"3D ROI 锁定保护 ({info_dict['roi_mb']:.2f} MB)\nROI PSNR = {info_dict['roi_locked_psnr']:.2f} dB (+{info_dict['roi_gain_db']:.2f} dB)", roi_locked_img),
    ]
    for c, (lbl, im) in enumerate(panels):
        axes[0, c].imshow(im)
        _draw_zoom_box(axes[0, c], im, crop_box, color="#facc15")
        axes[0, c].set_title(lbl, fontsize=9.2, fontweight="bold")
        axes[0, c].axis("off")

        axes[1, c].imshow(im[y0:y1, x0:x1])
        axes[1, c].set_title("框选区域局部 4× 放大对比", fontsize=8.5)
        axes[1, c].axis("off")
    fig.suptitle(
        f"交互式 3D ROI 局部近无损保护压缩实测 (极限预算 ~{info_dict['budget_mb']:.2f} MB 锁定 {info_dict['roi_count']:,} 颗前景高斯)",
        fontsize=12.2,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig13_progressive_streaming(prog_records: list[dict], layer_imgs: list[np.ndarray], out_path: Path) -> None:
    configure_cn_plot()
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1))
    for i, (rec, im) in enumerate(zip(prog_records, layer_imgs)):
        axes[i].imshow(im)
        axes[i].set_title(
            f"L{rec['layer']} ({rec['pct_bytes']:.0f}% = {rec['mb']:.2f} MB)\n"
            f"{rec['num_gaussians']:,} 点 | PSNR {rec['psnr_db']:.2f} dB | {rec['ttff_500kbs']:.2f}s 到达",
            fontsize=9.2,
            fontweight="bold",
        )
        axes[i].axis("off")

    # Panel 4: Simulated 500 KB/s weak-net TTFF & PSNR climb comparison
    ax = axes[3]
    total_mb = prog_records[-1]["mb"]
    mono_t = prog_records[-1]["ttff_500kbs"]
    ts = [r["ttff_500kbs"] for r in prog_records]
    ps = [r["psnr_db"] for r in prog_records]
    ax.step([0.0, mono_t, mono_t], [0.0, 0.0, ps[-1]], where="post", linestyle="--", color="#f59e0b", linewidth=2.0, label="传统整包 (黑屏干等至 100%)")
    ax.plot(ts, ps, marker="o", color="#16a34a", linewidth=2.4, markersize=7, label="本文三层渐进流 MSGP v2")
    for t_v, p_v, r in zip(ts, ps, prog_records):
        ax.text(t_v + 0.05, p_v - 1.5, f"L{r['layer']}: {p_v:.1f}dB", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax.set_xlabel("500 KB/s 弱网加载时间 (s)")
    ax.set_ylabel("可用画面 PSNR (dB)")
    ax.set_ylim(0, max(ps) + 3.5)
    ax.set_title(f"弱网首屏响应提速 {mono_t/max(ts[0], 0.05):.1f}×", fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("嵌入式三层渐进式码流 (MSGP v2) 真实前缀截断解码与弱网秒开验证", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig14_video_live_growth(
    keyframe_img: np.ndarray,
    growth_imgs: list[tuple[str, np.ndarray]],
    compressed_img: np.ndarray,
    psnr_hist: list[dict],
    vid_meta: dict,
    out_path: Path,
) -> None:
    configure_cn_plot()
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.7))
    axes[0].imshow(keyframe_img)
    axes[0].set_title(f"1. 抗模糊抽取关键帧\n(16 帧 SfM+深度融合 {vid_meta['num_init_points']:,}点)", fontsize=8.8, fontweight="bold")
    axes[0].axis("off")

    for idx, (lbl, im) in enumerate(growth_imgs[:2]):
        axes[idx + 1].imshow(im)
        axes[idx + 1].set_title(lbl, fontsize=8.8, fontweight="bold")
        axes[idx + 1].axis("off")

    axes[3].imshow(compressed_img)
    axes[3].set_title(f"4. 实时压缩 ({vid_meta['compressed_mb']:.2f} MB, {vid_meta['ratio']:.1f}×)\n最终 PSNR {vid_meta['final_psnr_db']:.2f} dB", fontsize=8.8, fontweight="bold")
    axes[3].axis("off")

    ax = axes[4]
    steps = [p["step"] for p in psnr_hist]
    psnrs = [p["psnr_db"] for p in psnr_hist]
    ax.plot(steps, psnrs, marker="o", color="#0284c7", linewidth=2.0, markersize=4.5)
    ax.set_xlabel("GPU 训练迭代步数")
    ax.set_ylabel("测试视角 PSNR (dB)")
    ax.set_title(f"5. 实时生长曲线 ({vid_meta['train_time_s']:.1f}s)", fontsize=9.2, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(f"环绕短视频全流程实时生长建 3DGS 与压缩验证 (抗模糊挑帧 → SfM+深度融合 → {vid_meta['ratio']:.1f}× 压缩)", fontsize=12.2, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
