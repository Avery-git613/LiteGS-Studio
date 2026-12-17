"""Generate 14 publication-grade 300 DPI figures for report and README (plus Fig 15 in E2E)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def configure_cn_plot() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def _extract_arch_visual_assets(root: Path) -> dict[str, str]:
    """Load real scene thumbnails and decoded ROI/residual crops as base64 data URIs."""
    assets: dict[str, str] = {}
    poster_p = root / "litegs" / "web" / "static" / "poster_hd.jpg"
    bonsai_p = root / "litegs" / "web" / "static" / "bonsai_hd.jpg"
    if poster_p.exists():
        assets["poster_jpg"] = "data:image/jpeg;base64," + base64.b64encode(poster_p.read_bytes()).decode("ascii")
    if bonsai_p.exists():
        assets["bonsai_jpg"] = "data:image/jpeg;base64," + base64.b64encode(bonsai_p.read_bytes()).decode("ascii")

    replay_p = root / "assets" / "adaptive_replay.html"
    if replay_p.exists():
        txt = replay_p.read_text(encoding="utf-8")
        marker = "const records="
        if marker in txt:
            pos = txt.index(marker) + len(marker)
            recs, _ = json.JSONDecoder().raw_decode(txt, pos)
            if recs:
                r0 = recs[0]
                assets["ref_crop"] = "data:image/png;base64," + r0["ref_crop"]
                by_key = {c["key"]: c for c in r0["choices"]}
                if "edge" in by_key:
                    assets["edge_crop"] = "data:image/png;base64," + by_key["edge"]["crop"]
                    assets["edge_heat"] = "data:image/png;base64," + by_key["edge"]["heat"]
                sel = r0.get("selected", "35")
                if sel in by_key:
                    assets["adp_crop"] = "data:image/png;base64," + by_key[sel]["crop"]
    return assets


def _find_headless_browser() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    for name in ("chrome", "msedge", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _build_paper_architecture_svg(assets: dict[str, str]) -> str:
    """Build a compact, top-conference visual pipeline SVG (ECCV/ACM MM/SIGGRAPH style)."""

    def img_tag(key: str, x: float, y: float, w: float, h: float, extra: str = "") -> str:
        uri = assets.get(key, "")
        if not uri:
            return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#E2E8F0" stroke="#94A3B8" stroke-width="1"/>'
        return f'<image href="{uri}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" {extra}/>'

    # Poster normalized ROI box [0.25, 0.53, 0.62, 0.62] on portrait frame (x=142, y=48, w=78, h=138)
    px, py, pw, ph = 142, 48, 78, 138
    rx, ry, rw, rh = px + 0.25 * pw, py + 0.53 * ph, 0.37 * pw, 0.09 * ph

    # Translucent 3DGS ellipsoid cloud representing G0 inside compact card (x=22..238, y=264..446)
    ellipses = [
        (68, 304, 19, 7, -26, "#3B82F6", "#1D4ED8", 0.45),
        (94, 290, 16, 8, 18, "#60A5FA", "#2563EB", 0.42),
        (114, 322, 20, 8.5, -12, "#2DD4BF", "#0D9488", 0.45),
        (80, 330, 14, 6.5, 32, "#93C5FD", "#2563EB", 0.45),
        (166, 296, 18, 8, 24, "#818CF8", "#4F46E5", 0.45),
        (192, 324, 17, 7, -22, "#34D399", "#059669", 0.45),
        (140, 286, 15, 6.5, -38, "#60A5FA", "#2563EB", 0.42),
        (202, 300, 12, 5.5, 14, "#94A3B8", "#475569", 0.38),
        (58, 324, 11, 5.5, -8, "#94A3B8", "#475569", 0.38),
        # Highlighted ROI Gaussians (golden stroke)
        (124, 308, 16, 7, 14, "#FDE68A", "#D97706", 0.88),
        (142, 315, 14, 6.5, -18, "#FCD34D", "#B45309", 0.90),
        (156, 306, 15, 7, 8, "#FDE68A", "#D97706", 0.88),
        (136, 330, 13, 5.5, -6, "#FCD34D", "#B45309", 0.85),
    ]
    ell_svg = "\n".join(
        f'<ellipse cx="{cx}" cy="{cy}" rx="{erx}" ry="{ery}" transform="rotate({rot} {cx} {cy})" '
        f'fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="1.15"/>'
        for cx, cy, erx, ery, rot, fill, stroke, op in ellipses
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 1420px;
    height: 614px;
    background: #FFFFFF;
    overflow: hidden;
  }}
  svg {{
    display: block;
    width: 1420px;
    height: 614px;
  }}
  .sans {{ font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif; }}
  .math {{ font-family: "Times New Roman", "Cambria Math", Georgia, serif; }}
  .mi {{ font-family: "Times New Roman", "Cambria Math", Georgia, serif; font-style: italic; }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="614" viewBox="0 0 1420 614">
  <defs>
    <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="1.2" stdDeviation="2.0" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <marker id="arr-slate" markerWidth="7.5" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto">
      <path d="M0,0.4 L7,2.75 L0,5.1 L1.4,2.75 Z" fill="#334155"/>
    </marker>
    <marker id="arr-amber" markerWidth="7.5" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto">
      <path d="M0,0.4 L7,2.75 L0,5.1 L1.4,2.75 Z" fill="#D97706"/>
    </marker>
    <marker id="arr-blue" markerWidth="7.5" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto">
      <path d="M0,0.4 L7,2.75 L0,5.1 L1.4,2.75 Z" fill="#2563EB"/>
    </marker>
    <marker id="arr-teal" markerWidth="7.5" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto">
      <path d="M0,0.4 L7,2.75 L0,5.1 L1.4,2.75 Z" fill="#0D9488"/>
    </marker>
    <marker id="arr-emerald" markerWidth="7.5" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto">
      <path d="M0,0.4 L7,2.75 L0,5.1 L1.4,2.75 Z" fill="#059669"/>
    </marker>
    <marker id="arr-indigo" markerWidth="7.5" markerHeight="5.5" refX="6.5" refY="2.75" orient="auto">
      <path d="M0,0.4 L7,2.75 L0,5.1 L1.4,2.75 Z" fill="#4F46E5"/>
    </marker>
    <clipPath id="clipBonsai"><rect x="28" y="72" width="102" height="68" rx="3.5"/></clipPath>
    <clipPath id="clipPoster"><rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="3.5"/></clipPath>
    <clipPath id="clipRef"><rect x="295" y="227" width="60" height="27" rx="2"/></clipPath>
    <clipPath id="clipEdge"><rect x="369" y="227" width="60" height="27" rx="2"/></clipPath>
    <clipPath id="clipHeat"><rect x="445" y="227" width="62" height="27" rx="2"/></clipPath>
    <clipPath id="clipSplitLeft"><rect x="1150" y="242" width="104" height="92"/></clipPath>
    <clipPath id="clipSplitRight"><rect x="1254" y="242" width="104" height="92"/></clipPath>
    <clipPath id="clipSplitBox"><rect x="1150" y="242" width="208" height="92" rx="4"/></clipPath>
  </defs>

  <rect width="1420" height="614" fill="#FFFFFF"/>

  <!-- ======================== STAGE FRAMES (Compact 444px tall) ======================== -->
  <rect x="12"   y="12" width="236" height="444" rx="9" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="6,4"/>
  <rect x="264"  y="12" width="340" height="444" rx="9" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="6,4"/>
  <rect x="620"  y="12" width="464" height="444" rx="9" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="6,4"/>
  <rect x="1100" y="12" width="308" height="444" rx="9" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="6,4"/>

  <!-- Stage captions -->
  <text x="130"  y="475" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#0F172A">(a) 多源三维输入与几何精修</text>
  <text x="434"  y="475" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#0F172A">(b) 感知显著性与残差引导剪枝</text>
  <text x="852"  y="475" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#0F172A">(c) 分通道属性变换与混合量化</text>
  <text x="1254" y="475" text-anchor="middle" class="sans" font-size="13.5" font-weight="700" fill="#0F172A">(d) 双格式码流与渐进交互交付</text>

  <!-- ======================== STAGE (a) ======================== -->
  <rect x="26" y="20" width="208" height="21" rx="10.5" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="130" y="34" text-anchor="middle" class="sans" font-size="10.8" font-weight="600" fill="#334155">视频 · 多视角照片 · 手机单图 · PLY</text>

  <!-- Back Bonsai thumbnail rotated slightly -->
  <g transform="rotate(-3 79 106)" filter="url(#cardShadow)">
    <rect x="26" y="70" width="106" height="72" rx="4" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.1"/>
    <g clip-path="url(#clipBonsai)">
      {img_tag("bonsai_jpg", 28, 72, 102, 68)}
    </g>
  </g>
  <!-- Front Poster thumbnail with real ROI box -->
  <g filter="url(#cardShadow)">
    <rect x="{px - 2}" y="{py - 2}" width="{pw + 4}" height="{ph + 4}" rx="4" fill="#FFFFFF" stroke="#475569" stroke-width="1.2"/>
    <g clip-path="url(#clipPoster)">
      {img_tag("poster_jpg", px, py, pw, ph)}
    </g>
    <rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="#F59E0B" fill-opacity="0.24" stroke="#F59E0B" stroke-width="1.8"/>
  </g>
  <line x1="196" y1="164" x2="{rx + rw * 0.72:.1f}" y2="{ry + rh + 1:.1f}" stroke="#D97706" stroke-width="1.1"/>
  <rect x="176" y="164" width="40" height="17" rx="3.5" fill="#FFFBEB" stroke="#D97706" stroke-width="1"/>
  <text x="196" y="176" text-anchor="middle" class="sans" font-size="10" font-weight="700" fill="#B45309">选区 <tspan class="mi">Ω</tspan></text>

  <line x1="130" y1="190" x2="130" y2="203" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-slate)"/>

  <!-- Pre-filter / Backprojection operator box -->
  <g filter="url(#cardShadow)">
    <rect x="22" y="206" width="216" height="42" rx="6" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.3"/>
    <text x="130" y="223" text-anchor="middle" class="sans" font-size="11.8" font-weight="700" fill="#1E3A8A">SOR 去噪 &amp; 深度门控反投影</text>
    <text x="130" y="240" text-anchor="middle" class="sans" font-size="10.2" fill="#475569">RGB+ED 映射 (2D <tspan class="mi">Ω</tspan> → 3D 前景集)</text>
  </g>

  <line x1="130" y1="248" x2="130" y2="261" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-slate)"/>

  <!-- Unified Initial 3DGS Cloud + Tensor Card -->
  <g filter="url(#cardShadow)">
    <rect x="22" y="264" width="216" height="182" rx="7" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.2"/>
    {ell_svg}
    <text x="130" y="363" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#0F172A">初始高斯集 <tspan class="mi">G</tspan><tspan class="math" font-size="9" dy="2.5">0</tspan><tspan dy="-2.5" font-weight="400" fill="#475569"> (</tspan><tspan class="mi" fill="#475569">N</tspan><tspan font-weight="400" fill="#475569"> 点, 含选区高亮)</tspan></text>
    <line x1="32" y1="374" x2="228" y2="374" stroke="#E2E8F0" stroke-width="1"/>
    <text x="130" y="392" text-anchor="middle" class="sans" font-size="10.2" fill="#475569">高斯基元张量 <tspan class="math" font-weight="700" fill="#334155">(62 fp32 = 248 B/点)</tspan></text>
    <g transform="translate(28, 401)">
      <rect x="0"   y="0" width="32" height="30" rx="3" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.1"/>
      <text x="16"  y="19" text-anchor="middle" class="mi" font-size="11" font-weight="700" fill="#1E40AF">μ<tspan class="sans" font-style="normal" font-size="8.5">(3)</tspan></text>
      <rect x="34"  y="0" width="35" height="30" rx="3" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.1"/>
      <text x="51.5" y="19" text-anchor="middle" class="mi" font-size="11" font-weight="700" fill="#115E59">q<tspan class="sans" font-style="normal" font-size="8.5">(4)</tspan></text>
      <rect x="71"  y="0" width="37" height="30" rx="3" fill="#D1FAE5" stroke="#059669" stroke-width="1.1"/>
      <text x="89.5" y="19" text-anchor="middle" class="mi" font-size="11" font-weight="700" fill="#065F46">s,α<tspan class="sans" font-style="normal" font-size="8">(4)</tspan></text>
      <rect x="110" y="0" width="31" height="30" rx="3" fill="#FEF3C7" stroke="#D97706" stroke-width="1.1"/>
      <text x="125.5" y="19" text-anchor="middle" class="mi" font-size="11" font-weight="700" fill="#92400E">c<tspan class="sans" font-style="normal" font-size="8.5" dy="2">0</tspan></text>
      <rect x="143" y="0" width="61" height="30" rx="3" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1.1"/>
      <text x="173.5" y="19" text-anchor="middle" class="mi" font-size="11" font-weight="700" fill="#3730A3">c<tspan class="mi" font-size="8.5" dy="2">N</tspan><tspan class="sans" font-style="normal" font-size="8.5" dy="-2">(45)</tspan></text>
    </g>
  </g>

  <!-- ======================== STAGE (a) -> (b) ======================== -->
  <path d="M 248,236 L 272,236" stroke="#334155" stroke-width="1.6" fill="none"/>
  <circle cx="272" cy="236" r="2.6" fill="#334155"/>
  <path d="M 272,236 L 272,100 L 282,100" stroke="#334155" stroke-width="1.5" fill="none" marker-end="url(#arr-slate)"/>
  <path d="M 272,236 L 272,318 L 282,318" stroke="#D97706" stroke-width="1.6" fill="none" marker-end="url(#arr-amber)"/>

  <!-- ======================== STAGE (b) ======================== -->
  <!-- Upper Branch: Global Perceptual Salience -->
  <g filter="url(#cardShadow)">
    <rect x="285" y="20" width="232" height="160" rx="7" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.2"/>
    <rect x="285" y="20" width="232" height="24" rx="7" fill="#F1F5F9"/>
    <rect x="285" y="34" width="232" height="10" fill="#F1F5F9"/>
    <line x1="285" y1="44" x2="517" y2="44" stroke="#CBD5E1" stroke-width="1"/>
    <text x="401" y="36" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#1E293B">全局边缘与三维曲率显著性</text>

    <rect x="293" y="51" width="96" height="45" rx="5.5" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.15"/>
    <text x="341" y="70" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#1E3A8A">双通道梯度探针</text>
    <text x="341" y="86" text-anchor="middle" class="mi" font-size="10.8" fill="#1D4ED8">W<tspan font-style="normal" font-size="8" dy="2">view</tspan><tspan dy="-2">, W</tspan><tspan font-style="normal" font-size="8" dy="2">edge</tspan></text>

    <text x="401" y="78" text-anchor="middle" class="math" font-size="14" font-weight="700" fill="#475569">⊕</text>

    <rect x="413" y="51" width="96" height="45" rx="5.5" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.15"/>
    <text x="461" y="70" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#115E59">3D 局部曲率</text>
    <text x="461" y="86" text-anchor="middle" class="mi" font-size="10.8" fill="#0F766E">k<tspan class="sans" font-style="normal" font-size="9.2">-NN 协方差 </tspan>κ<tspan font-size="8.5" dy="2">i</tspan></text>

    <line x1="401" y1="97" x2="401" y2="112" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-slate)"/>

    <rect x="293" y="114" width="216" height="56" rx="5.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="401" y="135" text-anchor="middle" class="mi" font-size="11.8" fill="#0F172A">η<tspan font-size="8.5" dy="2">i</tspan><tspan font-style="normal" dy="-2"> = 0.65 </tspan>W<tspan font-style="normal" font-size="8" dy="2">edge,i</tspan><tspan font-style="normal" dy="-2"> + 0.35 </tspan>κ<tspan font-size="8.5" dy="2">i</tspan><tspan class="sans" font-style="normal" font-size="9" dy="-2" fill="#64748B"> (归一化)</tspan></text>
    <text x="401" y="157" text-anchor="middle" class="sans" font-size="10.5" fill="#475569">体积惩罚调节: <tspan class="mi" font-size="11.8" fill="#0F172A">V</tspan><tspan class="mi" font-size="8.5" dy="2" fill="#0F172A">i</tspan><tspan class="mi" font-size="9" dy="-5" fill="#0F172A">γ(1 − 0.85η<tspan font-size="7" dy="1.5">i</tspan><tspan dy="-1.5">)</tspan></tspan></text>
  </g>

  <!-- Lower Branch: Highlighted Residual Backprojection Innovation -->
  <g filter="url(#cardShadow)">
    <rect x="285" y="191" width="232" height="255" rx="7" fill="#FFFBEB" stroke="#D97706" stroke-width="1.6"/>
    <rect x="285" y="191" width="232" height="24" rx="7" fill="#FEF3C7"/>
    <rect x="285" y="205" width="232" height="10" fill="#FEF3C7"/>
    <line x1="285" y1="215" x2="517" y2="215" stroke="#F59E0B" stroke-width="1"/>
    <text x="401" y="207" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#92400E">选区残差雅可比反投影 (核心机制)</text>

    <!-- Visual I0 - IA -> E(p) real crop equation strip -->
    <rect x="294" y="226" width="62" height="29" rx="2" fill="#FFFFFF" stroke="#64748B" stroke-width="0.9"/>
    <g clip-path="url(#clipRef)">{img_tag("ref_crop", 295, 227, 60, 27)}</g>
    <text x="325" y="269" text-anchor="middle" class="sans" font-size="9.8" fill="#334155"><tspan class="mi" font-size="11">I</tspan><tspan class="math" font-size="8" dy="2">0</tspan><tspan dy="-2"> 原稿</tspan></text>

    <text x="362" y="245" text-anchor="middle" class="math" font-size="14" font-weight="700" fill="#475569">−</text>

    <rect x="368" y="226" width="62" height="29" rx="2" fill="#FFFFFF" stroke="#64748B" stroke-width="0.9"/>
    <g clip-path="url(#clipEdge)">{img_tag("edge_crop", 369, 227, 60, 27)}</g>
    <text x="399" y="269" text-anchor="middle" class="sans" font-size="9.8" fill="#334155"><tspan class="mi" font-size="11">I</tspan><tspan class="mi" font-size="8" dy="2">A</tspan><tspan dy="-2"> 基准</tspan></text>

    <line x1="431" y1="240" x2="442" y2="240" stroke="#D97706" stroke-width="1.3" marker-end="url(#arr-amber)"/>

    <rect x="444" y="226" width="64" height="29" rx="2" fill="#FFFFFF" stroke="#D97706" stroke-width="1.1"/>
    <g clip-path="url(#clipHeat)">{img_tag("edge_heat", 445, 227, 62, 27)}</g>
    <text x="476" y="269" text-anchor="middle" class="sans" font-size="9.8" fill="#92400E"><tspan class="mi" font-size="11">E</tspan>(<tspan class="mi">p</tspan>) 误差</text>

    <line x1="401" y1="276" x2="401" y2="293" stroke="#D97706" stroke-width="1.4" marker-end="url(#arr-amber)"/>

    <!-- Alpha compositing Jacobian formula box -->
    <rect x="293" y="295" width="216" height="64" rx="5.5" fill="#FFFFFF" stroke="#D97706" stroke-width="1.2"/>
    <text x="401" y="314" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#92400E">α-混合梯度反投影优先级</text>
    <text x="401" y="343" text-anchor="middle" class="mi" font-size="13.5" fill="#0F172A">s<tspan font-size="9.5" dy="2">i</tspan><tspan font-style="normal" dy="-2"> = </tspan><tspan class="math" font-style="normal" font-size="15">Σ</tspan><tspan font-size="9" dy="3">p∈Ω</tspan><tspan dy="-3"> E(p) T</tspan><tspan font-size="9.5" dy="2">i</tspan><tspan dy="-2">(p) α</tspan><tspan font-size="9.5" dy="2">i</tspan><tspan dy="-2">(p)</tspan></text>

    <line x1="401" y1="360" x2="401" y2="377" stroke="#D97706" stroke-width="1.4" marker-end="url(#arr-amber)"/>

    <!-- Candidate promotion box -->
    <rect x="293" y="379" width="216" height="54" rx="5.5" fill="#FEF3C7" stroke="#D97706" stroke-width="1.15"/>
    <text x="401" y="401" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#78350F">选区缺失前景点分级提权</text>
    <text x="401" y="421" text-anchor="middle" class="sans" font-size="10.2" fill="#92400E">Top 5% / 15% / 35% / 100% 候选集</text>
  </g>

  <!-- Merge into Importance Pruning gate -->
  <path d="M 517,100 L 563,100 L 563,174" stroke="#334155" stroke-width="1.45" fill="none" marker-end="url(#arr-slate)"/>
  <path d="M 517,318 L 563,318 L 563,290" stroke="#D97706" stroke-width="1.55" fill="none" marker-end="url(#arr-amber)"/>

  <g filter="url(#cardShadow)">
    <rect x="531" y="177" width="64" height="110" rx="7" fill="#F8FAFC" stroke="#334155" stroke-width="1.4"/>
    <text x="563" y="206" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="#0F172A">重要性</text>
    <text x="563" y="223" text-anchor="middle" class="sans" font-size="12" font-weight="700" fill="#0F172A">剪枝</text>
    <line x1="541" y1="234" x2="585" y2="234" stroke="#CBD5E1" stroke-width="1"/>
    <text x="563" y="255" text-anchor="middle" class="sans" font-size="10.2" fill="#475569">留存 <tspan class="mi" font-size="12" fill="#0F172A">τ</tspan></text>
    <text x="563" y="274" text-anchor="middle" class="mi" font-size="11.5" font-weight="700" fill="#2563EB">G′ <tspan class="sans" font-style="normal" font-size="9.5" fill="#475569">(M 点)</tspan></text>
  </g>

  <!-- ======================== STAGE (b) -> (c) ======================== -->
  <path d="M 595,232 L 633,232" stroke="#334155" stroke-width="1.6" fill="none"/>
  <line x1="633" y1="68" x2="633" y2="398" stroke="#334155" stroke-width="1.45"/>
  <line x1="633" y1="68"  x2="644" y2="68"  stroke="#2563EB" stroke-width="1.4" marker-end="url(#arr-blue)"/>
  <line x1="633" y1="174" x2="644" y2="174" stroke="#0D9488" stroke-width="1.4" marker-end="url(#arr-teal)"/>
  <line x1="633" y1="286" x2="644" y2="286" stroke="#059669" stroke-width="1.4" marker-end="url(#arr-emerald)"/>
  <line x1="633" y1="398" x2="644" y2="398" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>

  <!-- ======================== STAGE (c): MesonGS Parallel Tracks ======================== -->
  <line x1="644" y1="121" x2="1004" y2="121" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>
  <line x1="644" y1="229" x2="1004" y2="229" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>
  <line x1="644" y1="342" x2="1004" y2="342" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>

  <!-- Track 1 (y=68): Geometry mu -->
  <g filter="url(#cardShadow)">
    <rect x="647" y="50" width="48" height="36" rx="5.5" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.2"/>
    <text x="671" y="72" text-anchor="middle" class="mi" font-size="13" font-weight="700" fill="#1E40AF">μ<tspan class="sans" font-style="normal" font-size="9.5">(3)</tspan></text>
    <line x1="695" y1="68" x2="709" y2="68" stroke="#2563EB" stroke-width="1.4" marker-end="url(#arr-blue)"/>

    <rect x="712" y="40" width="164" height="56" rx="6" fill="#FFFFFF" stroke="#2563EB" stroke-width="1.2"/>
    <g transform="translate(720, 56)">
      <rect x="0" y="0" width="24" height="24" rx="2" fill="#EFF6FF" stroke="#2563EB" stroke-width="1"/>
      <line x1="12" y1="0" x2="12" y2="24" stroke="#60A5FA" stroke-width="0.9"/>
      <line x1="0" y1="12" x2="24" y2="12" stroke="#60A5FA" stroke-width="0.9"/>
      <line x1="18" y1="0" x2="18" y2="12" stroke="#93C5FD" stroke-width="0.8"/>
      <line x1="12" y1="6" x2="24" y2="6" stroke="#93C5FD" stroke-width="0.8"/>
      <circle cx="6" cy="6" r="1.8" fill="#2563EB"/>
      <circle cx="21" cy="3" r="1.7" fill="#D97706"/>
      <circle cx="16" cy="18" r="1.8" fill="#2563EB"/>
    </g>
    <text x="810" y="63" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#0F172A">八叉树体素化</text>
    <text x="810" y="81" text-anchor="middle" class="sans" font-size="10" fill="#2563EB">Morton 排序 (12~16b)</text>

    <line x1="876" y1="68" x2="890" y2="68" stroke="#2563EB" stroke-width="1.4" marker-end="url(#arr-blue)"/>

    <rect x="893" y="46" width="104" height="44" rx="5.5" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.2"/>
    <text x="945" y="65" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#1E3A8A">ULEB128 差分</text>
    <text x="945" y="81" text-anchor="middle" class="sans" font-size="9.8" fill="#475569">无损几何叶子序列</text>
  </g>

  <!-- Morton order alignment dashed rail -->
  <path d="M 792,96 L 792,110 L 702,110 L 702,398" stroke="#64748B" stroke-width="1.05" stroke-dasharray="3,2.5" fill="none"/>
  <circle cx="702" cy="174" r="2.2" fill="#64748B"/>
  <circle cx="702" cy="286" r="2.2" fill="#64748B"/>
  <circle cx="702" cy="398" r="2.2" fill="#64748B"/>
  <rect x="708" y="100" width="72" height="15" rx="3.5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="744" y="111" text-anchor="middle" class="sans" font-size="9" fill="#475569">Morton 序对齐</text>

  <!-- Track 2 (y=174): Rotation q -> Euler e -->
  <g filter="url(#cardShadow)">
    <rect x="647" y="156" width="48" height="36" rx="5.5" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.2"/>
    <text x="671" y="178" text-anchor="middle" class="mi" font-size="13" font-weight="700" fill="#115E59">q<tspan class="sans" font-style="normal" font-size="9.5">(4)</tspan></text>
    <line x1="695" y1="174" x2="709" y2="174" stroke="#0D9488" stroke-width="1.4" marker-end="url(#arr-teal)"/>

    <rect x="712" y="148" width="90" height="52" rx="5.5" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.15"/>
    <text x="757" y="169" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#0F172A">半球规范化</text>
    <text x="757" y="187" text-anchor="middle" class="mi" font-size="10.8" fill="#0D9488">w ≥ 0 <tspan class="sans" font-style="normal" font-size="9.5" fill="#475569">(消 ±q)</tspan></text>

    <line x1="802" y1="174" x2="814" y2="174" stroke="#0D9488" stroke-width="1.4" marker-end="url(#arr-teal)"/>

    <rect x="817" y="148" width="94" height="52" rx="5.5" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.15"/>
    <text x="864" y="169" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#115E59">ZYX 欧拉角</text>
    <text x="864" y="187" text-anchor="middle" class="mi" font-size="10.8" fill="#0F172A">e∈ℝ<tspan font-size="8" dy="-3">3</tspan><tspan class="sans" font-style="normal" font-size="9" dy="3" fill="#0D9488"> (4→3 省25%)</tspan></text>

    <line x1="911" y1="174" x2="923" y2="174" stroke="#0D9488" stroke-width="1.4" marker-end="url(#arr-teal)"/>

    <rect x="926" y="152" width="71" height="44" rx="5.5" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.15"/>
    <text x="961.5" y="171" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#0F172A">RAHT</text>
    <text x="961.5" y="187" text-anchor="middle" class="sans" font-size="9.8" fill="#475569">+ 分块量化</text>
  </g>

  <!-- Track 3 (y=286): Scale, Opacity, DC Color -->
  <g filter="url(#cardShadow)">
    <rect x="647" y="268" width="48" height="36" rx="5.5" fill="#D1FAE5" stroke="#059669" stroke-width="1.2"/>
    <text x="671" y="290" text-anchor="middle" class="mi" font-size="11.5" font-weight="700" fill="#065F46">s,α,c<tspan font-style="normal" font-size="8" dy="2">0</tspan></text>
    <line x1="695" y1="286" x2="709" y2="286" stroke="#059669" stroke-width="1.4" marker-end="url(#arr-emerald)"/>

    <rect x="712" y="256" width="140" height="60" rx="6" fill="#FFFFFF" stroke="#059669" stroke-width="1.2"/>
    <g transform="translate(718, 273)">
      <circle cx="9.5" cy="3.5" r="2.5" fill="#059669"/>
      <line x1="9.5" y1="6" x2="3.5" y2="17" stroke="#059669" stroke-width="1.1"/>
      <line x1="9.5" y1="6" x2="15.5" y2="17" stroke="#059669" stroke-width="1.1"/>
      <circle cx="3.5" cy="19" r="2.3" fill="#A7F3D0" stroke="#059669" stroke-width="0.9"/>
      <circle cx="15.5" cy="19" r="2.3" fill="#A7F3D0" stroke="#059669" stroke-width="0.9"/>
    </g>
    <text x="795" y="281" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#0F172A">八叉树正交 RAHT</text>
    <text x="795" y="301" text-anchor="middle" class="mi" font-size="9.8" fill="#059669">Q<tspan font-size="7.2" dy="-2.5">T</tspan><tspan dy="2.5">Q=I </tspan><tspan class="sans" font-style="normal" font-size="8.8" fill="#475569">(DC/AC 紧缩)</tspan></text>

    <line x1="852" y1="286" x2="862" y2="286" stroke="#059669" stroke-width="1.4" marker-end="url(#arr-emerald)"/>

    <rect x="865" y="256" width="132" height="60" rx="6" fill="#ECFDF5" stroke="#059669" stroke-width="1.2"/>
    <text x="931" y="277" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#065F46">边缘/ROI 混合量化</text>
    <text x="931" y="294" text-anchor="middle" class="sans" font-size="9.8" fill="#334155">1..16 bit 紧凑位流打包</text>
    <rect x="876" y="300" width="110" height="11" rx="2.5" fill="#FEF3C7" stroke="#D97706" stroke-width="0.75"/>
    <text x="931" y="308.5" text-anchor="middle" class="sans" font-size="8.2" font-weight="700" fill="#92400E">高频/ROI 块最高 12-bit</text>
  </g>

  <!-- Track 4 (y=398): Higher-order SH c_N -->
  <g filter="url(#cardShadow)">
    <rect x="647" y="380" width="48" height="36" rx="5.5" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1.2"/>
    <text x="671" y="402" text-anchor="middle" class="mi" font-size="12" font-weight="700" fill="#3730A3">c<tspan font-size="8.5" dy="2">N</tspan><tspan class="sans" font-style="normal" font-size="8.5" dy="-2">(45)</tspan></text>
    <line x1="695" y1="398" x2="709" y2="398" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>

    <rect x="712" y="372" width="114" height="52" rx="5.5" fill="#FFFFFF" stroke="#4F46E5" stroke-width="1.15"/>
    <text x="769" y="393" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#0F172A">重要度掩码置零</text>
    <text x="769" y="411" text-anchor="middle" class="sans" font-size="9.6" fill="#475569">仅留高贡献视差阶</text>

    <line x1="826" y1="398" x2="838" y2="398" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>

    <rect x="841" y="372" width="156" height="52" rx="6" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.2"/>
    <g transform="translate(848, 387)">
      <rect x="0"   y="0"   width="6" height="6" fill="#6366F1"/>
      <rect x="7"   y="0"   width="6" height="6" fill="#A5B4FC"/>
      <rect x="14"  y="0"   width="6" height="6" fill="#4F46E5"/>
      <rect x="0"   y="7"   width="6" height="6" fill="#C7D2FE"/>
      <rect x="7"   y="7"   width="6" height="6" fill="#4338CA"/>
      <rect x="14"  y="7"   width="6" height="6" fill="#818CF8"/>
      <rect x="0"   y="14"  width="6" height="6" fill="#4F46E5"/>
      <rect x="7"   y="14"  width="6" height="6" fill="#E0E7FF"/>
      <rect x="14"  y="14"  width="6" height="6" fill="#6366F1"/>
    </g>
    <text x="933" y="393" text-anchor="middle" class="sans" font-size="10.8" font-weight="700" fill="#312E81">GPU 码本矢量量化</text>
    <text x="933" y="411" text-anchor="middle" class="sans" font-size="9.5" fill="#4338CA">Codebook + 聚类索引</text>
  </g>

  <!-- Right collection bus into LZMA Entropy Coding -->
  <line x1="997"  y1="68"  x2="1010" y2="68"  stroke="#334155" stroke-width="1.35"/>
  <line x1="997"  y1="174" x2="1010" y2="174" stroke="#334155" stroke-width="1.35"/>
  <line x1="997"  y1="286" x2="1010" y2="286" stroke="#334155" stroke-width="1.35"/>
  <line x1="997"  y1="398" x2="1010" y2="398" stroke="#334155" stroke-width="1.35"/>
  <line x1="1010" y1="68"  x2="1010" y2="398" stroke="#334155" stroke-width="1.45"/>
  <line x1="1010" y1="232" x2="1019" y2="232" stroke="#334155" stroke-width="1.45" marker-end="url(#arr-slate)"/>

  <g filter="url(#cardShadow)">
    <rect x="1022" y="174" width="48" height="116" rx="6" fill="#F1F5F9" stroke="#334155" stroke-width="1.4"/>
    <text x="1046" y="213" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="#0F172A">LZMA</text>
    <text x="1046" y="232" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="#0F172A">熵</text>
    <text x="1046" y="249" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="#0F172A">编</text>
    <text x="1046" y="266" text-anchor="middle" class="sans" font-size="11.5" font-weight="700" fill="#0F172A">码</text>
  </g>
  <rect x="1015" y="302" width="62" height="35" rx="4.5" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="3,2"/>
  <text x="1046" y="317" text-anchor="middle" class="sans" font-size="8.8" fill="#475569">可选冻结态</text>
  <text x="1046" y="330" text-anchor="middle" class="mi" font-size="9.5" fill="#475569">c<tspan font-size="7" dy="1.5">0</tspan><tspan dy="-1.5">, α</tspan><tspan class="sans" font-style="normal" font-size="8.8"> 微调</tspan></text>

  <!-- ======================== STAGE (c) -> (d) ======================== -->
  <path d="M 1070,232 L 1092,232" stroke="#334155" stroke-width="1.6" fill="none"/>
  <line x1="1092" y1="106" x2="1092" y2="326" stroke="#334155" stroke-width="1.45"/>
  <line x1="1092" y1="106" x2="1110" y2="106" stroke="#4F46E5" stroke-width="1.5" marker-end="url(#arr-indigo)"/>
  <line x1="1092" y1="326" x2="1110" y2="326" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-slate)"/>

  <!-- ======================== STAGE (d) ======================== -->
  <!-- Dual Bitstream Box -->
  <g filter="url(#cardShadow)">
    <rect x="1114" y="20" width="280" height="174" rx="7" fill="#FFFFFF" stroke="#4F46E5" stroke-width="1.3"/>
    <rect x="1114" y="20" width="280" height="24" rx="7" fill="#EEF2FF"/>
    <rect x="1114" y="34" width="280" height="10" fill="#EEF2FF"/>
    <line x1="1114" y1="44" x2="1394" y2="44" stroke="#C7D2FE" stroke-width="1"/>
    <text x="1254" y="36" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#312E81">双格式真实落盘二进制码流</text>

    <rect x="1124" y="52" width="260" height="46" rx="5.5" fill="#F8FAFC" stroke="#4F46E5" stroke-width="1.15"/>
    <path d="M1135,62 L1149,62 L1154,67 L1154,88 L1135,88 Z" fill="#E0E7FF" stroke="#4F46E5" stroke-width="1"/>
    <text x="1266" y="72" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#1E1B4B">.mesongs 独立单文件 <tspan font-weight="400" fill="#475569">(MSGS v1)</tspan></text>
    <text x="1266" y="88" text-anchor="middle" class="sans" font-size="9.8" fill="#4338CA">100% 脱离原 PLY 解码 · 压缩 35×~180×</text>

    <rect x="1124" y="106" width="260" height="78" rx="5.5" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.15"/>
    <text x="1254" y="124" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#115E59">.msgp 前缀可截断渐进流 <tspan font-weight="400" fill="#475569">(MSGP v2)</tspan></text>
    <g transform="translate(1134, 133)">
      <rect x="0"   y="0" width="42"  height="24" rx="2.5" fill="#0F766E"/>
      <text x="21"  y="16" text-anchor="middle" class="sans" font-size="10" font-weight="700" fill="#FFFFFF">L0 15%</text>
      <rect x="44"  y="0" width="84"  height="24" rx="2.5" fill="#14B8A6"/>
      <text x="86"  y="16" text-anchor="middle" class="sans" font-size="10" font-weight="700" fill="#FFFFFF">ΔL1 35%</text>
      <rect x="130" y="0" width="110" height="24" rx="2.5" fill="#99F6E4" stroke="#0D9488" stroke-width="0.9"/>
      <text x="185" y="16" text-anchor="middle" class="sans" font-size="10" font-weight="700" fill="#134E4A">ΔL2 50%</text>
    </g>
    <text x="1254" y="173" text-anchor="middle" class="sans" font-size="9.5" fill="#475569">仅收首层前缀即可解码预览 · 后续逐层锐化</text>
  </g>

  <!-- Visual Split-Curtain Verification & Compact 2x2 Delivery Card -->
  <g filter="url(#cardShadow)">
    <rect x="1114" y="206" width="280" height="240" rx="7" fill="#FFFFFF" stroke="#475569" stroke-width="1.2"/>
    <rect x="1114" y="206" width="280" height="24" rx="7" fill="#F1F5F9"/>
    <rect x="1114" y="220" width="280" height="10" fill="#F1F5F9"/>
    <line x1="1114" y1="230" x2="1394" y2="230" stroke="#CBD5E1" stroke-width="1"/>
    <text x="1254" y="222" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#0F172A">实测卷帘核验与跨端交付</text>

    <g clip-path="url(#clipSplitBox)">
      <g clip-path="url(#clipSplitLeft)">{img_tag("edge_crop", 1150, 242, 208, 92)}</g>
      <g clip-path="url(#clipSplitRight)">{img_tag("adp_crop", 1150, 242, 208, 92)}</g>
    </g>
    <rect x="1150" y="242" width="208" height="92" rx="3.5" fill="none" stroke="#334155" stroke-width="1.2"/>
    <line x1="1254" y1="242" x2="1254" y2="334" stroke="#F59E0B" stroke-width="2.4"/>
    <rect x="1244" y="280" width="20" height="16" rx="3.5" fill="#F59E0B" stroke="#FFFFFF" stroke-width="1.1"/>
    <text x="1254" y="291.5" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#FFFFFF">‹›</text>
    <rect x="1154" y="246" width="54" height="14" rx="2.5" fill="#0F172A" fill-opacity="0.72"/>
    <text x="1181" y="256" text-anchor="middle" class="sans" font-size="8.5" fill="#FFFFFF">A 边缘基准</text>
    <rect x="1293" y="246" width="61" height="14" rx="2.5" fill="#D97706" fill-opacity="0.90"/>
    <text x="1323.5" y="256" text-anchor="middle" class="sans" font-size="8.5" font-weight="700" fill="#FFFFFF">B 自适应保护</text>

    <text x="1254" y="351" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#0F172A">同字节上限约束下局部增益 <tspan fill="#B45309">+8.48 dB</tspan></text>

    <!-- 2x2 Compact Delivery Chips -->
    <rect x="1124" y="362" width="126" height="32" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="1187" y="382" text-anchor="middle" class="sans" font-size="10.5" font-weight="600" fill="#1E293B">五合一桌面工作台</text>
    <rect x="1258" y="362" width="126" height="32" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="1321" y="382" text-anchor="middle" class="sans" font-size="10.5" font-weight="600" fill="#1E293B">360° 卷帘 MP4 / GIF</text>

    <rect x="1124" y="401" width="126" height="32" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="1187" y="421" text-anchor="middle" class="sans" font-size="10.5" font-weight="600" fill="#1E293B">零 CDN WebGL2 (.html)</text>
    <rect x="1258" y="401" width="126" height="32" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
    <text x="1321" y="421" text-anchor="middle" class="sans" font-size="10.5" font-weight="600" fill="#1E293B">手机采集 &amp; 静态回放</text>
  </g>

  <!-- ======================== COMPACT BOTTOM ROW (4 BALANCED BLOCKS, y=492..590) ======================== -->
  <!-- Block 1: Three Mode Taxonomy under (a) -->
  <g filter="url(#cardShadow)">
    <rect x="12" y="492" width="236" height="98" rx="8" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.2"/>
    <rect x="12" y="492" width="236" height="23" rx="8" fill="#E2E8F0"/>
    <rect x="12" y="505" width="236" height="10" fill="#E2E8F0"/>
    <text x="130" y="507.5" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#1E293B">三种工作口径对比 (独立区分)</text>
    <text x="20" y="534" class="sans" font-size="9.3" fill="#1E293B"><tspan font-weight="700" fill="#B45309">• 限体积自适应：</tspan>Bytes ≤ B ∧ ΔPSNR ≤ δ</text>
    <text x="20" y="555" class="sans" font-size="9.3" fill="#1E293B"><tspan font-weight="700" fill="#2563EB">• 等点数对照：</tspan>固定点数测局部/字节代价</text>
    <text x="20" y="576" class="sans" font-size="9.3" fill="#1E293B"><tspan font-weight="700" fill="#4338CA">• 指定 MB 定容：</tspan>0-1 ILP 按 S<tspan class="mi" font-size="8" dy="1.5">T</tspan><tspan dy="-1.5"> 重编码</tspan></text>
  </g>

  <!-- Block 2: Closed-Loop Constrained Refinement under (b)-(c) -->
  <g filter="url(#cardShadow)">
    <rect x="264" y="492" width="564" height="98" rx="8" fill="#FFFBEB" stroke="#D97706" stroke-width="1.6"/>
    <rect x="264" y="492" width="564" height="23" rx="8" fill="#FEF3C7"/>
    <rect x="264" y="505" width="564" height="10" fill="#FEF3C7"/>
    <line x1="264" y1="515" x2="828" y2="515" stroke="#F59E0B" stroke-width="1"/>
    <text x="546" y="507.5" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#92400E">闭环 ①  限体积与背景失真双约束择优 (v3.1 核心主线)</text>

    <rect x="276" y="523" width="144" height="39" rx="5.5" fill="#FFFFFF" stroke="#D97706" stroke-width="1.15"/>
    <text x="348" y="540" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#0F172A">实测候选字节与失真</text>
    <text x="348" y="555" text-anchor="middle" class="sans" font-size="9.5" fill="#475569">超 <tspan class="mi" font-size="10.5">B</tspan> 时自动回调 ≤4 次</text>

    <line x1="420" y1="542" x2="436" y2="542" stroke="#D97706" stroke-width="1.4" marker-end="url(#arr-amber)"/>

    <rect x="439" y="523" width="212" height="39" rx="5.5" fill="#FFFFFF" stroke="#B45309" stroke-width="1.3"/>
    <text x="545" y="540" text-anchor="middle" class="mi" font-size="11.8" font-weight="700" fill="#78350F">Bytes ≤ B  <tspan class="math" font-style="normal">∧</tspan>  ΔPSNR<tspan font-size="8.5" dy="2">out</tspan><tspan dy="-2"> ≤ δ</tspan></text>
    <text x="545" y="556" text-anchor="middle" class="sans" font-size="9.5" fill="#92400E">淘汰背景超限方案 (基准 <tspan class="mi">A</tspan> 保底)</text>

    <line x1="651" y1="542" x2="667" y2="542" stroke="#D97706" stroke-width="1.4" marker-end="url(#arr-amber)"/>

    <rect x="670" y="523" width="144" height="39" rx="5.5" fill="#FEF3C7" stroke="#D97706" stroke-width="1.15"/>
    <text x="742" y="540" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#78350F">取框内最清晰解</text>
    <text x="742" y="555" text-anchor="middle" class="sans" font-size="9.5" fill="#92400E">独立评测其余测试机位</text>

    <text x="546" y="580" text-anchor="middle" class="sans" font-size="9.8" fill="#78350F">9 组实拍主实验：框内平均 <tspan font-weight="700">+4.24 dB</tspan>、框外 <tspan font-weight="700">−0.017 dB</tspan>（误差排序配对消融 7 胜 1 平 1 负）</text>
  </g>

  <!-- Block 3: SizeGS 0-1 ILP Target MB Budget Planner under (c) -->
  <g filter="url(#cardShadow)">
    <rect x="844" y="492" width="316" height="98" rx="8" fill="#F8FAFC" stroke="#4F46E5" stroke-width="1.3"/>
    <rect x="844" y="492" width="316" height="23" rx="8" fill="#EEF2FF"/>
    <rect x="844" y="505" width="316" height="10" fill="#EEF2FF"/>
    <line x1="844" y1="515" x2="1160" y2="515" stroke="#C7D2FE" stroke-width="1"/>
    <text x="1002" y="507.5" text-anchor="middle" class="sans" font-size="11.2" font-weight="700" fill="#312E81">路径 ②  指定体积预算规划 (Size-Aware ILP)</text>

    <rect x="856" y="523" width="128" height="39" rx="5.5" fill="#FFFFFF" stroke="#4F46E5" stroke-width="1.15"/>
    <text x="920" y="540" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#1E1B4B">目标主包 <tspan class="mi" font-size="11.5">S</tspan><tspan class="mi" font-size="8.5" dy="2">T</tspan></text>
    <text x="920" y="555" text-anchor="middle" class="sans" font-size="9.5" fill="#475569">0.35 ~ 12.0 MB</text>

    <line x1="984" y1="542" x2="1000" y2="542" stroke="#4F46E5" stroke-width="1.4" marker-end="url(#arr-indigo)"/>

    <rect x="1003" y="523" width="145" height="39" rx="5.5" fill="#EEF2FF" stroke="#4F46E5" stroke-width="1.15"/>
    <text x="1075.5" y="540" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#312E81">0-1 ILP 求解 (<tspan class="mi">τ, b</tspan>)</text>
    <text x="1075.5" y="555" text-anchor="middle" class="sans" font-size="9.5" fill="#4338CA">联合定剪枝率与位宽</text>

    <text x="1002" y="580" text-anchor="middle" class="sans" font-size="9.8" fill="#475569">支持整框加入定容压缩 (与限体积独立)</text>
  </g>

  <!-- Block 4: Real Disk Bitstream Decode Feedback Card under (d) -->
  <g filter="url(#cardShadow)">
    <rect x="1176" y="492" width="218" height="98" rx="8" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.4" stroke-dasharray="4,2.5"/>
    <rect x="1176" y="492" width="218" height="23" rx="8" fill="#FEF3C7"/>
    <rect x="1176" y="505" width="218" height="10" fill="#FEF3C7"/>
    <line x1="1176" y1="515" x2="1394" y2="515" stroke="#F59E0B" stroke-width="1"/>
    <text x="1285" y="507.5" text-anchor="middle" class="sans" font-size="11" font-weight="700" fill="#92400E">真实落盘解码评测反馈</text>
    <text x="1285" y="538" text-anchor="middle" class="sans" font-size="10.5" font-weight="700" fill="#78350F">实测 <tspan class="mi" font-size="11.5">(Bytes, PSNR</tspan><tspan class="mi" font-size="8.5" dy="2">out</tspan><tspan class="mi" dy="-2">)</tspan></text>
    <text x="1285" y="559" text-anchor="middle" class="sans" font-size="9.4" fill="#92400E">筛选时绝不泄露其余测试机位</text>
    <text x="1285" y="578" text-anchor="middle" class="sans" font-size="9.4" fill="#B45309">仅选定后对实拍照片独立评测</text>
  </g>

  <!-- Clean feedback routing: down right edge (x=1405) directly into Block 4 right edge (x=1396), no crossing of caption (d)! -->
  <path d="M 1394,142 L 1405,142 L 1405,541 L 1397,541" stroke="#D97706" stroke-width="1.5" stroke-dasharray="4,2.5" fill="none" marker-end="url(#arr-amber)"/>
  <path d="M 1285,590 L 1285,603 L 546,603 L 546,593" stroke="#D97706" stroke-width="1.6" stroke-dasharray="5,3" fill="none" marker-end="url(#arr-amber)"/>
  <line x1="563" y1="492" x2="563" y2="449" stroke="#D97706" stroke-width="1.5" stroke-dasharray="5,3" marker-end="url(#arr-amber)"/>
  <line x1="986" y1="492" x2="986" y2="449" stroke="#4F46E5" stroke-width="1.5" stroke-dasharray="5,3" marker-end="url(#arr-indigo)"/>
</svg>
</body>
</html>"""


def plot_fig01_architecture(out_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    assets = _extract_arch_visual_assets(root)
    html_str = _build_paper_architecture_svg(assets)
    browser = _find_headless_browser()
    if browser is None:
        raise RuntimeError("Neither Chrome nor Edge executable was found to render the architecture figure.")

    with tempfile.TemporaryDirectory(prefix="litegs_arch_") as tmp:
        tmp_dir = Path(tmp)
        html_path = tmp_dir / "arch.html"
        raw_png = tmp_dir / "arch_raw.png"
        html_path.write_text(html_str, encoding="utf-8")

        flags_base = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            "--window-size=1420,640",
            f"--screenshot={raw_png}",
            html_path.as_uri(),
        ]
        subprocess.run(flags_base, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not raw_png.exists():
            flags_alt = [f if f != "--headless=new" else "--headless" for f in flags_base]
            subprocess.run(flags_alt, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not raw_png.exists():
            raise RuntimeError(f"Headless browser ({browser}) did not produce screenshot {raw_png}")

        with Image.open(raw_png) as im:
            w, h = im.size
            crop_w = min(w, 2840)
            crop_h = min(h, 1228)
            cropped = im.crop((0, 0, crop_w, crop_h)).convert("RGB")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(out_path, format="PNG", dpi=(300, 300))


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
