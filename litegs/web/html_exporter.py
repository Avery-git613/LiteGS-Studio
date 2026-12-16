"""Export a compressed 3DGS model into a zero-CDN progressive 3-layer offline WebGL2 HTML viewer."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import struct
import zlib
import numpy as np

from litegs.ply_io import C0, GaussianModel


def pack_model_for_webgl(
    model: GaussianModel,
    max_points: int = 120000,
    importance_scores: np.ndarray | None = None,
) -> tuple[bytes, dict]:
    """Pack GaussianModel into a compact binary buffer (18 bytes/Gaussian) ordered by importance."""
    n = model.num_gaussians
    if importance_scores is not None and len(importance_scores) == n:
        score = importance_scores.astype(np.float64)
    else:
        opa_sig = 1.0 / (1.0 + np.exp(-np.clip(model.opacities, -15.0, 15.0)))
        vols = np.prod(np.exp(np.clip(model.scales, -12.0, 4.0)), axis=1)
        score = opa_sig * np.cbrt(vols)

    # Sort descending by importance so prefix chunks naturally correspond to progressive detail layers
    desc_idx = np.argsort(-score, kind="mergesort")
    if n > max_points:
        desc_idx = desc_idx[:max_points]
    model = model.subset(desc_idx)
    n = model.num_gaussians

    xyz = model.means.astype(np.float32)
    xyz_min = xyz.min(axis=0)
    xyz_span = np.maximum(xyz.max(axis=0) - xyz_min, 1e-6)
    pos_q = np.clip(np.rint((xyz - xyz_min) / xyz_span * 65535.0), 0, 65535).astype("<u2")

    sc = np.clip(model.scales.astype(np.float32), -11.0, 2.0)
    sc_min = sc.min(axis=0)
    sc_span = np.maximum(sc.max(axis=0) - sc_min, 1e-6)
    sc_q = np.clip(np.rint((sc - sc_min) / sc_span * 255.0), 0, 255).astype(np.uint8)

    q = model.quats.astype(np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    q_i8 = np.clip(np.rint(q * 127.0), -127, 127).astype(np.int8)

    rgb = np.clip(model.sh0.reshape(n, 3) * C0 + 0.5, 0.0, 1.0)
    rgb_u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)

    opa = 1.0 / (1.0 + np.exp(-np.clip(model.opacities, -12.0, 12.0)))
    opa_u8 = np.clip(np.rint(opa * 255.0), 0, 255).astype(np.uint8)

    dtype = np.dtype(
        [
            ("pos", "<u2", (3,)),
            ("scale", "u1", (3,)),
            ("quat", "i1", (4,)),
            ("rgb", "u1", (3,)),
            ("opa", "u1"),
            ("pad", "u1"),
        ]
    )
    arr = np.empty((n,), dtype=dtype)
    arr["pos"] = pos_q
    arr["scale"] = sc_q
    arr["quat"] = q_i8
    arr["rgb"] = rgb_u8
    arr["opa"] = opa_u8
    arr["pad"] = 0

    meta = {
        "n": int(n),
        "xyz_min": xyz_min.astype(float).tolist(),
        "xyz_span": xyz_span.astype(float).tolist(),
        "sc_min": sc_min.astype(float).tolist(),
        "sc_span": sc_span.astype(float).tolist(),
        "center": xyz.mean(axis=0).astype(float).tolist(),
        "radius": float(np.percentile(np.linalg.norm(xyz - xyz.mean(axis=0), axis=1), 90)),
    }
    return arr.tobytes(), meta


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no" />
<title>LiteGS-Studio Offline 3DGS Viewer - __SCENE_NAME__</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: #0b0f17; color: #e2e8f0; font-family: system-ui, -apple-system, "Microsoft YaHei", sans-serif; }
  canvas { width: 100%; height: 100%; display: block; touch-action: none; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .hud {
    position: fixed; top: 14px; left: 14px; z-index: 10;
    background: rgba(15, 23, 42, 0.78); backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 12px;
    padding: 12px 16px; max-width: 340px; font-size: 13px; line-height: 1.55;
  }
  .hud h1 { font-size: 15px; font-weight: 700; color: #38bdf8; margin-bottom: 4px; }
  .badge { display: inline-block; background: rgba(56, 189, 248, 0.16); color: #7dd3fc; padding: 2px 8px; border-radius: 999px; font-size: 11px; margin-right: 6px; }
  .controls {
    position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%); z-index: 10;
    background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 999px; padding: 8px 16px; display: flex; gap: 10px; align-items: center; font-size: 12px;
  }
  button {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 999px;
    padding: 5px 12px; cursor: pointer; font-size: 12px;
  }
  button:hover { background: #334155; }
  #pinLayer { position: fixed; inset: 0; pointer-events: none; z-index: 8; overflow: hidden; }
  .pin-tag {
    position: absolute; transform: translate(-50%, -115%);
    background: rgba(15, 23, 42, 0.88); color: #fef08a; border: 1px solid rgba(250, 204, 21, 0.75);
    border-radius: 8px; padding: 3px 8px; font-size: 11px; font-weight: 700; white-space: nowrap;
    box-shadow: 0 4px 12px rgba(0,0,0,0.45);
  }
  .kf-bar {
    position: fixed; bottom: 56px; left: 50%; transform: translateX(-50%); z-index: 10;
    display: flex; gap: 6px; flex-wrap: wrap; justify-content: center;
  }
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div id="pinLayer"></div>
<div class="hud">
  <h1>LiteGS-Studio 渐进离线 3D 交互展台</h1>
  <div>
    <span class="badge">零依赖 WebGL2</span>
    <span class="badge" id="progBadge" style="background:rgba(34,197,94,0.2);color:#86efac;">L0 秒开中...</span>
    <span class="badge" id="fps">-- FPS</span>
  </div>
  <div style="margin-top:6px;">
    场景：<b>__SCENE_NAME__</b><br/>
    已渲染高斯：<b id="curN">0</b> / <b>__NUM_GAUSSIANS__</b><br/>
    磁盘压缩体积：<b>__COMPRESSED_MB__ MB</b>（原 __ORIG_MB__ MB，<b>__RATIO__×</b>）
  </div>
</div>
<div class="kf-bar" id="kfBar"></div>
<div class="controls">
  <span>左键/单指旋转 · 滚轮/双指缩放 · 右键平移</span>
  <button id="resetBtn">重置视角</button>
  <button id="replayProgBtn">重播 L0→L2 渐进秒开</button>
</div>
<script>
(async function() {
  const META = __META_JSON__;
  const CHUNKS_B64 = __CHUNKS_B64__;

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  async function inflateZlib(bytes) {
    if (!bytes.length) return new Uint8Array(0);
    if (typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("deflate");
      const writer = ds.writable.getWriter();
      writer.write(bytes);
      writer.close();
      const buf = await new Response(ds.readable).arrayBuffer();
      return new Uint8Array(buf);
    }
    throw new Error("Browser lacks DecompressionStream");
  }

  const MAX_N = META.n;
  const pos = new Float32Array(MAX_N * 3);
  const scale = new Float32Array(MAX_N * 3);
  const quat = new Float32Array(MAX_N * 4);
  const color = new Float32Array(MAX_N * 4);
  let loadedCount = 0;

  function appendChunk(rawBytes) {
    const k = (rawBytes.byteLength / 18) | 0;
    const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
    for (let i = 0; i < k; i++) {
      const dst = loadedCount + i;
      const off = i * 18;
      for (let m = 0; m < 3; m++) {
        pos[dst * 3 + m] = (dv.getUint16(off + m * 2, true) / 65535.0) * META.xyz_span[m] + META.xyz_min[m];
        scale[dst * 3 + m] = Math.exp((dv.getUint8(off + 6 + m) / 255.0) * META.sc_span[m] + META.sc_min[m]);
      }
      let qn = 0;
      for (let m = 0; m < 4; m++) {
        const v = dv.getInt8(off + 9 + m) / 127.0;
        quat[dst * 4 + m] = v;
        qn += v * v;
      }
      qn = Math.sqrt(Math.max(qn, 1e-8));
      for (let m = 0; m < 4; m++) quat[dst * 4 + m] /= qn;
      color[dst * 4 + 0] = dv.getUint8(off + 13) / 255.0;
      color[dst * 4 + 1] = dv.getUint8(off + 14) / 255.0;
      color[dst * 4 + 2] = dv.getUint8(off + 15) / 255.0;
      color[dst * 4 + 3] = dv.getUint8(off + 16) / 255.0;
    }
    loadedCount += k;
    document.getElementById("curN").textContent = loadedCount.toLocaleString();
    return k;
  }

  // Decode base layer L0 immediately for instant startup
  const l0Raw = await inflateZlib(b64ToBytes(CHUNKS_B64[0]));
  appendChunk(l0Raw);
  let activeN = loadedCount;
  let fullDecoded = false;
  let progTimer = null;
  document.getElementById("progBadge").textContent = `L0 秒开就绪 (${Math.round(100 * activeN / Math.max(MAX_N, 1))}%)`;

  const canvas = document.getElementById("gl");
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
  if (!gl) { alert("当前浏览器不支持 WebGL2"); return; }

  const vsSrc = `#version 300 es
  layout(location=0) in vec2 a_quad;
  layout(location=1) in vec3 a_pos;
  layout(location=2) in vec3 a_scale;
  layout(location=3) in vec4 a_quat;
  layout(location=4) in vec4 a_color;
  uniform mat4 u_view;
  uniform vec4 u_cam; // fx, fy, W, H
  out vec2 v_uv;
  out vec4 v_col;
  void main() {
    vec4 pc = u_view * vec4(a_pos, 1.0);
    if (pc.z <= 0.1) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    float fx = u_cam.x, fy = u_cam.y, W = u_cam.z, H = u_cam.w;
    float w = a_quat.x, x = a_quat.y, y = a_quat.z, z = a_quat.w;
    mat3 R = mat3(
      1.0-2.0*(y*y+z*z), 2.0*(x*y+w*z),     2.0*(x*z-w*y),
      2.0*(x*y-w*z),     1.0-2.0*(x*x+z*z), 2.0*(y*z+w*x),
      2.0*(x*z+w*y),     2.0*(y*z-w*x),     1.0-2.0*(x*x+y*y)
    );
    mat3 S = mat3(a_scale.x, 0.0, 0.0, 0.0, a_scale.y, 0.0, 0.0, 0.0, a_scale.z);
    mat3 M = mat3(u_view) * R * S;
    mat3 cov3 = M * transpose(M);
    float iz = 1.0 / pc.z;
    float iz2 = iz * iz;
    mat3 J = mat3(
      fx * iz, 0.0, 0.0,
      0.0, fy * iz, 0.0,
      -fx * pc.x * iz2, -fy * pc.y * iz2, 0.0
    );
    mat3 T = J * cov3 * transpose(J);
    float a = T[0][0] + 0.3, b = T[0][1], c = T[1][1] + 0.3;
    float mid = 0.5 * (a + c);
    float det = a * c - b * b;
    float disc = sqrt(max(0.05, mid * mid - det));
    float l1 = mid + disc, l2 = max(0.05, mid - disc);
    vec2 v1 = (abs(b) > 1e-6 || a < c) ? normalize(vec2(b, l1 - a)) : vec2(1.0, 0.0);
    if (length(v1) < 0.5) v1 = vec2(1.0, 0.0);
    vec2 v2 = vec2(-v1.y, v1.x);
    float r1 = min(3.0 * sqrt(l1), 90.0);
    float r2 = min(3.0 * sqrt(l2), 90.0);
    float u = fx * pc.x * iz + W * 0.5;
    float v = fy * pc.y * iz + H * 0.5;
    vec2 ndc = vec2(2.0 * u / W - 1.0, 1.0 - 2.0 * v / H);
    vec2 off = (a_quad.x * v1 * r1 + a_quad.y * v2 * r2);
    ndc += vec2(2.0 * off.x / W, -2.0 * off.y / H);
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = a_quad * 3.0;
    v_col = a_color;
  }`;

  const fsSrc = `#version 300 es
  precision mediump float;
  in vec2 v_uv;
  in vec4 v_col;
  out vec4 outColor;
  void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 9.0) discard;
    float a = min(0.99, v_col.a * exp(-0.5 * r2));
    if (a < 0.004) discard;
    outColor = vec4(v_col.rgb, a);
  }`;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  function mkInstBuf(loc, data, size) {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(loc, 1);
    return b;
  }
  const bPos = mkInstBuf(1, pos, 3);
  const bScale = mkInstBuf(2, scale, 3);
  const bQuat = mkInstBuf(3, quat, 4);
  const bCol = mkInstBuf(4, color, 4);

  const sPos = new Float32Array(MAX_N * 3);
  const sScale = new Float32Array(MAX_N * 3);
  const sQuat = new Float32Array(MAX_N * 4);
  const sCol = new Float32Array(MAX_N * 4);
  const depths = new Float32Array(MAX_N);
  const counts = new Int32Array(65536);
  const order = new Int32Array(MAX_N);

  const initVm = META.init_viewmat || null;
  let yaw = 0.0, pitch = 0.0, dist = Math.max(META.radius * 2.1, 1.5);
  let target = [META.center[0], META.center[1], META.center[2]];
  let baseYaw = 0.0, basePitch = 0.08, baseDist = dist;

  function resetCam() {
    yaw = 0.0; pitch = 0.08;
    dist = Math.max(META.radius * 2.1, 1.5);
    target = [META.center[0], META.center[1], META.center[2]];
    if (initVm) {
      const R = initVm;
      const cx = -(R[0]*R[3] + R[4]*R[7] + R[8]*R[11]);
      const cy = -(R[1]*R[3] + R[5]*R[7] + R[9]*R[11]);
      const cz = -(R[2]*R[3] + R[6]*R[7] + R[10]*R[11]);
      const dx = cx - target[0], dy = cy - target[1], dz = cz - target[2];
      dist = Math.max(Math.hypot(dx, dy, dz), 0.5);
      yaw = Math.atan2(dx, dz);
      pitch = Math.asin(Math.max(-0.95, Math.min(0.95, -dy / dist)));
    }
    baseYaw = yaw; basePitch = pitch; baseDist = dist;
    dirty = true;
  }

  let dirty = true;
  resetCam();
  document.getElementById("resetBtn").onclick = resetCam;

  // Render embedded keyframes bar with smooth camera fly-to
  const kfBar = document.getElementById("kfBar");
  let animFly = null;
  (META.keyframes || []).forEach((kf, idx) => {
    const btn = document.createElement("button");
    btn.textContent = "🎥 " + (kf.name || `机位 ${idx + 1}`);
    btn.onclick = () => {
      const tYaw = baseYaw - (kf.yaw_deg || 0) * Math.PI / 180.0;
      const tPitch = Math.max(-1.45, Math.min(1.45, basePitch + (kf.pitch_deg || 0) * Math.PI / 180.0));
      const tDist = Math.max(0.25, baseDist / Math.max(kf.zoom || 1.0, 0.25));
      animFly = { sy: yaw, sp: pitch, sd: dist, ey: tYaw, ep: tPitch, ed: tDist, t0: performance.now(), dur: 700 };
    };
    kfBar.appendChild(btn);
  });

  // Progressive background decoding & replay
  const layerEnds = [loadedCount];
  (async () => {
    for (let li = 1; li < CHUNKS_B64.length; li++) {
      await new Promise(r => setTimeout(r, 140));
      const rawL = await inflateZlib(b64ToBytes(CHUNKS_B64[li]));
      appendChunk(rawL);
      layerEnds.push(loadedCount);
      activeN = loadedCount;
      document.getElementById("progBadge").textContent =
        li === 1 ? `L1 结构锐化 (${Math.round(100 * activeN / Math.max(MAX_N, 1))}%)` : "L2 100% 超清就绪";
      dirty = true;
    }
    fullDecoded = true;
  })();

  document.getElementById("replayProgBtn").onclick = () => {
    if (progTimer) clearTimeout(progTimer);
    activeN = layerEnds[0];
    document.getElementById("curN").textContent = activeN.toLocaleString();
    document.getElementById("progBadge").textContent = `回放 L0 骨架 (${Math.round(100 * activeN / Math.max(MAX_N, 1))}%)`;
    dirty = true;
    if (layerEnds.length > 1) {
      progTimer = setTimeout(() => {
        activeN = layerEnds[1];
        document.getElementById("curN").textContent = activeN.toLocaleString();
        document.getElementById("progBadge").textContent = `回放 L1 锐化 (${Math.round(100 * activeN / Math.max(MAX_N, 1))}%)`;
        dirty = true;
        if (layerEnds.length > 2) {
          progTimer = setTimeout(() => {
            activeN = layerEnds[2];
            document.getElementById("curN").textContent = activeN.toLocaleString();
            document.getElementById("progBadge").textContent = "回放 L2 100% 超清";
            dirty = true;
          }, 700);
        }
      }, 700);
    }
  };

  let dragging = false, panMode = false, lx = 0, ly = 0;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    dragging = true; panMode = (e.button === 2 || e.shiftKey);
    lx = e.clientX; ly = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", e => {
    if (!dragging) return;
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    if (panMode) {
      target[0] -= dx * 0.002 * dist;
      target[1] -= dy * 0.002 * dist;
    } else {
      yaw -= dx * 0.006;
      pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.006));
    }
    dirty = true;
  });
  canvas.addEventListener("pointerup", () => { dragging = false; });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    dist = Math.max(0.25, dist * Math.exp(e.deltaY * 0.001));
    dirty = true;
  }, { passive: false });

  function getViewMatrix() {
    if (initVm && Math.abs(yaw) < 1e-6 && Math.abs(pitch) < 1e-6) {
      // column-major for WebGL
    }
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const eye = [
      target[0] + dist * cp * sy,
      target[1] - dist * sp,
      target[2] + dist * cp * cy,
    ];
    // Forward (+Z in COLMAP), Right (+X), Down (+Y)
    let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
    const fn = Math.hypot(fx, fy, fz) || 1; fx /= fn; fy /= fn; fz /= fn;
    // up_world = (0, -1, 0) in COLMAP Y-down; right = forward x up_world = (fz, 0, -fx)
    let rx = fz, ry = 0, rz = -fx;
    const rn = Math.hypot(rx, ry, rz) || 1; rx /= rn; ry /= rn; rz /= rn;
    const dx = fy * rz - fz * ry, dy = fz * rx - fx * rz, dz = fx * ry - fy * rx;
    // Row-major world->cam: [r; d; f], t = -R * eye
    const tx = -(rx*eye[0] + ry*eye[1] + rz*eye[2]);
    const ty = -(dx*eye[0] + dy*eye[1] + dz*eye[2]);
    const tz = -(fx*eye[0] + fy*eye[1] + fz*eye[2]);
    // WebGL expects column-major mat4
    return new Float32Array([
      rx, dx, fx, 0,
      ry, dy, fy, 0,
      rz, dz, fz, 0,
      tx, ty, tz, 1,
    ]);
  }

  function sortBackToFront(vm, nCur) {
    let minZ = 1e9, maxZ = -1e9;
    const m2 = vm[2], m6 = vm[6], m10 = vm[10], m14 = vm[14];
    for (let i = 0; i < nCur; i++) {
      const z = m2 * pos[i*3] + m6 * pos[i*3+1] + m10 * pos[i*3+2] + m14;
      depths[i] = z;
      if (z > 0.05) { if (z < minZ) minZ = z; if (z > maxZ) maxZ = z; }
    }
    const span = Math.max(maxZ - minZ, 1e-4);
    counts.fill(0);
    for (let i = 0; i < nCur; i++) {
      const z = depths[i];
      const b = z <= 0.05 ? 65535 : Math.max(0, Math.min(65534, ((maxZ - z) / span * 65534) | 0));
      counts[b]++;
    }
    for (let b = 1; b < 65536; b++) counts[b] += counts[b - 1];
    for (let i = nCur - 1; i >= 0; i--) {
      const z = depths[i];
      const b = z <= 0.05 ? 65535 : Math.max(0, Math.min(65534, ((maxZ - z) / span * 65534) | 0));
      order[--counts[b]] = i;
    }
    for (let j = 0; j < nCur; j++) {
      const i = order[j];
      sPos[j*3]=pos[i*3]; sPos[j*3+1]=pos[i*3+1]; sPos[j*3+2]=pos[i*3+2];
      sScale[j*3]=scale[i*3]; sScale[j*3+1]=scale[i*3+1]; sScale[j*3+2]=scale[i*3+2];
      sQuat[j*4]=quat[i*4]; sQuat[j*4+1]=quat[i*4+1]; sQuat[j*4+2]=quat[i*4+2]; sQuat[j*4+3]=quat[i*4+3];
      sCol[j*4]=color[i*4]; sCol[j*4+1]=color[i*4+1]; sCol[j*4+2]=color[i*4+2]; sCol[j*4+3]=color[i*4+3];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sPos.subarray(0, nCur * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, bScale); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sScale.subarray(0, nCur * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, bQuat); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sQuat.subarray(0, nCur * 4));
    gl.bindBuffer(gl.ARRAY_BUFFER, bCol); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sCol.subarray(0, nCur * 4));
  }

  function updatePinsOverlay(vm, f, cw, ch) {
    const layer = document.getElementById("pinLayer");
    const pins = META.pins || [];
    if (!pins.length) { layer.innerHTML = ""; return; }
    let html = "";
    for (const p of pins) {
      const [xw, yw, zw] = p.xyz;
      const xc = vm[0]*xw + vm[4]*yw + vm[8]*zw + vm[12];
      const yc = vm[1]*xw + vm[5]*yw + vm[9]*zw + vm[13];
      const zc = vm[2]*xw + vm[6]*yw + vm[10]*zw + vm[14];
      if (zc <= 0.08) continue;
      const u = (f * (xc / zc) + cw * 0.5) / cw * 100.0;
      const v = (f * (yc / zc) + ch * 0.5) / ch * 100.0;
      if (u < -5 || u > 105 || v < -5 || v > 105) continue;
      html += `<div class="pin-tag" style="left:${u.toFixed(2)}%;top:${v.toFixed(2)}%;">📍 ${p.label}</div>`;
    }
    layer.innerHTML = html;
  }

  const uView = gl.getUniformLocation(prog, "u_view");
  const uCam = gl.getUniformLocation(prog, "u_cam");
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0.043, 0.059, 0.09, 1.0);

  let frames = 0, lastFpsT = performance.now();
  function frame() {
    if (animFly) {
      const u = Math.min(1.0, (performance.now() - animFly.t0) / animFly.dur);
      const s = 0.5 - 0.5 * Math.cos(Math.PI * u);
      yaw = animFly.sy + (animFly.ey - animFly.sy) * s;
      pitch = animFly.sp + (animFly.ep - animFly.sp) * s;
      dist = animFly.sd + (animFly.ed - animFly.sd) * s;
      dirty = true;
      if (u >= 1.0) animFly = null;
    }
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.floor(canvas.clientWidth * dpr);
    const H = Math.floor(canvas.clientHeight * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W; canvas.height = H;
      gl.viewport(0, 0, W, H);
      dirty = true;
    }
    if (dirty && activeN > 0) {
      const vm = getViewMatrix();
      sortBackToFront(vm, activeN);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const f = 1.05 * Math.max(W, H);
      gl.uniformMatrix4fv(uView, false, vm);
      gl.uniform4f(uCam, f, f, W, H);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, activeN);
      updatePinsOverlay(vm, f, W, H);
      dirty = false;
    }
    frames++;
    const now = performance.now();
    if (now - lastFpsT > 600) {
      document.getElementById("fps").textContent = Math.round(frames * 1000 / (now - lastFpsT)) + " FPS";
      frames = 0; lastFpsT = now;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
</script>
</body>
</html>
"""


def export_offline_webgl_html(
    model: GaussianModel,
    out_html_path: str | Path,
    scene_name: str,
    orig_mb: float,
    compressed_mb: float,
    init_viewmat: np.ndarray | None = None,
    max_points: int = 85000,
    pins: list[dict] | None = None,
    keyframes: list[dict] | None = None,
    importance_scores: np.ndarray | None = None,
) -> dict:
    """Export a zero-CDN 3-layer progressive offline HTML 3DGS viewer with embedded 3D pins and keyframes."""
    raw_bytes, meta = pack_model_for_webgl(model, max_points=max_points, importance_scores=importance_scores)
    if init_viewmat is not None:
        meta["init_viewmat"] = np.asarray(init_viewmat, dtype=float).reshape(-1).tolist()
    meta["pins"] = list(pins or [])
    meta["keyframes"] = list(keyframes or [])

    n = int(meta["n"])
    n0 = max(min(int(round(n * 0.15)), n - 2), min(64, n))
    n1 = max(min(int(round(n * 0.50)), n - 1), n0)
    slices = [
        raw_bytes[: n0 * 18],
        raw_bytes[n0 * 18 : n1 * 18],
        raw_bytes[n1 * 18 :],
    ]
    chunks_b64 = [base64.b64encode(zlib.compress(sl, level=6)).decode("ascii") for sl in slices]

    ratio = orig_mb / max(compressed_mb, 1e-4)
    html = (
        _HTML_TEMPLATE.replace("__SCENE_NAME__", str(scene_name))
        .replace("__NUM_GAUSSIANS__", f"{meta['n']:,}")
        .replace("__COMPRESSED_MB__", f"{compressed_mb:.2f}")
        .replace("__ORIG_MB__", f"{orig_mb:.2f}")
        .replace("__RATIO__", f"{ratio:.1f}")
        .replace("__META_JSON__", json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
        .replace("__CHUNKS_B64__", json.dumps(chunks_b64, separators=(",", ":")))
    )

    out_p = Path(out_html_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html, encoding="utf-8")
    size_bytes = int(out_p.stat().st_size)
    return {
        "html_path": str(out_p),
        "html_bytes": size_bytes,
        "html_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "exported_gaussians": meta["n"],
        "layer_counts": [n0, n1, n],
    }
