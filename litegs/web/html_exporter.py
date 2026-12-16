"""Export a compressed 3DGS model into a zero-CDN, single-file offline WebGL2 HTML viewer."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import struct
import zlib
import numpy as np

from litegs.ply_io import C0, GaussianModel


def pack_model_for_webgl(model: GaussianModel, max_points: int = 120000) -> tuple[bytes, dict]:
    """Pack GaussianModel into a compact binary buffer (18 bytes/Gaussian) for WebGL2 rendering.

    Layout per Gaussian (18 bytes):
      - pos:   3x uint16 (6B, linear dequantized with xyz_min, xyz_span)
      - scale: 3x uint8  (3B, linear dequantized log-scale)
      - quat:  4x int8   (4B, normalized to [-127, 127])
      - rgb:   3x uint8  (3B, DC color clamped to [0, 255])
      - opa:   1x uint8  (1B, sigmoid opacity in [0, 255])
      - pad:   1x uint8  (1B, alignment)
    """
    n = model.num_gaussians
    if n > max_points:
        opa_sig = 1.0 / (1.0 + np.exp(-np.clip(model.opacities, -15.0, 15.0)))
        vols = np.prod(np.exp(np.clip(model.scales, -12.0, 4.0)), axis=1)
        score = opa_sig * np.cbrt(vols)
        idx = np.argpartition(score, n - max_points)[n - max_points :]
        model = model.subset(np.sort(idx))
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
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div class="hud">
  <h1>LiteGS-Studio 离线 3D 交互展台</h1>
  <div><span class="badge">零依赖离线 WebGL2</span><span class="badge" id="fps">-- FPS</span></div>
  <div style="margin-top:6px;">
    场景：<b>__SCENE_NAME__</b><br/>
    保留高斯数：<b>__NUM_GAUSSIANS__</b><br/>
    磁盘压缩体积：<b>__COMPRESSED_MB__ MB</b>（原 __ORIG_MB__ MB，<b>__RATIO__×</b>）
  </div>
</div>
<div class="controls">
  <span>左键/单指旋转 · 滚轮/双指缩放 · 右键平移</span>
  <button id="resetBtn">重置视角</button>
</div>
<script>
(async function() {
  const META = __META_JSON__;
  const B64 = "__PAYLOAD_B64__";

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  async function inflateZlib(bytes) {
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

  const rawBytes = await inflateZlib(b64ToBytes(B64));
  const N = META.n;
  const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);

  const pos = new Float32Array(N * 3);
  const scale = new Float32Array(N * 3);
  const quat = new Float32Array(N * 4);
  const color = new Float32Array(N * 4);

  for (let i = 0; i < N; i++) {
    const off = i * 18;
    for (let k = 0; k < 3; k++) {
      pos[i * 3 + k] = (dv.getUint16(off + k * 2, true) / 65535.0) * META.xyz_span[k] + META.xyz_min[k];
      scale[i * 3 + k] = Math.exp((dv.getUint8(off + 6 + k) / 255.0) * META.sc_span[k] + META.sc_min[k]);
    }
    let qn = 0;
    for (let k = 0; k < 4; k++) {
      const v = dv.getInt8(off + 9 + k) / 127.0;
      quat[i * 4 + k] = v;
      qn += v * v;
    }
    qn = Math.sqrt(Math.max(qn, 1e-8));
    for (let k = 0; k < 4; k++) quat[i * 4 + k] /= qn;
    color[i * 4 + 0] = dv.getUint8(off + 13) / 255.0;
    color[i * 4 + 1] = dv.getUint8(off + 14) / 255.0;
    color[i * 4 + 2] = dv.getUint8(off + 15) / 255.0;
    color[i * 4 + 3] = dv.getUint8(off + 16) / 255.0;
  }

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

  const sPos = new Float32Array(N * 3);
  const sScale = new Float32Array(N * 3);
  const sQuat = new Float32Array(N * 4);
  const sCol = new Float32Array(N * 4);
  const depths = new Float32Array(N);
  const counts = new Int32Array(65536);
  const order = new Int32Array(N);

  const initVm = META.init_viewmat || null;
  let yaw = 0.0, pitch = 0.0, dist = Math.max(META.radius * 2.1, 1.5);
  let target = [META.center[0], META.center[1], META.center[2]];

  function resetCam() {
    yaw = 0.0; pitch = 0.08;
    dist = Math.max(META.radius * 2.1, 1.5);
    target = [META.center[0], META.center[1], META.center[2]];
    if (initVm) {
      // Derive starting offset from camera center in initVm
      const R = initVm;
      const cx = -(R[0]*R[3] + R[4]*R[7] + R[8]*R[11]);
      const cy = -(R[1]*R[3] + R[5]*R[7] + R[9]*R[11]);
      const cz = -(R[2]*R[3] + R[6]*R[7] + R[10]*R[11]);
      const dx = cx - target[0], dy = cy - target[1], dz = cz - target[2];
      dist = Math.max(Math.hypot(dx, dy, dz), 0.5);
      yaw = Math.atan2(dx, dz);
      pitch = Math.asin(Math.max(-0.95, Math.min(0.95, -dy / dist)));
    }
    dirty = true;
  }

  let dirty = true;
  resetCam();
  document.getElementById("resetBtn").onclick = resetCam;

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

  function sortBackToFront(vm) {
    let minZ = 1e9, maxZ = -1e9;
    const m2 = vm[2], m6 = vm[6], m10 = vm[10], m14 = vm[14];
    for (let i = 0; i < N; i++) {
      const z = m2 * pos[i*3] + m6 * pos[i*3+1] + m10 * pos[i*3+2] + m14;
      depths[i] = z;
      if (z > 0.05) { if (z < minZ) minZ = z; if (z > maxZ) maxZ = z; }
    }
    const span = Math.max(maxZ - minZ, 1e-4);
    counts.fill(0);
    for (let i = 0; i < N; i++) {
      const z = depths[i];
      // Back-to-front: largest z gets bucket 0
      const b = z <= 0.05 ? 65535 : Math.max(0, Math.min(65534, ((maxZ - z) / span * 65534) | 0));
      counts[b]++;
    }
    for (let b = 1; b < 65536; b++) counts[b] += counts[b - 1];
    for (let i = N - 1; i >= 0; i--) {
      const z = depths[i];
      const b = z <= 0.05 ? 65535 : Math.max(0, Math.min(65534, ((maxZ - z) / span * 65534) | 0));
      order[--counts[b]] = i;
    }
    for (let j = 0; j < N; j++) {
      const i = order[j];
      sPos[j*3]=pos[i*3]; sPos[j*3+1]=pos[i*3+1]; sPos[j*3+2]=pos[i*3+2];
      sScale[j*3]=scale[i*3]; sScale[j*3+1]=scale[i*3+1]; sScale[j*3+2]=scale[i*3+2];
      sQuat[j*4]=quat[i*4]; sQuat[j*4+1]=quat[i*4+1]; sQuat[j*4+2]=quat[i*4+2]; sQuat[j*4+3]=quat[i*4+3];
      sCol[j*4]=color[i*4]; sCol[j*4+1]=color[i*4+1]; sCol[j*4+2]=color[i*4+2]; sCol[j*4+3]=color[i*4+3];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sPos);
    gl.bindBuffer(gl.ARRAY_BUFFER, bScale); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sScale);
    gl.bindBuffer(gl.ARRAY_BUFFER, bQuat); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sQuat);
    gl.bindBuffer(gl.ARRAY_BUFFER, bCol); gl.bufferSubData(gl.ARRAY_BUFFER, 0, sCol);
  }

  const uView = gl.getUniformLocation(prog, "u_view");
  const uCam = gl.getUniformLocation(prog, "u_cam");
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0.043, 0.059, 0.09, 1.0);

  let frames = 0, lastFpsT = performance.now();
  function frame() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.floor(canvas.clientWidth * dpr);
    const H = Math.floor(canvas.clientHeight * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W; canvas.height = H;
      gl.viewport(0, 0, W, H);
      dirty = true;
    }
    if (dirty) {
      const vm = getViewMatrix();
      sortBackToFront(vm);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const f = 1.05 * Math.max(W, H);
      gl.uniformMatrix4fv(uView, false, vm);
      gl.uniform4f(uCam, f, f, W, H);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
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
    max_points: int = 90000,
) -> dict:
    """Export a zero-CDN standalone offline HTML 3DGS viewer."""
    raw_bytes, meta = pack_model_for_webgl(model, max_points=max_points)
    if init_viewmat is not None:
        meta["init_viewmat"] = np.asarray(init_viewmat, dtype=float).reshape(-1).tolist()
    compressed = zlib.compress(raw_bytes, level=6)
    b64 = base64.b64encode(compressed).decode("ascii")

    ratio = orig_mb / max(compressed_mb, 1e-4)
    html = (
        _HTML_TEMPLATE.replace("__SCENE_NAME__", str(scene_name))
        .replace("__NUM_GAUSSIANS__", f"{meta['n']:,}")
        .replace("__COMPRESSED_MB__", f"{compressed_mb:.2f}")
        .replace("__ORIG_MB__", f"{orig_mb:.2f}")
        .replace("__RATIO__", f"{ratio:.1f}")
        .replace("__META_JSON__", json.dumps(meta, separators=(",", ":")))
        .replace("__PAYLOAD_B64__", b64)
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
    }
