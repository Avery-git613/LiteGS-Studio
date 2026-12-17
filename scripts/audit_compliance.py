"""Full automated compliance, isolation, and artifact audit for LiteGS-Studio."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent


def main() -> None:
    # 1. Check .venv isolation (must NOT reference 实验)
    pyvenv_cfg = (ROOT / ".venv" / "pyvenv.cfg").read_text(encoding="utf-8", errors="ignore")
    assert "实验" not in pyvenv_cfg, f".venv pyvenv.cfg still points to 实验: {pyvenv_cfg}"
    print("[PASS] Audit 1: .venv/pyvenv.cfg isolated inside 大作业")

    # 2. Check zero hardcoded paths to 实验 or cv_lab across all code/docs/scripts
    bad_hits = []
    for p in PARENT.rglob("*"):
        if not p.is_file():
            continue
        sp = str(p)
        if any(seg in sp for seg in ["\\.venv\\", "\\.tools\\", "\\data\\", "\\outputs\\", "\\.git\\", "\\.mpl_config\\"]):
            continue
        if p.suffix.lower() not in {".py", ".bat", ".md", ".html", ".json", ".toml", ".txt"}:
            continue
        if p.name == "audit_compliance.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"计算机视觉\\实验|cv_lab", txt):
            bad_hits.append(sp)
    assert not bad_hits, f"Hardcoded 实验/cv_lab paths found in: {bad_hits}"
    print("[PASS] Audit 2: Zero hardcoded paths to 实验 or cv_lab")

    # 3. Check forbidden university/advisor keywords in code, docs, and generated Word report
    forbidden = ["清华深研院", "清华深圳", "MMLab@SIGS", "SIGS", "王智", "吕辰雷", "VCC"]
    text_sources: list[tuple[str, str]] = []
    for p in PARENT.rglob("*"):
        if not p.is_file():
            continue
        sp = str(p)
        if any(seg in sp for seg in ["\\.venv\\", "\\.tools\\", "\\data\\", "\\outputs\\", "\\.git\\", "\\.mpl_config\\"]):
            continue
        if p.suffix.lower() in {".py", ".bat", ".md", ".html", ".toml", ".txt"} and p.name != "audit_compliance.py":
            raw_txt = p.read_text(encoding="utf-8", errors="ignore")
            if p.suffix.lower() == ".html":
                raw_txt = re.sub(r"[A-Za-z0-9+/]{64,}={0,2}", "", raw_txt)
            text_sources.append((sp, raw_txt))

    report_docx = PARENT / "《计算机视觉与人工智能基础》期末大作业报告_LiteGS-Studio.docx"
    assert report_docx.exists(), f"Missing final Word report: {report_docx}"
    doc = Document(str(report_docx))
    doc_chunks = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                doc_chunks.append(c.text)
    report_text = "\n".join(doc_chunks)
    text_sources.append((str(report_docx), report_text))

    for src_name, txt in text_sources:
        for kw in forbidden:
            assert kw not in txt, f"Forbidden keyword '{kw}' found in {src_name}"
    assert "提交版删除此备注" not in report_text, "Template note still present in final report!"

    num_pics = len(doc.inline_shapes)
    num_tables = len(doc.tables)
    char_count = sum(len(ch.strip()) for ch in doc_chunks)
    assert num_pics >= 15, f"Expected >= 15 figures in report, got {num_pics}"
    assert num_tables >= 7, f"Expected >= 7 tables in report, got {num_tables}"
    assert char_count >= 10000, f"Expected >= 10000 chars in report, got {char_count}"
    print(
        f"[PASS] Audit 3: Zero forbidden references; Word report verified "
        f"(pics={num_pics}, tables={num_tables}, chars={char_count:,})"
    )

    # 4. Check Lab 3 environment remains clean (31 original packages)
    uv_exe = PARENT / ".tools" / "uv.exe"
    lab3_py = Path(r"D:\计算机视觉\实验\cv_lab3_gsplat_env\Scripts\python.exe")
    if lab3_py.exists():
        out = subprocess.check_output(
            [str(uv_exe), "pip", "list", "--python", str(lab3_py)],
            text=True,
            env={"UV_CACHE_DIR": str(PARENT / ".tools" / "uv_cache"), **dict(__import__("os").environ)},
        )
        for pkg in ["fastapi", "uvicorn", "python-docx", "qrcode", "pydantic"]:
            assert pkg not in out, f"Unexpected package {pkg} in Lab 3 env!"
        print("[PASS] Audit 4: Lab 3 virtual environment is clean (no extra studio packages)")

    # 5. Check experiment summary metrics across all 3 scenes and v2.0 benchmarks
    exp_p = ROOT / "outputs" / "metrics" / "experiment_summary.json"
    exp = json.loads(exp_p.read_text(encoding="utf-8"))
    for s in ["poster_hd", "dozer_hd", "bonsai_hd"]:
        assert s in exp["scenes"], f"Missing scene {s} in experiment_summary.json"
    sp_t = exp["single_photo_pipeline"]["total_pipeline_s"]
    assert sp_t < 10.0, f"Single-photo pipeline too slow: {sp_t}s"
    assert exp["v2_benchmarks"]["interactive_roi_protection"]["roi_gain_db"] > 0.0
    assert len(exp["v2_benchmarks"]["progressive_streaming"]) == 3
    print(f"[PASS] Audit 5: 3-scene & v2.0 benchmarks + single-photo verified ({sp_t:.2f}s < 10s)")


if __name__ == "__main__":
    main()
