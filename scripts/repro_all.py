#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""复跑全部数学证书，并比对各自的自算 sha256。

用法:
    python scripts/repro_all.py          # 只跑核心四证（快，约 10 秒）
    python scripts/repro_all.py --all    # 追加 K3/Delsarte 与对称破缺复现（慢，需 numpy/scipy）

退出码: 0 全部一致；1 有不一致或脚本失败。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "certs" / "manifest.json"
SHA_RE = re.compile(r"sha256\s*=\s*([0-9a-f]{64})")


def load_manifest() -> list[dict]:
    with MANIFEST.open(encoding="utf-8") as fh:
        return json.load(fh)["certs"]


def run_cert(entry: dict) -> tuple[str, str, float]:
    script = ROOT / entry["script"]
    if not script.exists():
        return "MISSING", "", 0.0
    cmd = [sys.executable, str(script), *[str(a) for a in entry.get("args", [])]]
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(script.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=entry.get("timeout", 900),
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT", "", time.time() - t0
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return "ERROR", " | ".join(tail), dt
    match = SHA_RE.search(proc.stdout + proc.stderr)
    return "OK", (match.group(1) if match else ""), dt


def main() -> int:
    run_all = "--all" in sys.argv
    entries = [e for e in load_manifest() if run_all or e.get("core")]
    rows, bad = [], 0

    print(f"repro_all: {len(entries)} 个证书  (python {sys.version.split()[0]})")
    print("-" * 96)
    for i, entry in enumerate(entries, 1):
        status, detail, dt = run_cert(entry)
        got = detail if status == "OK" else ""
        want = entry.get("expect_sha256")

        if status != "OK":
            verdict = status
            bad += 1
            short = detail
        elif want is None:
            verdict = "BASELINE"
            short = f"{got[:8]}... (无登记值，仅记录)"
        elif got == want:
            verdict = "OK"
            short = f"{got[:8]}...  与登记值一致"
        else:
            verdict = "MISMATCH"
            bad += 1
            short = f"{got[:8]}...  != {want[:8]}..."

        print(f"[{i}/{len(entries)}] {entry['id']:<24} {verdict:<9} {dt:6.1f}s  {short}")
        rows.append((entry["id"], entry.get("claim", ""), verdict))

    print("-" * 96)
    ok = sum(1 for r in rows if r[2] in ("OK", "BASELINE"))
    print(f"结果: {ok}/{len(rows)} 通过")
    if bad:
        print("有证书未通过校验，见上。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
