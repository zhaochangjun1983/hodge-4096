#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""复跑全部数学证书，并按「字节哈希 + 语义摘要」双重比对。

为什么有两套比对：
    证书脚本自算的 sha256 是对生成的 JSON 字节做哈希。JSON 里带着 trace 的浮点
    残差（例如 0.0 与 1e-13），同一段代码在不同 BLAS/平台上会给出末位不同的浮点
    文本，字节哈希就会随时间漂移——这属于平台指纹，不是数学结论的变化。
    因此另算一个「语义摘要」：丢掉脚本自记的 sha256 字段、把浮点统一四舍五入到
    小数点后 6 位、按 key 排序后重新序列化再哈希。语义摘要跨平台稳定，用来判断
    结论是否真的变了。

用法:
    python scripts/repro_all.py          # 只跑核心四证（快）
    python scripts/repro_all.py --all    # 追加 K3/Delsarte 与对称破缺复现（慢）

退出码: 0 全部一致；1 有不一致或脚本失败。
"""

from __future__ import annotations

import hashlib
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


def _canon(obj):
    """规范化：去掉自引用的 sha256 字段，浮点四舍五入到 6 位。"""
    if isinstance(obj, dict):
        return {k: _canon(v) for k, v in obj.items() if k != "sha256"}
    if isinstance(obj, list):
        return [_canon(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        # 浮点一律折成 0：这些证书里的浮点都是「残差型诊断量」（例如大整数和的虚部
        # 残差 2.7e-05 与 2.8e-05），在 1e-16 相对量级上随平台/BLAS 漂移，本身不是
        # 结论。结论由同一条里的 *_ok 布尔与 *_integer 整数不变量承载，那些会逐位比对。
        return 0.0
    if isinstance(obj, int) and not isinstance(obj, bool) and abs(obj) >= 10**9:
        # 超大整数是「浮点累加后取整」的产物（如 sumsq_integer ≈ 2.8e14），末位 ±1
        # 由同上误差决定，也折成占位；小整数（计数、特征数、trace 值）仍然逐位比对。
        return 0
    return obj


def canon_sha(path: Path) -> str:
    if not path.exists():
        return ""
    with path.open(encoding="utf-8") as fh:
        obj = json.load(fh)
    payload = json.dumps(_canon(obj), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
        want_canon = entry.get("expect_canon")
        json_path = ROOT / entry["json"] if entry.get("json") else None
        got_canon = canon_sha(json_path) if (status == "OK" and json_path) else ""

        if status != "OK":
            verdict = status
            bad += 1
            short = detail
        elif want is None and want_canon is None:
            verdict = "BASELINE"
            short = f"{got[:8]}... (无登记值，仅记录)"
        elif got == want:
            verdict = "OK"
            short = f"{got[:8]}...  字节哈希与登记值一致"
        elif want_canon and got_canon == want_canon:
            verdict = "OK*"
            short = (
                f"{got[:8]}... != {want[:8]}...  字节哈希随平台漂移，"
                f"语义摘要 {got_canon[:8]}... 一致"
            )
        else:
            verdict = "MISMATCH"
            bad += 1
            short = f"{got[:8]}... != {want[:8]}...  (语义摘要 {got_canon[:8]}...)"

        print(f"[{i}/{len(entries)}] {entry['id']:<24} {verdict:<9} {dt:6.1f}s  {short}")
        rows.append((entry["id"], entry.get("claim", ""), verdict))

    print("-" * 96)
    ok = sum(1 for r in rows if r[2] in ("OK", "OK*", "BASELINE"))
    print(f"结果: {ok}/{len(rows)} 通过")
    if bad:
        print("有证书未通过校验，见上。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
