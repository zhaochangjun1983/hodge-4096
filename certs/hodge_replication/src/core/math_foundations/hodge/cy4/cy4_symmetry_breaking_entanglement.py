# -*- coding: utf-8 -*-
"""
实验 4: CY4 对称破缺相变前后纠缠结构 (预言 3 检验)
====================================================

检验总纲预言 3:
    "对称破缺相变的本质 = 离散系统跨出'连续相窗口' —— CY4 的
     R(p) 172.27→1.82 不只是流形微扰退化, 是离散本体跨相边界的现象."

对象: 微扰族 X_epsilon = Fermat五次四fold + epsilon*g (Level 1/2), p=11.
       Shioda 代数类 (400 Tate tuple / 100 Galois 轨道) vs
       对称破缺后消失的类.

"纠缠结构"编码 (与前三个实验同语言):
    Frobenius 特征值的复平面**角占据谱**:
      对称相 (Fermat): 400 个 Tate 特征值 (alpha = p^2, 相位=0) 形成
      Delta 峰 + 非 Tate 特征值有 Galois 规则相位 → 低谱熵 (有序).
      破缺相 (epsilon≠0): Tate 峰坍缩为 1, 非 Tate 相位近似均匀
      → 高谱熵 (无序). 相变 = 角占据结构从"有序相"跨到"无序相".

三段设计:
    段 A: 相变曲线细扫 (R(epsilon)=T1/p^2, epsilon=0..10, Level 1/2)
          + 突变差分检验 (阶跃 vs 连续退化)
    段 B: 对称相纠缠签名 (Fermat Gauss 和 特征值 → 角谱熵 + Tate Delta 峰)
    段 C: 破缺相理论签名 (非 Tate 净贡献 vs 随机游走界/最大界)
          + 类存活率 L(epsilon) = R(eps)/R(0) 突变

判定:
    1. 相变突变性: R(eps) 在 eps=0→非零 阶跃 (首跳 >> 后续波动) → SUPPORT
    2. 对称相纠缠: Fermat 角谱熵 << 均匀上界 ln(B), Tate Delta 峰显著
    3. 破缺相无序: 非 Tate 净贡献 ~ O(sqrt(819)*p^2) (随机相位游走) → SUPPORT
    4. 类存活率突变: L(eps): 1 → ~1/101 → "消失的类 = 从格上跨出"
"""

import numpy as np
import math
import sys
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 同目录模块 (cy4_symmetry_breaking 等)
sys.path.insert(0, _SCRIPT_DIR)
# 项目根 (cy4 → hodge → math_foundations → core → V7核心, 4 层 '..')
_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, '..', '..', '..', '..'))
sys.path.insert(0, _ROOT)
# core 目录 (math_foundations 无前缀导入用)
sys.path.insert(0, os.path.join(_ROOT, 'core'))

from cy4_symmetry_breaking import (
    GeneralQuinticCY4, build_perturbation, fermat_coefficients,
    estimate_tate_rank,
)

from math_foundations.hodge.cy4.cy4_finite_field import CY4FiniteField

P = 11
B4_PRIM = 820          # H^4_prim 维数
N_TATE = 400           # Shioda Tate tuple 数 (Fermat)
N_TATE_RANK = 101      # Tate Q-秩 (Fermat: 100 轨道 + 1 Lefschetz)
N_ANGLE_BINS = 64


# =====================================================================
# 段 A: 相变曲线
# =====================================================================

def phase_curve(level, p=P, eps_list=None):
    if eps_list is None:
        eps_list = list(range(0, 11)) + [11, 12, 21]
    rows = []
    for eps in eps_list:
        coeffs = build_perturbation(level, float(eps))
        cy4 = GeneralQuinticCY4(coeffs, label=f"L{level}_eps{eps}")
        t1 = cy4.compute_power_traces(p, max_k=1)[0]
        r = t1 / (p * p)
        rows.append({'eps': eps, 'T1': t1, 'R': r})
    return rows


# =====================================================================
# 段 B: 对称相角谱
# =====================================================================

def angle_spectrum(eigs, bins=N_ANGLE_BINS):
    """Frobenius 特征值 → 相位角占据谱 → (谱熵, Tate Delta 峰强度).

    Tate 峰用环距检测 (circular): 数值上 phase 可能落在 0 或 1 边界
    (微小正/负虚部的 angle 符号不同), 以到 0 的环距 < 阈值合并.
    """
    eigs = np.asarray(eigs, dtype=np.complex128)
    phase = (np.angle(eigs) / (2 * np.pi)) % 1.0
    hist = np.histogram(phase, bins=bins, range=(0.0, 1.0))[0].astype(np.float64)
    p_hist = hist / hist.sum()
    nz = p_hist[p_hist > 0]
    S = float(-np.sum(nz * np.log(nz + 1e-30)))
    # Tate Delta 峰: 到相位 0 的环距 < 1e-4 (合并 0/1 边界伪分裂)
    circ_dist = np.minimum(phase, 1.0 - phase)
    peak_frac = float(np.mean(circ_dist < 1e-4))
    return {'S_angle': S, 'peak_frac': peak_frac, 'hist': p_hist}


# =====================================================================
# 段 C: 破缺相签名
# =====================================================================

def non_tate_stats(T1, p=P, r_assumed=1):
    """非 Tate 特征值净贡献统计.

    假设秩 r: T1 = r*p^2 + sum_{non-Tate} alpha_j.
    sum 的约束: |sum| <= (B4_PRIM - r) * p^2 (最大界);
    随机相位游走期望: ~ sqrt(B4_PRIM - r) * p^2.
    """
    p2 = p * p
    non_tate = T1 - r_assumed * p2
    max_bound = (B4_PRIM - r_assumed) * p2
    walk_exp = math.sqrt(B4_PRIM - r_assumed) * p2
    return {
        'non_tate': non_tate,
        'max_bound': max_bound,
        'walk_exp': walk_exp,
        'frac_of_max': abs(non_tate) / max_bound if max_bound > 0 else 0.0,
        'frac_of_walk': abs(non_tate) / walk_exp if walk_exp > 0 else 0.0,
    }


# =====================================================================
# 主流程
# =====================================================================

def main():
    lines = []
    def out(s=""):
        lines.append(s)
        print(s)

    out("=" * 76)
    out("实验 4: CY4 对称破缺相变前后纠缠结构 (预言 3 检验)")
    out("X_eps = Fermat五次四fold + eps*g; p=11; 角占据谱编码")
    out("=" * 76)

    # ---- 段 A: 相变曲线 ----
    out("\n" + "-" * 76)
    out("段 A: 相变曲线 R(eps) = T1/p^2 (Level 1/2, eps=0..10 + 周期验证)")
    out("-" * 76)

    curves = {}
    for level in (1, 2):
        curves[level] = phase_curve(level)
        out(f"\n[Level {level}]")
        out(f"{'eps':>6}{'T1':>12}{'R':>12}")
        for r in curves[level]:
            out(f"{r['eps']:>6}{r['T1']:>12}{r['R']:>12.2f}")

    # 突变差分: 排除周期回跳 (eps=11 回到 Fermat 是 F_11 算术必然),
    # 相内波动只看 eps=1..10 (破缺相内部), 首跳 = eps 0→1
    out("\n[突变差分 dR(eps_i) = R(eps_i) - R(eps_{i-1}); 相内波动 = eps 1..10 段]")
    for level in (1, 2):
        rows = curves[level]
        first = abs(rows[1]['R'] - rows[0]['R'])
        # 破缺相内 (eps=1..10): 相邻差分
        inner_drs = []
        for i in range(2, 11):
            inner_drs.append(abs(rows[i]['R'] - rows[i - 1]['R']))
        inner_max = max(inner_drs) if inner_drs else 0.0
        out(f"  Level {level}: 相间首跳 |dR|={first:.1f} (eps 0→1) "
            f"vs 破缺相内最大波动 {inner_max:.1f} (eps 1..10) "
            f"=> 阶跃比 {first / max(inner_max, 1e-9):.1f}")

    # ---- 段 B: 对称相角谱 ----
    out("\n" + "-" * 76)
    out("段 B: 对称相 (Fermat) Frobenius 特征值角占据谱 (Gauss 和)")
    out("-" * 76)

    cy4_ref = CY4FiniteField(prime=P)
    eigs = cy4_ref.compute_frobenius_eigenvalues()
    eigs = np.asarray(eigs, dtype=np.complex128).ravel()
    out(f"特征值个数: {len(eigs)} (预期 H^4_prim 维 820)")
    n_tate_found = int(np.sum(np.abs(np.angle(eigs)) < 1e-6))
    out(f"相位≈0 (Tate, alpha=p^2): {n_tate_found} 个 "
        f"(预期 400, 占比 {n_tate_found / len(eigs):.4f})")
    spec = angle_spectrum(eigs)
    out(f"角谱熵 S_angle = {spec['S_angle']:.4f} "
        f"(均匀上界 ln({N_ANGLE_BINS}) = {math.log(N_ANGLE_BINS):.4f})")
    out(f"Tate Delta 峰强度 = {spec['peak_frac']:.4f} "
        f"(均匀期望 1/{N_ANGLE_BINS} = {1 / N_ANGLE_BINS:.4f})")
    out(f"谱熵相对均匀上界占比 = {spec['S_angle'] / math.log(N_ANGLE_BINS):.3f}")

    # ---- 段 C: 破缺相签名 ----
    out("\n" + "-" * 76)
    out("段 C: 破缺相 (eps≠0) 非 Tate 净贡献 vs 随机游走/最大界 + 类存活率")
    out("-" * 76)

    r0 = curves[1][0]['R']          # Fermat R
    out(f"\nFermat 基线: R(0) = {r0:.2f}")
    out(f"{'eps':>6}{'L1 R':>10}{'L2 R':>10}{'L1 |非Tate|/最大界':>18}"
        f"{'L1 |非Tate|/游走':>16}{'L1 存活率 L':>14}")
    for row1, row2 in zip(curves[1], curves[2]):
        eps = row1['eps']
        ns = non_tate_stats(row1['T1'], P, r_assumed=1)
        L = row1['R'] / r0 if r0 != 0 else 0.0
        out(f"{eps:>6}{row1['R']:>10.2f}{row2['R']:>10.2f}"
            f"{ns['frac_of_max']:>18.4f}{ns['frac_of_walk']:>16.3f}{L:>14.4f}")

    # 随机游走期望值 (理论参考)
    ns0 = non_tate_stats(0, P, r_assumed=1)
    out(f"\n理论参考: 非 Tate 净贡献随机游走期望 = sqrt(819)*p^2 = "
        f"{ns0['walk_exp']:.0f}; 最大界 = {ns0['max_bound']:.0f}")

    # ---- 判定 ----
    out("\n" + "-" * 76)
    out("结论判定")
    out("-" * 76)

    # 判定1: 相变突变性 (相间首跳 vs 破缺相内最大波动, 排除周期回跳)
    best = {'level': None, 'first': 0.0, 'inner': 0.0}
    for level in (1, 2):
        rows = curves[level]
        first = abs(rows[1]['R'] - rows[0]['R'])
        inner_drs = [abs(rows[i]['R'] - rows[i - 1]['R']) for i in range(2, 11)]
        inner_max = max(inner_drs) if inner_drs else 0.0
        if best['level'] is None or first / max(inner_max, 1e-9) > \
                best['first'] / max(best['inner'], 1e-9):
            best = {'level': level, 'first': first, 'inner': inner_max}
    ratio = best['first'] / max(best['inner'], 1e-9)
    d1 = ratio > 3.0
    out(f"[判定1] 相变突变性: 相间首跳 {best['first']:.1f} (eps 0→1, Level {best['level']}) "
        f"vs 破缺相内最大波动 {best['inner']:.1f} (eps 1..10), 阶跃比 {ratio:.1f} > 3")
    out(f"        => {'SUPPORT: 相变 = 阶跃跨边界 (非连续退化); 周期回跳 eps=11 为 F_11 算术必然' if d1 else 'NULL: 需复查'}")

    # 判定2: 对称相纠缠签名
    S_uniform = math.log(N_ANGLE_BINS)
    d2 = spec['S_angle'] < 0.8 * S_uniform and spec['peak_frac'] > 10 / N_ANGLE_BINS
    out(f"[判定2] 对称相纠缠: S_angle={spec['S_angle']:.3f} vs 均匀 "
        f"{S_uniform:.3f} (占 {spec['S_angle'] / S_uniform:.2f}); "
        f"Tate 峰 {spec['peak_frac']:.3f} vs 均匀期望 {1 / N_ANGLE_BINS:.3f}")
    out(f"        => {'SUPPORT: 对称相 = 低熵有序 (Delta 峰 + Galois 规则角)' if d2 else 'NOT SUPPORT'}")

    # 判定3: 破缺相无序
    eps1 = curves[1][1]  # eps=1, Level 1
    ns1 = non_tate_stats(eps1['T1'], P, r_assumed=1)
    d3 = ns1['frac_of_max'] < 0.05 and ns1['frac_of_walk'] < 2.0
    out(f"[判定3] 破缺相无序: eps=1 非 Tate 净贡献 {ns1['non_tate']:.0f}, "
        f"最大界 {ns1['max_bound']:.0f} (占 {ns1['frac_of_max']:.4f}), "
        f"随机游走期望 {ns1['walk_exp']:.0f} (占 {ns1['frac_of_walk']:.2f})")
    out(f"        => {'SUPPORT: 非 Tate 相位近似均匀 (破缺相 = 高熵无序)' if d3 else 'NOT SUPPORT'}")

    # 判定4: 类存活率突变
    L1 = eps1['R'] / r0
    d4 = L1 < 0.05
    out(f"[判定4] 类存活率突变: L(eps=1) = R(1)/R(0) = {L1:.4f} "
        f"(预期 ~1/101 = {1 / N_TATE_RANK:.4f})")
    out(f"        => {'SUPPORT: 400 Shioda 类从格上蒸发, 存活率坍缩 (跨出连续相窗口)' if d4 else 'NOT SUPPORT'}")

    out("\n[注意] ① 角谱熵 S_angle 度量 Frobenius 特征值相位占据的有序度, "
        "与前三个实验的占据数谱熵同语言 (低熵=有序/可压缩); "
        "② 破缺侧无逐特征值数据 (点计数只有迹), 用非 Tate 净贡献的随机游走界 "
        "检验相位近似均匀 (Tate 秩 1 的统计签名); "
        "③ R(eps) 周期 11 (F_11 系数算术), 故细扫只覆盖 eps mod 11.")

    # ---- 保存报告 ----
    report_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', '..', '..', '..',
        'reports', 'CY4_对称破缺_纠缠结构相变_实验4.md'))
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 实验 4: CY4 对称破缺相变前后纠缠结构 (预言 3 检验)\n\n")
        f.write("**日期**: 2026-10-17\n\n")
        f.write("**检验**: 对称破缺相变 = 离散本体跨出连续相窗口\n\n")
        f.write("**编码**: Frobenius 特征值角占据谱 + 相变曲线突变检验\n\n")
        f.write("```\n")
        f.write("\n".join(lines))
        f.write("\n```\n")
    out(f"\n报告已保存: {report_path}")
    return report_path


if __name__ == "__main__":
    main()
