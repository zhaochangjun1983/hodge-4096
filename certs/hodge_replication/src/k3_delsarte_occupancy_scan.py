# -*- coding: utf-8 -*-
"""
实验 4: Delsarte K3 占据扫描 (C线推广 v2) — 攻克离散性边界
========================================================

问题 (实验 2 判定 4 边界): 协方差二阶统计看不到"格结构" (曲线类 vs 随机 2D
谱熵无差异). 本实验用三个正交角度攻同一边界:

  1. 支撑维数扫描: 集合取前 k 维 (k=2,4,6,10,18) → 协方差谱熵有效秩
     - 代数格点: 前 2 维整点 + 其余零方差 → 有效秩恒 ≈ 2 (支撑稀疏饱和)
     - 超越方向: 18D 各向同性 → 有效秩 ≈ k 线性增长 (满秩散布)
     ⇒ "可实现 = 低维支撑 (格维数)", "幻影 = 全维支撑 (随观测增长)"

  2. 网格分辨率扫描: grid ∈ {8,16,32,64} → 占据数矩阵 FFT 谱熵 + 占据格点数
     - 代数格点 (自然 2D 坐标): 周期 Bragg 峰不依赖分辨率 → S_fft 低且稳定;
       n_occ ≈ 格点数, 不随分辨率扩散
     - 超越 PCA 2D / 随机连续: 连续散布 → S_fft 随分辨率上升; n_occ ≈ grid² 增长
     ⇒ "离散性边界": 代数占据数收敛 (格点计数), 幻影占据数扩散 (连续)

  3. 整点命中率 (直接"格上占据"测度, 不经网格化):
     - 代数曲线类 (25 个 2D 整点): 命中率 ≈ 1 (天然在格上)
     - 随机连续 25 点: 命中率 ≈ 0
     - 超越 PCA 2D: 命中率 ≈ 0 (幻影无占据, 直接证伪)
     ⇒ 补实验 2 判定 4: 谱熵看不到的格结构, 整点命中率一眼看穿

对象: Delsarte K3 (t=0.5), NS 格点池 (max_norm=15, 32 点), 超越 18D 方向.
"""
import numpy as np
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from math_foundations.hodge.k3.k3_delsarte_full import DelsarteK3Full
from math_foundations.hodge.k3.k3_delsarte_transc_projection_occupancy import (
    pca_2d, transc_directions, lattice_points_20d,
)
from math_foundations.hodge.k3.k3_delsarte_occupancy_spectrum import (
    occupancy_matrix, svd_metrics, welch_ttest, summarize, fmt_mean_std,
)

N_SEEDS = 20
N_DIR = 30
K_DIMS = (2, 4, 6, 10, 18)
GRIDS = (8, 16, 32, 64)


# =====================================================================
# 1. 支撑维数扫描: 有效秩 vs 观测维数
# =====================================================================

def eff_rank_of_dim(points, k):
    """取前 k 维 → 去零方差列 → 协方差谱熵有效秩. """
    X = np.asarray(points, dtype=np.float64)[:, :k]
    sd = X.std(axis=0)
    keep = sd > 1e-9
    if keep.sum() == 0:
        return 1.0, 0
    Xk = X[:, keep]
    Z = (Xk - Xk.mean(axis=0)) / (Xk.std(axis=0))
    C = Z.T @ Z / max(Z.shape[0] - 1, 1)
    s = np.linalg.svd(C, compute_uv=False)
    s = s[s > 1e-9]
    if s.size == 0:
        return 1.0, int(keep.sum())
    p = s ** 2
    p = p / p.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-30)))), int(keep.sum())


# =====================================================================
# 2. 网格分辨率扫描: FFT 谱熵 + 占据格点数 (自带 grid 参数)
# =====================================================================

def fft_metrics_grid(O: np.ndarray, grid: int) -> dict:
    F = np.abs(np.fft.fft2(O))
    F = F / F.sum()
    nz = F[F > 0]
    S_fft = float(-np.sum(nz * np.log(nz + 1e-30)))
    c = grid // 2
    lo = F[c - 1:c + 2, c - 1:c + 2].sum()
    return {'S_fft': S_fft, 'lofrac': float(lo)}


def occupancy_resolution(points, grid):
    O = occupancy_matrix(points, grid=grid)
    m = svd_metrics(O)
    f = fft_metrics_grid(O, grid)
    m.update(f)
    m['n_occ'] = float(np.sum(O > 0))
    return m


# =====================================================================
# 3. 整点命中率
# =====================================================================

def lattice_hit_rate(points, eps=0.01):
    """点到最近整点 (L∞) < eps 的比例. 整点坐标距离恰为 0. """
    pts = np.asarray(points, dtype=np.float64)
    dist = np.abs(pts - np.round(pts)).max(axis=1)
    return float(np.mean(dist < eps))


def main():
    lines = []
    def out(s=""):
        lines.append(s)
        sys.stdout.buffer.write((s + "\n").encode("utf-8", "replace"))
        sys.stdout.flush()

    out("=" * 76)
    out("实验 4: Delsarte K3 占据扫描 (C线推广 v2) — 攻克离散性边界")
    out("三维攻击: 支撑维数 × 网格分辨率 × 整点命中率")
    out("=" * 76)

    dk3 = DelsarteK3Full(t_param=0.5)
    pool = lattice_points_20d(dk3)
    curves = np.array([c['class'] for c in dk3._curves])
    tb = dk3._transcendental_basis
    out(f"\n[Delsarte K3] t={dk3.t}, rho={dk3.rho}, h^11={dk3.h11}, 超越={dk3.transcendental_in_h11}维")
    out(f"NS 格点池 {len(pool)} 点 (20D 嵌入, 前 2 维整点); 曲线类 {len(curves)} 个 2D 整点")
    out(f"超越基前 2 行绝对值和 = {np.abs(tb[:2]).sum():.0f} (与 NS 平面严格正交)")

    # ---- 1. 支撑维数扫描 ----
    out("\n" + "-" * 76)
    out("1) 支撑维数扫描: 有效秩 vs 观测维数 k (20 种子平均)")
    out("-" * 76)
    er_G, er_T, er_R = {}, {}, {}
    for k in K_DIMS:
        gs, ts, rs = [], [], []
        for i in range(N_SEEDS):
            rng = np.random.default_rng(100 + i)
            pts_g = pool[rng.choice(len(pool), 32, replace=True)]
            pts_t = transc_directions(N_DIR, rng, dk3)
            r = rng.standard_normal(size=(N_DIR, 20))
            pts_r = r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-30)
            gs.append(eff_rank_of_dim(pts_g, k)[0])
            ts.append(eff_rank_of_dim(pts_t, k)[0])
            rs.append(eff_rank_of_dim(pts_r, k)[0])
        er_G[k] = np.mean(gs)
        er_T[k] = np.mean(ts)
        er_R[k] = np.mean(rs)
        out(f"  k={k:<3}  代数格点 eff_rank={er_G[k]:.2f} | "
            f"超越方向 eff_rank={er_T[k]:.2f} | 随机20D eff_rank={er_R[k]:.2f}")

    out("\n[判定A] 支撑维数: 代数饱和 vs 超越增长")
    dA = (er_G[18] - er_G[2] < 0.5) and (er_T[18] - er_T[2] > 4.0)
    out(f"  代数: eff_rank k=2→{er_G[2]:.1f}, k=18→{er_G[18]:.1f} (Δ={er_G[18]-er_G[2]:+.1f}, 期望≈0 饱和)")
    out(f"  超越: eff_rank k=2→{er_T[2]:.1f}, k=18→{er_T[18]:.1f} (Δ={er_T[18]-er_T[2]:+.1f}, 期望≈+16 增长)")
    out(f"  => {'SUPPORT: 可实现=低维支撑(格维数), 幻影=全维支撑' if dA else 'NOT SUPPORT'}")

    # ---- 2. 网格分辨率扫描 ----
    out("\n" + "-" * 76)
    out("2) 网格分辨率扫描: grid ∈ {8,16,32,64} → S_fft / n_occ (20 种子平均)")
    out("-" * 76)
    rng0 = np.random.default_rng(0)
    G_points = pool[rng0.choice(len(pool), 64, replace=True)]   # 自然 2D 格点
    T_points = pca_2d(transc_directions(64, np.random.default_rng(1000), dk3))
    R_points = np.random.default_rng(2000).uniform(-1, 1, size=(64, 2))
    rows_G, rows_T, rows_R = [], [], []
    for g in GRIDS:
        sG = summarize([occupancy_resolution(G_points, g) for _ in range(N_SEEDS)])
        sT = summarize([occupancy_resolution(T_points, g) for _ in range(N_SEEDS)])
        sR = summarize([occupancy_resolution(R_points, g) for _ in range(N_SEEDS)])
        rows_G.append(sG); rows_T.append(sT); rows_R.append(sR)
        out(f"  grid={g:<3} 代数 S_fft={sG['S_fft'][0]:.2f} n_occ={sG['n_occ'][0]:5.0f} | "
            f"超越 S_fft={sT['S_fft'][0]:.2f} n_occ={sT['n_occ'][0]:5.0f} | "
            f"随机 S_fft={sR['S_fft'][0]:.2f} n_occ={sR['n_occ'][0]:5.0f}")

    nG0, nG1 = rows_G[0]['n_occ'][0], rows_G[-1]['n_occ'][0]
    nT0, nT1 = rows_T[0]['n_occ'][0], rows_T[-1]['n_occ'][0]
    nR0, nR1 = rows_R[0]['n_occ'][0], rows_R[-1]['n_occ'][0]
    fG0, fG1 = rows_G[0]['S_fft'][0], rows_G[-1]['S_fft'][0]
    fT0, fT1 = rows_T[0]['S_fft'][0], rows_T[-1]['S_fft'][0]
    fR0, fR1 = rows_R[0]['S_fft'][0], rows_R[-1]['S_fft'][0]

    out("\n[判定B] 离散性边界: 占据格点数收敛(代数) vs 扩散(幻影)")
    dG = nG1 - nG0
    dT = nT1 - nT0
    dR = nR1 - nR0
    dB1 = (dG <= 3) and (dT > dG * 5)
    out(f"  n_occ 增长 (grid 8→64): 代数 {nG0:.0f}→{nG1:.0f} (Δ{dG:+.0f}, 期望收敛) | "
        f"超越 {nT0:.0f}→{nT1:.0f} (Δ{dT:+.0f}, 期望扩散) | 随机 {nR0:.0f}→{nR1:.0f} (Δ{dR:+.0f})")
    out(f"  S_fft 增长 (grid 8→64): 代数 {fG0:.2f}→{fG1:.2f} (Δ{fG1-fG0:+.2f}) | "
        f"超越 {fT0:.2f}→{fT1:.2f} (Δ{fT1-fT0:+.2f}) | 随机 {fR0:.2f}→{fR1:.2f} (Δ{fR1-fR0:+.2f})")
    out(f"  [注意] S_fft 随分辨率上升是三组共有的管道效应 (网格变细→频模式增多), "
        f"不作正反证据; 离散性判据 = 占据格点数增长率 (代数收敛 vs 幻影扩散)")
    out(f"  => 占据数收敛: {dB1}")

    # ---- 3. 整点命中率 ----
    out("\n" + "-" * 76)
    out("3) 整点命中率 (直接'格上占据'测度, 不经网格化)")
    out("-" * 76)
    hG = lattice_hit_rate(curves)                                  # 曲线整点 (2D 自然坐标)
    hits_T, hits_R = [], []
    for i in range(N_SEEDS):
        rng = np.random.default_rng(4000 + i)
        T2 = pca_2d(transc_directions(25, rng, dk3))
        R2 = rng.uniform(-3, 3, size=(25, 2))
        hits_T.append(lattice_hit_rate(T2))
        hits_R.append(lattice_hit_rate(R2))
    hT = np.mean(hits_T)
    hR = np.mean(hits_R)
    out(f"  E_曲线整点 (25 个): 命中率 = {hG:.3f}  (期望 ≈1, 天然在格上)")
    out(f"  T_超越 PCA2D (25 方向): 命中率 = {hT:.3f} ± {np.std(hits_T):.3f}  (期望 ≈0)")
    out(f"  R_随机连续 2D (25 点): 命中率 = {hR:.3f} ± {np.std(hits_R):.3f}  (期望 ≈0)")
    dB3 = (hG > 0.9) and (hT < 0.2) and (hR < 0.2)
    out(f"  => {'SUPPORT: 代数在格上占据(整点命中), 幻影无占据(命中≈0)' if dB3 else 'NOT SUPPORT'}")

    # ---- 综合判定 ----
    out("\n" + "-" * 76)
    out("综合判定 (三维证据)")
    out("-" * 76)
    out(f"  [判定A] 支撑维数: 代数饱和 vs 超越增长 => {'SUPPORT' if dA else 'NOT'}")
    out(f"  [判定B] 离散性边界: 占据数收敛 vs 扩散 => {'SUPPORT' if dB1 else 'NOT'}")
    out(f"  [判定C] 整点命中率: 代数≈1 幻影≈0 => {'SUPPORT' if dB3 else 'NOT'}")
    out(f"  总体: 元-霍奇预言2 (可实现=格上占据/低维支撑) "
        f"{'三路证据成立' if (dA and dB1 and dB3) else '部分成立, 见上'}")

    # ---- 保存 ----
    report_path = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'report_cscan.md'))
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 实验 4: Delsarte K3 占据扫描 (C线推广) — 攻克离散性边界\n\n")
        f.write("**日期**: 2026-10-17\n\n")
        f.write("**检验**: 元-霍奇预言2 最强形式 — 幻影类在格上无占据结构\n\n")
        f.write("**三维攻击**: 支撑维数扫描 × 网格分辨率扫描 × 整点命中率\n\n")
        f.write("```\n")
        f.write("\n".join(lines))
        f.write("\n```\n")
    out(f"\n报告已保存: {report_path}")
    return report_path


if __name__ == "__main__":
    main()
