# -*- coding: utf-8 -*-
"""
实验 3: Delsarte K3 超越子空间投影的占据结构 (预言 2 最强形式)
================================================================

检验: "幻影类(超越)在格上无占据结构".

几何事实 (已勘察): _transcendental_basis 前 2 行严格为零,
超越方向与 NS 格平面完全正交 ⇒ 投影到 NS 平面恒为零点.
这是"无占据"的第一层证据 (正交性本身), 但单点占据无信息量.

实现: 对方向/点集合做一致的 "集合 → z-score → PCA 主 2D 平面投影
      → 占据数矩阵 → SVD 谱 + FFT 谱":
        G_algebra : 代数格点集合 (32 格点) → PCA 2D → 占据数
                    (格点天然在 2D, 投影保真 → 预期保持格占据结构)
        T_transc  : 超越方向集合 (30 随机单位方向) → PCA 2D → 占据数
                    (18D 各向同性 → 投影散布 → 预期无格占据结构)
        R_random  : 随机连续点 (30 随机 2D 点) → 同管道 → 占据数
                    (管道对照: 超越投影若与随机连续无差异 → 无隐藏结构)
    单类级:
        E_curves  : 25 曲线整点 → PCA 2D → 占据数 (代数参照)
        T_18basis : 18 个超越基向量 (确定性) → PCA 2D → 占据数

判定:
    1. G_algebra vs T_transc : 代数显著更低 → "幻影类在格上无占据结构"
    2. T_transc vs R_random  : 无显著差异 → "超越投影无隐藏结构"
    3. E_curves vs T_18basis : 单类级同判定 1

物理语义: 可实现类"占据"离散格 (低秩 + Bragg, 可压缩/可纠错);
幻影类与格正交, 降维投影后呈连续散布 (无占据, 不可实现).
"""

import numpy as np
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from k3_delsarte_occupancy_spectrum import (
    occupancy_matrix, svd_metrics, fft_metrics, analyze_occupancy,
    welch_ttest, summarize, fmt_mean_std,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..'))
from math_foundations.hodge.k3.k3_delsarte_full import DelsarteK3Full

N_SEEDS = 20           # 分布级样本数
N_DIR = 30             # 超越/随机组每样本方向数 (格点 32, 相近稀疏度)
N_TRANS_BASIS = 18     # 超越基向量数


# =====================================================================
# PCA 2D 投影 (z-score 标准化后取前 2 主成分)
# =====================================================================

def pca_2d(points: np.ndarray) -> np.ndarray:
    """
    点集 (n×d) → z-score → 协方差前 2 特征向量 → 2D 投影坐标 (n×2).
    平移/尺度不变; 降维方式对代数/超越/随机一致.
    """
    X = np.asarray(points, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    cov = Z.T @ Z / max(Z.shape[0] - 1, 1)
    w, v = np.linalg.eigh(cov)          # 升序
    v2 = v[:, -2:]                       # 前 2 主成分 (列)
    proj = Z @ v2
    return proj


def transc_directions(n_dir, rng, dk3):
    """随机单位超越方向: 18D 高斯 → _transcendental_basis 映射 → 20D 单位化. """
    tb = dk3._transcendental_basis      # (20, 18), 列单位正交
    g = rng.standard_normal(size=(n_dir, 18))
    vecs = g @ tb.T                     # (n_dir, 20)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return vecs / norms


def lattice_points_20d(dk3, max_norm=15.0):
    """NS 格点池嵌入 20D (前 2 维整点坐标). """
    pts2 = dk3.ns.generate_lattice_points(max_norm)
    pts = np.zeros((len(pts2), 20))
    pts[:, :2] = pts2
    return pts


# =====================================================================
# 组运行
# =====================================================================

def run_pca_group(make_points, n_samples, seed_base=0):
    metrics = []
    for i in range(n_samples):
        rng = np.random.default_rng(seed_base + i)
        pts = make_points(i, rng)
        proj = pca_2d(pts)
        metrics.append(analyze_occupancy(proj))
    return metrics


def main():
    lines = []
    def out(s=""):
        lines.append(s)
        print(s)

    out("=" * 76)
    out("实验 3: Delsarte K3 超越子空间投影的占据结构 (预言 2 最强形式)")
    out("检验: 幻影类(超越)在格上无占据结构")
    out("=" * 76)

    dk3 = DelsarteK3Full(t_param=0.5)
    pool = lattice_points_20d(dk3)
    curves = np.array([c['class'] for c in dk3._curves])
    tb = dk3._transcendental_basis

    out(f"\n[Delsarte K3] t={dk3.t}, rho={dk3.rho}, h^11={dk3.h11}, "
        f"超越 = {dk3.transcendental_in_h11} 维")
    out(f"超越基前 2 行绝对值和 = {np.abs(tb[:2]).sum():.0f} "
        f"(与 NS 格平面严格正交, 投影恒零 = 正交性第一层证据)")
    out(f"格点池 {len(pool)} 点; 曲线类 {len(curves)} 个整点")

    # ---- 分布级 ----
    out("\n" + "-" * 76)
    out("分布级 (每样本 30 方向/点 × 20 种子): 集合 → PCA 2D → 占据数谱")
    out("-" * 76)

    groups = {}
    groups['G_代数格点'] = run_pca_group(
        lambda i, rng: pool[rng.choice(len(pool), 32, replace=True)],
        N_SEEDS, 0)
    groups['T_超越方向'] = run_pca_group(
        lambda i, rng: transc_directions(N_DIR, rng, dk3),
        N_SEEDS, 1000)
    groups['R_随机连续'] = run_pca_group(
        lambda i, rng: rng.uniform(-1, 1, size=(N_DIR, 2)),
        N_SEEDS, 2000)

    out(f"\n{'组':<14}{'S_svd':>12}{'S_fft':>12}{'lofrac':>10}"
        f"{'eff_rank':>10}{'n_occ':>8}")
    for name, g in groups.items():
        s = summarize(g)
        out(f"{name:<14}{fmt_mean_std(s['S_svd']):>12}"
            f"{fmt_mean_std(s['S_fft']):>12}"
            f"{fmt_mean_std(s['lofrac'],3):>10}"
            f"{fmt_mean_std(s['eff_rank'],1):>10}"
            f"{int(s['n_occ'][0]):>8}")

    out("\n[分布级 Welch t 检验 / Cohen's d]")
    vals = {n: {k: np.array([m[k] for m in g]) for k in
                ['S_svd', 'S_fft', 'lofrac', 'eff_rank']}
            for n, g in groups.items()}
    pairs = [
        ('G_代数格点', 'T_超越方向', '核心: 代数(2D格) vs 超越(18D降维) 占据结构'),
        ('T_超越方向', 'R_随机连续', '超越投影 vs 随机连续 (有无隐藏结构)'),
    ]
    for key in ['S_svd', 'S_fft', 'lofrac']:
        for (na, nb, label) in pairs:
            t, p, d = welch_ttest(vals[na][key], vals[nb][key])
            out(f"  {key:>7}: {na} vs {nb}  [{label}]  t={t:.3f} "
                f"p={p:.4f}  d={d:.3f}")

    # 超越方向的 PCA 主成分占比 (各向同性诊断)
    rng_pc = np.random.default_rng(1000)
    tb_dir = transc_directions(N_DIR, rng_pc, dk3)
    Z = (tb_dir - tb_dir.mean(axis=0)) / (tb_dir.std(axis=0) + 1e-12)
    cov = Z.T @ Z / (Z.shape[0] - 1)
    w = np.linalg.eigvalsh(cov)[::-1]
    out(f"\n[超越方向集合 PCA 主成分占比] top3: "
        f"{w[0] / w.sum():.3f}, {w[1] / w.sum():.3f}, {w[2] / w.sum():.3f} "
        f"(各向同性 ⇒ 平坦, 无主导平面)")
    wg = np.linalg.eigvalsh(pool[pool[:, 0] ** 2 + pool[:, 1] ** 2 < 1e30][:, :2]
                            .T @ pool[pool[:, 0] ** 2 + pool[:, 1] ** 2 < 1e30][:, :2]
                            / 31)[::-1]
    out(f"[代数格点集合协方差特征占比] top2: "
        f"{wg[0] / wg.sum():.3f}, {wg[1] / wg.sum():.3f} "
        f"(格点 2D 满秩 ⇒ 双轴各占 ~0.5)")

    # ---- 单类级 (修正: 代数用自然坐标直接占据数, 超越用 PCA 降维) ----
    out("\n" + "-" * 76)
    out("单类级 (固定集合 × 20): 代数自然坐标 vs 超越 PCA 降维")
    out("-" * 76)

    # 代数: 25 曲线整点 → 自然 2D 坐标直接占据数 (不 PCA, 因为代数活在格上)
    def make_curves_direct(i, rng):
        return curves                        # (25,2), 2D 整点

    # 代数经 PCA (展示旋转伪影: 规则小矩形格被 z-score+PCA 坐标混合破坏)
    def make_curves_pca(i, rng):
        pts = np.zeros((25, 20))
        pts[:, :2] = curves
        return pts

    # 超越: 25 随机方向 → PCA 2D 降维 (与 E 同点数, 公平稀疏度)
    def make_transc_25(i, rng):
        return transc_directions(25, rng, dk3)

    # 超越: 18 基向量 → PCA 2D (参考)
    def make_transc_basis(i, rng):
        return tb.T                            # 18 个基向量 (行 = 方向)

    def run_direct(make_points, n_samples, seed_base=0):
        metrics = []
        for i in range(n_samples):
            rng = np.random.default_rng(seed_base + i)
            pts = make_points(i, rng)
            metrics.append(analyze_occupancy(np.asarray(pts)))
        return metrics

    single = {
        'E_曲线直接': run_direct(make_curves_direct, N_SEEDS, 3000),
        'E_曲线PCA': run_pca_group(make_curves_pca, N_SEEDS, 3100),
        'T_25方向PCA': run_pca_group(make_transc_25, N_SEEDS, 4000),
        'T_18基PCA': run_pca_group(make_transc_basis, N_SEEDS, 4100),
    }

    out(f"\n{'组':<14}{'S_svd':>12}{'S_fft':>12}{'lofrac':>10}"
        f"{'eff_rank':>10}{'n_occ':>8}")
    for name, g in single.items():
        s = summarize(g)
        out(f"{name:<14}{fmt_mean_std(s['S_svd']):>12}"
            f"{fmt_mean_std(s['S_fft']):>12}"
            f"{fmt_mean_std(s['lofrac'],3):>10}"
            f"{fmt_mean_std(s['eff_rank'],1):>10}"
            f"{int(s['n_occ'][0]):>8}")

    out("\n[单类级 Welch t 检验 / Cohen's d]")
    sval = {n: {k: np.array([m[k] for m in g]) for k in
                ['S_svd', 'S_fft', 'lofrac', 'eff_rank']}
            for n, g in single.items()}
    for key in ['S_svd', 'S_fft']:
        t, p, d = welch_ttest(sval['E_曲线直接'][key],
                              sval['T_25方向PCA'][key])
        out(f"  {key:>6}: E_曲线直接 vs T_25方向PCA  [核心: 代数自然格占据 vs 超越降维无占据]  "
            f"t={t:.3f} p={p:.4f} d={d:.3f}")
        t, p, d = welch_ttest(sval['E_曲线直接'][key],
                              sval['E_曲线PCA'][key])
        out(f"  {key:>6}: E_曲线直接 vs E_曲线PCA  [伪影对照: PCA 旋转是否破坏代数格占据]  "
            f"t={t:.3f} p={p:.4f} d={d:.3f}")

    # ---- 结论判定 ----
    out("\n" + "-" * 76)
    out("结论判定")
    out("-" * 76)

    sG = summarize(groups['G_代数格点'])
    sT = summarize(groups['T_超越方向'])
    sR = summarize(groups['R_随机连续'])
    sE = summarize(single['E_曲线直接'])
    sEp = summarize(single['E_曲线PCA'])
    sB = summarize(single['T_25方向PCA'])

    out("[判定1] 核心: 代数格点 vs 超越方向 (PCA 2D 投影后占据结构):")
    out(f"        G_代数: S_svd={sG['S_svd'][0]:.3f}, S_fft={sG['S_fft'][0]:.3f}, "
        f"eff_rank={sG['eff_rank'][0]:.1f}")
    out(f"        T_超越: S_svd={sT['S_svd'][0]:.3f}, S_fft={sT['S_fft'][0]:.3f}, "
        f"eff_rank={sT['eff_rank'][0]:.1f}")
    d1 = (sG['S_svd'][0] < sT['S_svd'][0] and sG['S_fft'][0] < sT['S_fft'][0])
    out(f"        => {'SUPPORT: 代数在格上占据, 超越无占据结构 (预言2最强形式)' if d1 else 'NOT SUPPORT'}")

    out("[判定2] 超越投影 vs 随机连续 (有无隐藏结构):")
    out(f"        T_超越: S_svd={sT['S_svd'][0]:.3f}, S_fft={sT['S_fft'][0]:.3f}")
    out(f"        R_随机: S_svd={sR['S_svd'][0]:.3f}, S_fft={sR['S_fft'][0]:.3f}")
    d2 = abs(sT['S_svd'][0] - sR['S_svd'][0]) < 0.3
    out(f"        => {'无差异 (超越投影 = 随机连续, 无隐藏格结构)' if d2 else '有差异 (超越投影存在未预期结构, 需复查)'}")

    out("[判定3] 单类级 (修正后): 代数自然坐标 vs 超越 PCA 降维:")
    out(f"        E_直接: S_svd={sE['S_svd'][0]:.3f}, S_fft={sE['S_fft'][0]:.3f}, "
        f"eff_rank={sE['eff_rank'][0]:.1f}")
    out(f"        T_25dir: S_svd={sB['S_svd'][0]:.3f}, S_fft={sB['S_fft'][0]:.3f}, "
        f"eff_rank={sB['eff_rank'][0]:.1f}")
    d3 = (sE['S_svd'][0] < sB['S_svd'][0] and sE['S_fft'][0] < sB['S_fft'][0])
    out(f"        => {'SUPPORT: 代数自然格占据 ≪ 超越降维无占据 (单类级)' if d3 else 'NOT SUPPORT'}")
    out(f"        伪影对照 E_直接 vs E_PCA: S_svd {sE['S_svd'][0]:.3f} vs {sEp['S_svd'][0]:.3f} "
        f"(PCA 旋转破坏规则小矩形格 ⇒ 证明单类级必须用自然坐标)")

    out("\n[注意] 三层证据: ① 正交性 (超越基前 2 行严格为零, 投影 NS 平面恒零); "
        "② PCA 2D 投影后占据数谱 (本实验核心); "
        "③ 超越方向 PCA 主成分平坦 (各向同性, 无主导平面 ⇒ 无格轴). "
        "对照 R_随机连续隔离 'PCA→网格→谱' 管道效应, 确保差异归因于对象本质.")

    # ---- 保存报告 ----
    report_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', '..', '..', '..',
        'reports', 'Delsarte_K3_超越投影_占据结构_实验3.md'))
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 实验 3: Delsarte K3 超越子空间投影的占据结构 (预言 2 最强形式)\n\n")
        f.write("**日期**: 2026-10-17\n\n")
        f.write("**检验**: 幻影类(超越)在格上无占据结构\n\n")
        f.write("**编码**: 集合 → z-score → PCA 主 2D 平面投影 → 占据数矩阵 → SVD/FFT 谱\n\n")
        f.write("```\n")
        f.write("\n".join(lines))
        f.write("\n```\n")
    out(f"\n报告已保存: {report_path}")
    return report_path


if __name__ == "__main__":
    main()
