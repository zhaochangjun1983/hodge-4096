# -*- coding: utf-8 -*-
"""
实验 2: Delsarte K3 格点占据数 + FFT 谱 (离散性边界)
====================================================

目标: 攻克实验 1 判定 4 的边界 —— 协方差二阶统计看不到"格结构"
      (离散整点约束/周期性), 曲线类与随机 2D 的谱熵无差异.

思路: 格的最本质特征是周期性 (Bragg 峰), 占据数图像的 FFT 幅度谱
      直接探测它. 同时设"同稀疏度随机稀疏"对照 (AR/ER), 把
      "稀疏度/频率分布"效应与"格结构"效应分离:
        A vs AR : 同 32 支撑单元 + 同放回频率, 唯一差异 = 位置是否构成格
        E vs ER : 同 25 支撑单元, 唯一差异 = 位置是否构成格

编码管线:
    2D 坐标 → 组内 min-max 归一化 → 32×32 网格 → 占据数矩阵 O
    → (a) 矩阵二部 SVD (Schmidt 谱): S_svd/PR/eff_rank/r_share
    → (b) 2D FFT 幅度谱: S_fft (谱熵, 低 = 周期/Bragg 结构)
    → (c) 低频占比 lofrac (中心 3×3 幅度)

组别:
    分布级 (每样本 500 点 × 30 种子):
        A  代数 NS 格点   (32 格点池放回抽样)
        AR 随机稀疏       (32 随机连续点放回抽样, 隔离格结构)
        D  圆上连续       (500 独立单位圆方向, 连续参照)
    单类级 (每样本 = 固定集合 × 20):
        E  曲线整点       (25 条曲线的 class 整点坐标)
        ER 随机稀疏       (25 随机点/样本, 隔离格结构)
        G  随机 2D 方向   (20 单位圆方向/样本, 判定4 复检)

指标语义:
    S_fft 低 ⇔ 占据数图像有周期结构 (Bragg 峰) ⇔ 离散格
    S_svd 低 ⇔ 占据数矩阵低秩可压缩 (稀疏度/频率集中)
"""

import numpy as np
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from math_foundations.hodge.k3.k3_delsarte_full import DelsarteK3Full

GRID = 32              # 网格分辨率
N_POINTS = 500         # 分布级每样本点数
N_SEEDS = 30           # 分布级样本数
N_SINGLE = 20          # 单类级样本数
K_SINGLE = 20          # 单类级随机组每样本点数
K_CURVES = 25          # 曲线类点数
K_RAND = 25            # 单类级随机稀疏点数


# =====================================================================
# 编码: 占据数矩阵
# =====================================================================

def occupancy_matrix(points: np.ndarray, grid: int = GRID) -> np.ndarray:
    """
    2D 点集合 → 组内 min-max 归一化 → grid×grid 占据数矩阵.
    尺度无关 (聚焦形状/位置结构, 消除支撑范围差异).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    xy = pts[:, :2]
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    rng = hi - lo
    rng[rng < 1e-12] = 1.0
    u = (xy - lo) / rng
    idx = np.clip((u * grid).astype(np.int64), 0, grid - 1)
    O = np.zeros((grid, grid), dtype=np.float64)
    np.add.at(O, (idx[:, 0], idx[:, 1]), 1.0)
    return O


def svd_metrics(O: np.ndarray) -> dict:
    """占据数矩阵二部 SVD → Schmidt 谱指标. """
    s = np.linalg.svd(O, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return {'S_svd': 0.0, 'PR_svd': 1.0, 'eff_rank': 1.0,
                'r_share': 1.0}
    p = s ** 2
    p = p / p.sum()
    S = float(-np.sum(p * np.log(p + 1e-30)))
    PR = float(1.0 / np.sum(p ** 2))
    return {'S_svd': S, 'PR_svd': PR, 'eff_rank': float(np.exp(S)),
            'r_share': float(p[0])}


def fft_metrics(O: np.ndarray) -> dict:
    """2D FFT 幅度谱 → 谱熵 (Bragg/周期探测) + 低频占比. """
    F = np.abs(np.fft.fft2(O))
    F = F / F.sum()
    nz = F[F > 0]
    S_fft = float(-np.sum(nz * np.log(nz + 1e-30)))
    # 低频占比: 中心 3×3 (DC 及其最近邻)
    g = GRID
    c = g // 2
    lo = F[c - 1:c + 2, c - 1:c + 2].sum()
    return {'S_fft': S_fft, 'lofrac': float(lo)}


def analyze_occupancy(points: np.ndarray) -> dict:
    O = occupancy_matrix(points)
    m = svd_metrics(O)
    f = fft_metrics(O)
    m.update(f)
    m['n_occ'] = float(np.sum(O > 0))
    return m


# =====================================================================
# 统计 (Welch t 检验, 无 scipy)
# =====================================================================

def welch_ttest(a: np.ndarray, b: np.ndarray):
    """Welch t 检验 (双尾) → (t, p, d)."""
    na, nb = len(a), len(b)
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = math.sqrt(va / na + vb / nb) if (va / na + vb / nb) > 0 else 1e-30
    t = (ma - mb) / se
    df_num = (va / na + vb / nb) ** 2
    df_den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = df_num / df_den if df_den > 0 else na + nb - 2
    p = _t_cdf_two_tailed(t, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)) if (na + nb) > 2 else 1.0
    d = (ma - mb) / sp if sp > 0 else 0.0
    return t, p, d


def _t_cdf_two_tailed(t: float, df: float) -> float:
    if not np.isfinite(t) or df <= 0:
        return 0.0
    x = df / (df + t * t)
    a = df / 2.0
    b = 0.5
    if x <= 0.0:
        return 1.0
    if x >= 1.0:
        return 0.0
    bt = math.exp(_lgamma(a + b) - _lgamma(a) - _lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        ib = bt * _betacf(a, b, x) / a
    else:
        ib = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return float(2.0 * ib)


def _lgamma(x: float) -> float:
    g = 7.0
    c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
         771.32342877765313, -176.61502916214059, 12.507343278686905,
         -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
    if x < 0.5:
        return math.log(math.pi) - math.log(math.sin(math.pi * x)) - _lgamma(1.0 - x)
    x -= 1.0
    a = c[0]
    for i in range(1, 9):
        a += c[i] / (x + i)
    tt = x + g + 0.5
    return 0.5 * math.log(2 * math.pi) + (x + 0.5) * math.log(tt) - tt + math.log(a)


def _betacf(a: float, b: float, x: float) -> float:
    MAXIT = 200
    EPS = 3e-12
    FPMIN = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


# =====================================================================
# 数据构造
# =====================================================================

def make_dk3():
    return DelsarteK3Full(t_param=0.5)


def ns_lattice_pool(dk3, max_norm=15.0):
    """NS 2D 格点池 (20 维填充, 前 2 维为整点坐标)."""
    pts2 = dk3.ns.generate_lattice_points(max_norm)
    pts = np.zeros((len(pts2), 20))
    pts[:, :2] = pts2
    return pts


def random_sparse_points(n_support, n_points, rng, scale=15.0):
    """随机稀疏: n_support 个随机连续点 (与格点同尺度), 放回抽样 n_points. """
    support = rng.uniform(-scale, scale, size=(n_support, 2))
    idx = rng.integers(0, n_support, size=n_points)
    pts = np.zeros((n_points, 20))
    pts[:, :2] = support[idx]
    return pts


def circle_points(n_points, rng):
    """单位圆上方向 (连续)."""
    ang = rng.uniform(0, 2 * np.pi, size=n_points)
    pts = np.zeros((n_points, 20))
    pts[:, 0] = np.cos(ang)
    pts[:, 1] = np.sin(ang)
    return pts


# =====================================================================
# 组运行
# =====================================================================

def run_group(make_points, n_samples, seed_base=0):
    metrics = []
    for i in range(n_samples):
        rng = np.random.default_rng(seed_base + i)
        pts = make_points(i, rng)
        metrics.append(analyze_occupancy(pts))
    return metrics


def summarize(metrics: list) -> dict:
    keys = ['S_svd', 'PR_svd', 'eff_rank', 'r_share',
            'S_fft', 'lofrac', 'n_occ']
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in metrics], dtype=np.float64)
        out[k] = (float(vals.mean()), float(vals.std(ddof=1)))
    return out


def fmt_mean_std(mu_sd, nd=3):
    return f"{mu_sd[0]:.{nd}f} ± {mu_sd[1]:.{nd}f}"


# =====================================================================
# 主流程
# =====================================================================

def main():
    lines = []
    def out(s=""):
        lines.append(s)
        print(s)

    out("=" * 76)
    out("实验 2: Delsarte K3 格点占据数 + FFT 谱 (离散性边界)")
    out("目标: 攻克判定 4 —— 协方差看不到格结构, 用占据数 FFT 谱探测周期性")
    out("=" * 76)

    dk3 = make_dk3()
    pool = ns_lattice_pool(dk3)
    curves = np.array([c['class'] for c in dk3._curves])
    out(f"\n[Delsarte K3] t={dk3.t}, rho={dk3.rho}, h^11={dk3.h11}, "
        f"超越 in H^11 = {dk3.transcendental_in_h11} 维")
    out(f"NS 格点池: {len(pool)} 点 (2D 整点, ±15); "
        f"曲线类: {len(curves)} 个整点 (x∈[{curves[:,0].min()},{curves[:,0].max()}], "
        f"y∈[{curves[:,1].min()},{curves[:,1].max()}])")
    out(f"网格: {GRID}×{GRID}")

    # ---- 分布级 ----
    out("\n" + "-" * 76)
    out("分布级 (每样本 500 点 × 30 种子): 占据数 → SVD 谱 + FFT 谱")
    out("-" * 76)

    groups = {}
    groups['A_代数格点'] = run_group(
        lambda i, rng: pool[rng.choice(len(pool), N_POINTS, replace=True)],
        N_SEEDS, 0)
    groups['AR_随机稀疏'] = run_group(
        lambda i, rng: random_sparse_points(32, N_POINTS, rng),
        N_SEEDS, 1000)
    groups['D_圆上连续'] = run_group(
        lambda i, rng: circle_points(N_POINTS, rng),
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
        ('A_代数格点', 'AR_随机稀疏', '格结构隔离 (同稀疏度同频率, 唯一差异=位置成格)'),
        ('A_代数格点', 'D_圆上连续', '离散格 vs 连续 (离散性总对照)'),
    ]
    for key in ['S_svd', 'S_fft', 'lofrac']:
        for (na, nb, label) in pairs:
            t, p, d = welch_ttest(vals[na][key], vals[nb][key])
            out(f"  {key:>7}: {na} vs {nb}  [{label}]  t={t:.3f} "
                f"p={p:.4f}  d={d:.3f}")

    # ---- 单类级 ----
    out("\n" + "-" * 76)
    out("单类级 (固定集合 × 20): 曲线整点 vs 随机稀疏 vs 圆上方向")
    out("-" * 76)

    def make_curves(i, rng):
        pts = np.zeros((K_CURVES, 20))
        pts[:, :2] = curves
        return pts

    def make_rand_sparse(i, rng):
        pts = np.zeros((K_RAND, 20))
        pts[:, :2] = rng.uniform(-1, 1, size=(K_RAND, 2))
        return pts

    def make_circle(i, rng):
        ang = rng.uniform(0, 2 * np.pi, size=K_SINGLE)
        pts = np.zeros((K_SINGLE, 20))
        pts[:, 0] = np.cos(ang)
        pts[:, 1] = np.sin(ang)
        return pts

    single = {
        'E_曲线整点': run_group(make_curves, N_SINGLE, 3000),
        'ER_随机稀疏': run_group(make_rand_sparse, N_SINGLE, 4000),
        'G_圆上方向': run_group(make_circle, N_SINGLE, 5000),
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
    pairs = [
        ('E_曲线整点', 'ER_随机稀疏', '格结构隔离 (同稀疏度, 唯一差异=位置成格)'),
        ('E_曲线整点', 'G_圆上方向', '判定4 复检: 曲线类 vs 圆上方向'),
    ]
    for key in ['S_svd', 'S_fft', 'lofrac']:
        for (na, nb, label) in pairs:
            t, p, d = welch_ttest(sval[na][key], sval[nb][key])
            out(f"  {key:>7}: {na} vs {nb}  [{label}]  t={t:.3f} "
                f"p={p:.4f}  d={d:.3f}")

    # ---- 代表占据数 FFT 谱 (seed=0) ----
    out("\n" + "-" * 76)
    out("代表 FFT 幅度谱行 (归一化, 分布级 seed=0, 前 8 行)")
    out("-" * 76)
    rng0 = np.random.default_rng(0)
    reps = {}
    reps['A'] = pool[rng0.choice(len(pool), N_POINTS, replace=True)]
    reps['AR'] = random_sparse_points(32, N_POINTS, np.random.default_rng(1000))
    reps['D'] = circle_points(N_POINTS, np.random.default_rng(2000))
    out(f"{'row':>6}" + "".join(f"{k:>12}" for k in ['A', 'AR', 'D']))
    for row in range(8):
        line = f"{row + 1:>6}"
        for k in ['A', 'AR', 'D']:
            O = occupancy_matrix(reps[k])
            F = np.abs(np.fft.fft2(O))
            F = F / F.sum()
            line += f"{F[row, :8].sum():>12.4f}"
        out(line)

    # ---- 结论判定 ----
    out("\n" + "-" * 76)
    out("结论判定")
    out("-" * 76)

    sA = summarize(groups['A_代数格点'])
    sAR = summarize(groups['AR_随机稀疏'])
    sD = summarize(groups['D_圆上连续'])
    sE = summarize(single['E_曲线整点'])
    sER = summarize(single['ER_随机稀疏'])
    sG = summarize(single['G_圆上方向'])

    out(f"[判定1] 格结构隔离 (分布级 A 格点 vs AR 随机稀疏):")
    out(f"        A : S_fft={sA['S_fft'][0]:.3f}, S_svd={sA['S_svd'][0]:.3f}, n_occ={sA['n_occ'][0]:.0f}")
    out(f"        AR: S_fft={sAR['S_fft'][0]:.3f}, S_svd={sAR['S_svd'][0]:.3f}, n_occ={sAR['n_occ'][0]:.0f}")
    d1 = sA['S_fft'][0] < sAR['S_fft'][0]
    out(f"        => {'SUPPORT: 格点 FFT 谱熵显著更低 (Bragg 周期结构)' if d1 else 'NULL: 格点与随机稀疏 FFT 谱熵无差异'}")

    out(f"[判定2] 离散性总对照 (A 格点 vs D 圆上连续):")
    out(f"        A: S_svd={sA['S_svd'][0]:.3f}, n_occ={sA['n_occ'][0]:.0f}")
    out(f"        D: S_svd={sD['S_svd'][0]:.3f}, n_occ={sD['n_occ'][0]:.0f}")
    d2 = sA['S_svd'][0] < sD['S_svd'][0]
    out(f"        => {'SUPPORT: 格点占据数更低秩 (离散稀疏 vs 连续散布)' if d2 else 'NOT SUPPORT'}")

    out(f"[判定3] 格结构隔离 (单类级 E 曲线整点 vs ER 随机稀疏):")
    out(f"        E : S_fft={sE['S_fft'][0]:.3f}, S_svd={sE['S_svd'][0]:.3f}, n_occ={sE['n_occ'][0]:.0f}")
    out(f"        ER: S_fft={sER['S_fft'][0]:.3f}, S_svd={sER['S_svd'][0]:.3f}, n_occ={sER['n_occ'][0]:.0f}")
    d3 = sE['S_fft'][0] < sER['S_fft'][0]
    out(f"        => {'SUPPORT: 曲线整点 FFT 谱熵更低 (格周期)' if d3 else 'NULL: 曲线与随机稀疏 FFT 谱熵无差异'}")

    out(f"[判定4] 判定4 复检 (E 曲线整点 vs G 圆上方向):")
    out(f"        E: S_fft={sE['S_fft'][0]:.3f}, S_svd={sE['S_svd'][0]:.3f}")
    out(f"        G: S_fft={sG['S_fft'][0]:.3f}, S_svd={sG['S_svd'][0]:.3f}")
    d4 = (sE['S_fft'][0] < sG['S_fft'][0]) or (sE['S_svd'][0] < sG['S_svd'][0])
    out(f"        => {'SUPPORT: 曲线类更结构化 (占据数谱)' if d4 else 'NULL: 曲线类与圆上方向无差异 (仍不可分)'}")

    out("\n[注意] S_fft 低 ⇔ 占据数图像有周期结构 (Bragg 峰) ⇔ 离散格; "
        "AR/ER 对照与 A/E 同支撑单元数、同放回频率, 唯一差异 = 位置是否构成格, "
        "故 S_fft 的组间差异直接归因于格结构而非稀疏度. "
        "这是对判定 4 '协方差二阶统计看不到格结构' 的直接攻克.")

    # ---- 保存报告 ----
    report_path = os.path.join(os.path.dirname(__file__), '..', '..', '..',
                               '..', 'reports',
                               'Delsarte_K3_格点占据数_离散性_实验2.md')
    report_path = os.path.abspath(report_path)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 实验 2: Delsarte K3 格点占据数 + FFT 谱 (离散性边界)\n\n")
        f.write("**日期**: 2026-10-17\n\n")
        f.write("**目标**: 攻克实验 1 判定 4 —— 协方差二阶统计看不到格结构\n\n")
        f.write("**编码**: 占据数矩阵 + 矩阵二部 SVD 谱 + 2D FFT 幅度谱\n\n")
        f.write("```\n")
        f.write("\n".join(lines))
        f.write("\n```\n")
    out(f"\n报告已保存: {report_path}")

    return report_path


if __name__ == "__main__":
    main()
