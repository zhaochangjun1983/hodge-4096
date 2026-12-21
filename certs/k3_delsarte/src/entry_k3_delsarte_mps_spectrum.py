# -*- coding: utf-8 -*-
"""
实验 1: Delsarte K3 代数 vs 超越子空间 纠缠谱对照 (v3)
====================================================

检验元-霍奇预言 2 (理论总纲 v1.0 §5.4):
    可实现性(代数类, 离散格点支撑) ⇔ 低纠缠/面积律;
    幻影类(超越类, 连续投影) ⇔ 偏离面积律 / 高纠缠.

对象化 (v3, 修正两版编码伪影):
    样本点集合 → 去全零列 → 每维标准化 → 协方差矩阵 C (d×d)
    → 奇异值谱 s (C 半正定, 奇异值 = 特征值).
    协方差矩阵即二部系统(行系 × 列系), 其奇异值谱就是 MPS 二分
    纠缠谱的核心量 (Schmidt 谱): 谱熵 S 度量"联合结构的可压缩性".
      * 代数类: 低秩各向异性 → 谱稀疏不均 → 低谱熵 (可实现 = 可压缩)
      * 各向同性连续: 满秩平坦谱 → 高谱熵 (不可压缩)
    规避了 v1 (left-canonical 正交矩阵 SVD 恒为 1 的假最大纠缠)
    与 v2 (向量 pad 到二进制位切割的位置伪影).

指标 (每样本):
    S        谱熵 = -Σ p ln p,  p = s²/Σs²
    PR       Schmidt 参与数 1/Σp² (有效秩的平方型)
    eff_rank 有效秩 exp(S) (秩结构的连续化)
    r_share  第一主成分占比 p_max (各向异性度)
    alpha    谱衰减指数: ln s_i ~ -alpha·ln(i+1) (面积律类比: 衰减快=低纠缠)

统计: mean±std / Welch t 检验 (无 scipy, 不完全 beta 精确双尾 p) / Cohen's d.

组别:
    分布级 (每样本 500 点, 30 个随机种子):
        A  代数 NS 格点      (2D 离散骨架, 可实现候选)
        B  超越方向采样      (18D 连续, 幻影候选)
        C  随机全空间方向    (20D, 混合基线)
        D  随机低维连续      (2D, 与 A 同维连续对照)
    单类级 (每样本 = 该类方向集合, 20 个样本):
        E  代数曲线类集合    (25 条曲线, 2D NS 平面, 秩 ≤ 2)
        F  超越方向集合      (20 个随机超越方向, 18D 各向同性)
        G  随机 2D 方向集合  (20 个, 各向同性, 秩 2)
        H  随机 18D 方向集合 (20 个, 各向同性, 秩 18)
"""

import numpy as np
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from math_foundations.hodge.k3.k3_delsarte_full import DelsarteK3Full

N_POINTS = 500        # 分布级每样本点数
N_SEEDS = 30          # 分布级样本数 (随机种子)
N_SINGLE = 20         # 单类级样本数
K_SINGLE = 20         # 单类级每样本方向数


# =====================================================================
# 编码: 协方差 Schmidt 谱
# =====================================================================

def covariance_schmidt(points: np.ndarray) -> np.ndarray:
    """
    点集合 (N×d) → 去全零列 → 每维标准化 → 协方差 → 奇异值谱.
    返回降序奇异值 (已剔除数值零).
    """
    pts = np.asarray(points, dtype=np.float64)
    col_std = np.std(pts, axis=0)
    if col_std.size:
        pts = pts[:, col_std > 1e-12]
    if pts.shape[0] < 2:
        return np.array([])
    mu = pts.mean(axis=0)
    sd = pts.std(axis=0)
    pts_z = (pts - mu) / (sd + 1e-12)
    N = pts_z.shape[0]
    C = pts_z.T @ pts_z / max(N - 1, 1)
    C = (C + C.T) / 2.0
    s = np.linalg.svd(C, compute_uv=False)
    return s[s > 1e-12]


def spectrum_metrics_schmidt(s: np.ndarray) -> dict:
    """Schmidt 谱 → 指标. """
    if s.size == 0:
        return {'S': 0.0, 'PR': 1.0, 'eff_rank': 1.0,
                'r_share': 1.0, 'alpha': 0.0, 'n_modes': 0}
    p = s ** 2
    p = p / p.sum()
    S = float(-np.sum(p * np.log(p + 1e-30)))
    PR = float(1.0 / np.sum(p ** 2))
    eff_rank = float(np.exp(S))
    r_share = float(p[0])
    if len(s) >= 2:
        alpha = float(-np.polyfit(np.log(np.arange(1, len(s) + 1)),
                                  np.log(s), 1)[0])
    else:
        alpha = 0.0
    return {'S': S, 'PR': PR, 'eff_rank': eff_rank,
            'r_share': r_share, 'alpha': alpha, 'n_modes': len(s)}


def analyze_points(points: np.ndarray) -> dict:
    return spectrum_metrics_schmidt(covariance_schmidt(points))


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
    """标准学生 t 双尾 p 值 (不完全 beta 精确计算, 无 scipy 依赖)."""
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
    """ln Gamma (Lanczos 近似)."""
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
    """不完全 beta 连分数 (Numerical Recipes betacf)."""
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
    """NS 2D 格点池 (20 维填充)."""
    pts2 = dk3.ns.generate_lattice_points(max_norm)
    pts = np.zeros((len(pts2), 20))
    pts[:, :2] = pts2
    return pts


def transcendental_points(dk3, n_points, rng):
    """超越方向采样: T_basis @ randn(18), 归一化. """
    coeffs = rng.standard_normal(size=(n_points, 18))
    coeffs /= np.linalg.norm(coeffs, axis=1, keepdims=True) + 1e-30
    return (dk3._transcendental_basis @ coeffs.T).T  # (N, 20)


def random_direction_points(n_points, dim, rng):
    """随机方向采样 (dim 维 → 20 维填充), 归一化. """
    coeffs = rng.standard_normal(size=(n_points, dim))
    coeffs /= np.linalg.norm(coeffs, axis=1, keepdims=True) + 1e-30
    pts = np.zeros((n_points, 20))
    pts[:, :dim] = coeffs
    return pts


# =====================================================================
# 组运行
# =====================================================================

def run_distribution_group(make_points, n_seeds=N_SEEDS, n_points=N_POINTS):
    """分布级组: 30 个种子 × 500 点 → 指标列表. """
    metrics = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        pts = make_points(rng, n_points)
        metrics.append(analyze_points(pts))
    return metrics


def run_single_group(make_points_set, n_single=N_SINGLE):
    """单类级组: 每样本 = 该类方向集合 (K 点, 有联合结构). """
    metrics = []
    for i in range(n_single):
        rng = np.random.default_rng(1000 + i)
        pts = make_points_set(i, rng)  # (K, 20)
        metrics.append(analyze_points(pts))
    return metrics


def summarize(metrics: list) -> dict:
    keys = ['S', 'PR', 'eff_rank', 'r_share', 'alpha', 'n_modes']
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
        sys.stdout.buffer.write((s + "\n").encode("utf-8", "replace"))
        sys.stdout.flush()

    out("=" * 76)
    out("实验 1: Delsarte K3 代数 vs 超越子空间 纠缠谱对照 (v3)")
    out("检验元-霍奇预言 2: 可实现性(代数)⇔低纠缠/面积律; 幻影类(超越)⇔偏离")
    out("编码: 协方差矩阵 Schmidt 谱 (谱熵 S 度量联合结构可压缩性)")
    out("=" * 76)

    dk3 = make_dk3()
    out(f"\n[Delsarte K3] t={dk3.t}, rho={dk3.rho}, h^11={dk3.h11}, "
        f"超越 in H^11 = {dk3.transcendental_in_h11} 维")
    pool = ns_lattice_pool(dk3)
    out(f"NS 格点池 (max_norm=15): {len(pool)} 点; 曲线数: {len(dk3._curves)}")

    # ---- 分布级 ----
    out("\n" + "-" * 76)
    out("分布级 (每样本 500 点 × 30 种子): 协方差 → Schmidt 谱")
    out("-" * 76)

    groups = {}

    groups['A_代数NS格点'] = run_distribution_group(
        lambda rng, n: pool[rng.choice(len(pool), n, replace=True)])
    groups['B_超越方向'] = run_distribution_group(
        lambda rng, n: transcendental_points(dk3, n, rng))
    groups['C_随机全空间'] = run_distribution_group(
        lambda rng, n: random_direction_points(n, 20, rng))
    groups['D_随机2D连续'] = run_distribution_group(
        lambda rng, n: random_direction_points(n, 2, rng))

    out(f"\n{'组':<16}{'S':>12}{'PR':>10}{'eff_rank':>10}"
        f"{'r_share':>10}{'alpha':>10}{'modes':>8}")
    for name, g in groups.items():
        s = summarize(g)
        out(f"{name:<16}{fmt_mean_std(s['S']):>12}"
            f"{fmt_mean_std(s['PR'],1):>10}"
            f"{fmt_mean_std(s['eff_rank'],1):>10}"
            f"{fmt_mean_std(s['r_share'],2):>10}"
            f"{fmt_mean_std(s['alpha'],2):>10}"
            f"{int(s['n_modes'][0]):>8}")

    out("\n[分布级 Welch t 检验 / Cohen's d]")
    vals = {n: {k: np.array([m[k] for m in g]) for k in
                ['S', 'PR', 'eff_rank', 'r_share', 'alpha']}
            for n, g in groups.items()}
    pairs = [
        ('A_代数NS格点', 'D_随机2D连续', '格点 vs 同维连续 (离散骨架签名)'),
        ('A_代数NS格点', 'B_超越方向', '代数 vs 超越 (核心对照)'),
        ('B_超越方向', 'C_随机全空间', '超越 vs 全空间随机 (幻影是否异常)'),
    ]
    for key in ['S', 'PR', 'eff_rank']:
        for (na, nb, label) in pairs:
            t, p, d = welch_ttest(vals[na][key], vals[nb][key])
            out(f"  {key:>9}: {na} vs {nb}  [{label}]  t={t:.3f} "
                f"p={p:.4f}  d={d:.3f}")

    # ---- 单类级 ----
    out("\n" + "-" * 76)
    out("单类级 (每样本 = 该类方向集合 × 20): 单个类的联合结构签名")
    out("-" * 76)

    def make_curve_set(i, rng):
        """E: 25 条代数曲线类方向集合 (全部在 2D NS 平面, 秩 ≤ 2)."""
        pts = np.zeros((len(dk3._curves), 20))
        for j, c in enumerate(dk3._curves):
            pts[j, :2] = c['class']
        return pts

    def make_trans_set(i, rng):
        """F: K 个随机超越方向集合 (18D 各向同性)."""
        coeffs = rng.standard_normal(size=(K_SINGLE, 18))
        coeffs /= np.linalg.norm(coeffs, axis=1, keepdims=True) + 1e-30
        return (dk3._transcendental_basis @ coeffs.T).T

    def make_rand2d_set(i, rng):
        """G: K 个随机 2D 方向集合 (各向同性, 秩 2)."""
        pts = np.zeros((K_SINGLE, 20))
        c = rng.standard_normal(size=(K_SINGLE, 2))
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-30
        pts[:, :2] = c
        return pts

    def make_rand18d_set(i, rng):
        """H: K 个随机 18D 方向集合 (各向同性, 秩 18)."""
        pts = np.zeros((K_SINGLE, 20))
        c = rng.standard_normal(size=(K_SINGLE, 18))
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-30
        pts[:, :18] = c
        return pts

    single = {
        'E_代数曲线类': run_single_group(make_curve_set),
        'F_超越方向': run_single_group(make_trans_set),
        'G_随机2D方向': run_single_group(make_rand2d_set),
        'H_随机18D方向': run_single_group(make_rand18d_set),
    }

    out(f"\n{'组':<16}{'S':>12}{'PR':>10}{'eff_rank':>10}"
        f"{'r_share':>10}{'alpha':>10}{'modes':>8}")
    for name, g in single.items():
        s = summarize(g)
        out(f"{name:<16}{fmt_mean_std(s['S']):>12}"
            f"{fmt_mean_std(s['PR'],1):>10}"
            f"{fmt_mean_std(s['eff_rank'],1):>10}"
            f"{fmt_mean_std(s['r_share'],2):>10}"
            f"{fmt_mean_std(s['alpha'],2):>10}"
            f"{int(s['n_modes'][0]):>8}")

    out("\n[单类级 Welch t 检验 / Cohen's d]")
    sval = {n: np.array([m['S'] for m in g]) for n, g in single.items()}
    for na, nb, label in [
        ('E_代数曲线类', 'G_随机2D方向', '代数单类 vs 同维随机 (结构签名)'),
        ('F_超越方向', 'H_随机18D方向', '超越单类 vs 同维随机 (幻影异常?)'),
        ('E_代数曲线类', 'F_超越方向', '代数 vs 超越 (核心对照)'),
    ]:
        t, p, d = welch_ttest(sval[na], sval[nb])
        out(f"  S: {na} vs {nb}  [{label}]  t={t:.3f} "
            f"p={p:.4f}  d={d:.3f}")

    # ---- 代表 Schmidt 谱 (平均模式占比, seed=0) ----
    out("\n" + "-" * 76)
    out("代表 Schmidt 谱 (归一化模式权重 p_i, 分布级 seed=0)")
    out("-" * 76)
    rng0 = np.random.default_rng(0)
    reps = {}
    reps['A'] = pool[rng0.choice(len(pool), N_POINTS, replace=True)]
    reps['B'] = transcendental_points(dk3, N_POINTS, rng0)
    reps['C'] = random_direction_points(N_POINTS, 20, rng0)
    reps['D'] = random_direction_points(N_POINTS, 2, rng0)
    out(f"{'mode':>6}" + "".join(f"{k:>12}" for k in ['A', 'B', 'C', 'D']))
    max_modes = 12
    for i in range(max_modes):
        row = f"{i + 1:>6}"
        for k in ['A', 'B', 'C', 'D']:
            s = covariance_schmidt(reps[k])
            if i < len(s):
                p = (s ** 2) / np.sum(s ** 2)
                row += f"{p[i]:>12.4f}"
            else:
                row += f"{0.0:>12.4f}"
        out(row)

    # ---- 结论判定 ----
    out("\n" + "-" * 76)
    out("结论判定")
    out("-" * 76)

    sA = summarize(groups['A_代数NS格点'])
    sD = summarize(groups['D_随机2D连续'])
    sB = summarize(groups['B_超越方向'])
    sC = summarize(groups['C_随机全空间'])

    out(f"[判定1] 离散骨架签名 (A 代数格点 vs D 同维连续):")
    out(f"        A: S={sA['S'][0]:.3f}, eff_rank={sA['eff_rank'][0]:.2f}, r_share={sA['r_share'][0]:.3f}")
    out(f"        D: S={sD['S'][0]:.3f}, eff_rank={sD['eff_rank'][0]:.2f}, r_share={sD['r_share'][0]:.3f}")
    d1 = sA['S'][0] < sD['S'][0]
    out(f"        => {'SUPPORT: 格点骨架更结构化 (谱熵更低)' if d1 else 'NOT SUPPORT: 格点与同维连续无差别或方向相反'}")

    out(f"[判定2] 超越幻影异常 (B 超越 vs C 全空间随机):")
    out(f"        B: S={sB['S'][0]:.3f}, eff_rank={sB['eff_rank'][0]:.2f}")
    out(f"        C: S={sC['S'][0]:.3f}, eff_rank={sC['eff_rank'][0]:.2f}")
    diff = abs(sB['S'][0] - sC['S'][0])
    out(f"        => {'SUPPORT: 超越类纠缠异常 (ΔS=' + f'{diff:.3f})' if diff > 0.3 else 'NULL: 超越≈全空间随机 (各向同性, 无内部统计异常, 负结果合理)'}")

    out(f"[判定3] 核心对照 (A 代数 vs B 超越):")
    out(f"        A: S={sA['S'][0]:.3f}, eff_rank={sA['eff_rank'][0]:.2f}")
    out(f"        B: S={sB['S'][0]:.3f}, eff_rank={sB['eff_rank'][0]:.2f}")
    sep = sA['S'][0] < sB['S'][0]
    out(f"        => {'SUPPORT: 代数类更低纠缠/更可压缩 (可实现=低纠缠)' if sep else 'NULL: 代数纠缠不低于超越 (预言未获支持)'}")

    # 单类级判定
    sE = summarize(single['E_代数曲线类'])
    sF = summarize(single['F_超越方向'])
    sG = summarize(single['G_随机2D方向'])
    out(f"[判定4] 单类级结构签名 (E 曲线类 vs G 同维随机):")
    out(f"        E: S={sE['S'][0]:.3f}, r_share={sE['r_share'][0]:.3f}")
    out(f"        G: S={sG['S'][0]:.3f}, r_share={sG['r_share'][0]:.3f}")
    out(f"        => {'SUPPORT: 曲线类集合更结构化 (谱熵更低)' if sE['S'][0] < sG['S'][0] else 'NOT SUPPORT'}")

    out(f"[判定5] 单类级核心对照 (E 曲线类 vs F 超越方向):")
    out(f"        E: S={sE['S'][0]:.3f}, eff_rank={sE['eff_rank'][0]:.2f}")
    out(f"        F: S={sF['S'][0]:.3f}, eff_rank={sF['eff_rank'][0]:.2f}")
    out(f"        => {'SUPPORT: 代数类更低纠缠 (可实现=低纠缠)' if sE['S'][0] < sF['S'][0] else 'NULL: 预言未获支持'}")

    out("\n[注意] 谱熵 S 为协方差 Schmidt 谱 (二部纠缠谱) 的熵, 直接度量"
        "联合结构的有效秩/各向异性: 低秩稀疏不均谱 → 低 S (可实现=可压缩); "
        "各向同性满秩平坦谱 → 高 S. 超越 vs 全空间随机均为各向同性 → 预期 S "
        "接近 (幻影类无内部统计异常, 其'幻影性'在于与代数类正交而非内部结构).")

    # ---- 保存报告（复现副本：写入本目录，不触碰主系统） ----
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report_replication.md')
    report_path = os.path.abspath(report_path)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 实验 1: Delsarte K3 代数 vs 超越子空间 纠缠谱对照 (v3)\n\n")
        f.write("**日期**: 2026-10-17\n\n")
        f.write("**检验**: 元-霍奇预言 2 (可实现性⇔低纠缠/面积律)\n\n")
        f.write("**编码**: 协方差矩阵 Schmidt 谱 (谱熵 S 度量联合结构可压缩性)\n\n")
        f.write("```\n")
        f.write("\n".join(lines))
        f.write("\n```\n")
    out(f"\n报告已保存: {report_path}")

    return report_path


if __name__ == "__main__":
    main()
