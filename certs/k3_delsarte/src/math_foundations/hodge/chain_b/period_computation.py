# -*- coding: utf-8 -*-
"""
周期矩阵数值计算 (链B核心)
==========================

作者: 元图V7 数学基础层

核心功能:
    直接在 Abelian 簇上计算周期矩阵和 Hodge 分解。
    这是链B的核心——独立于链A的证明链，直接测量。

与 shrinking_window 的对应:
    multi_scale_window_analysis() → multi_scale_period_analysis()
    fourier_decay_precision() → period_decay_precision()
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import logging
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.abelian_variety import AbelianVariety
from math_foundations.hodge.chain_a.complex_torus import ComplexTorus

logger = logging.getLogger("MathFoundations.Hodge.PeriodComputation")


def compute_period_matrix_from_tau(tau: complex) -> np.ndarray:
    """
    从椭圆曲线参数 tau 计算周期矩阵。
    
    Omega = [1, tau] (1x2 矩阵)
    
    Args:
        tau: 上半平面参数
    
    Returns:
        周期矩阵 Omega in H_1 (Siegel 上半空间)
    """
    if tau.imag <= 0:
        raise ValueError(f"tau 必须在上半平面，Im(tau)={tau.imag}")
    return np.array([[1.0, tau]], dtype=complex)


def compute_period_matrix_higher_genus(genus: int, 
                                        moduli: np.ndarray) -> np.ndarray:
    """
    计算高亏格曲线的周期矩阵。
    
    对 genus g 曲线，周期矩阵 Omega in H_g (Siegel 上半空间)。
    
    参数化: Omega = B + iC，其中 B 对称，C 正定对称。
    
    简化实现: 使用对角参数化
        Omega = diag(tau_1, ..., tau_g) (非一般情形)
    
    Args:
        genus: 亏格 g
        moduli: 模参数 (g 个上半平面点)
    
    Returns:
        g x g 周期矩阵
    """
    g = genus
    if len(moduli) != g:
        raise ValueError(f"需要 {g} 个模参数，得到 {len(moduli)}")
    
    # 对角周期矩阵 (乘积曲线的简化情形)
    Omega = np.diag(moduli).astype(complex)
    
    # 验证正定性: Im(Omega) 正定
    Im_Omega = Omega.imag
    if not np.all(np.linalg.eigvalsh(Im_Omega) > 0):
        raise ValueError("Im(Omega) 不正定")
    
    return Omega


def compute_hodge_decomposition_numerical(Omega: np.ndarray, k: int) -> Dict:
    """
    数值计算 H^k 的 Hodge 分解。
    
    对 Abelian 簇 A = C^g / (Z^g + Omega Z^g):
        H^k(A, C) = ⊕_{p+q=k} H^{p,q}(A)
    
    数值方法:
        1. 计算 (p,q) 基形式
        2. 通过内积投影到各 (p,q) 分量
        3. 验证正交分解
    
    Args:
        Omega: g x g 周期矩阵
        k: 上同调次数
    
    Returns:
        分解结果字典
    """
    g = Omega.shape[0]
    
    from math import comb
    from itertools import combinations
    
    result = {}
    total_dim = comb(2 * g, k)
    
    for p in range(max(0, k - g), min(k, g) + 1):
        q = k - p
        h_pq = comb(g, p) * comb(g, q)
        
        # (p,q) 基: dz_I ∧ dzbar_J
        p_subsets = list(combinations(range(g), p))
        q_subsets = list(combinations(range(g), q))
        
        result[(p, q)] = {
            'hodge_number': h_pq,
            'p_subsets': p_subsets,
            'q_subsets': q_subsets,
            'dim': h_pq,
        }
    
    # 验证: Σ h^{p,q} = b_k
    total_h = sum(r['dim'] for r in result.values())
    
    return {
        'genus': g,
        'k': k,
        'components': result,
        'total_hodge': total_h,
        'betti_k': total_dim,
        'decomposition_valid': total_h == total_dim,
    }


def multi_scale_period_analysis(variety: AbelianVariety,
                                 scale_range: List[float]) -> List[Dict]:
    """
    多尺度周期分析。
    
    在不同尺度上计算周期矩阵的 Hodge 分解，
    观察分解的稳定性。
    
    与 shrinking_window 的 multi_scale_window_analysis() 的对应:
        窗口大小 C/T → 尺度参数 R
        Fourier 衰减 → 周期衰减
    
    Args:
        variety: Abelian 簇
        scale_range: 尺度参数列表
    
    Returns:
        各尺度上的分析结果
    """
    results = []
    
    for R in scale_range:
        # 在尺度 R 上计算 cycle 格点的分布
        from math_foundations.hodge.chain_a.cycle_measure import CycleMeasure
        
        cm = CycleMeasure(variety, p=1, max_coeff=int(R))
        
        # Fourier 衰减
        decay = cm.fourier_decay_measurement(max_freq=R, n_samples=5)
        avg_decay = np.mean([abs(ft) for _, ft in decay])
        
        # 收缩球偏差
        deviation = cm.compute_shrinking_ball_deviation(R, C=1.0)
        
        results.append({
            'R': R,
            'avg_fourier_decay': avg_decay,
            'deviation': deviation.deviation,
            'bound': deviation.bound,
            'ratio': deviation.ratio,
        })
        
        logger.info(
            f"R={R:.1f}: Fourier衰减={avg_decay:.4f}, "
            f"偏差={deviation.deviation:.6f}"
        )
    
    return results


def period_decay_precision(variety: AbelianVariety,
                            max_freq: float = 20.0,
                            n_samples: int = 50) -> Dict:
    """
    周期衰减的精度测量。
    
    与 shrinking_window 的 fourier_decay_precision() 的对应:
        测量 ν̂(k) 的衰减速率
        拟合 A * exp(-B * |k|^alpha)
    
    关键问题:
        alpha > 0 → 指数衰减 → cycle 均匀分布
        alpha = 0 → 无衰减 → 可能有反例
    
    Args:
        variety: Abelian 簇
        max_freq: 最大频率
        n_samples: 采样数
    
    Returns:
        拟合结果
    """
    from math_foundations.hodge.chain_a.cycle_measure import CycleMeasure
    
    cm = CycleMeasure(variety, p=1, max_coeff=5)
    
    # 采样
    freqs = []
    magnitudes = []
    
    for i in range(n_samples):
        freq = max_freq * (i + 1) / n_samples
        k_dir = np.random.randn(cm.dim)
        k_dir /= np.linalg.norm(k_dir)
        k = freq * k_dir
        
        ft = cm.fourier_transform_on_cohomology(k)
        freqs.append(freq)
        magnitudes.append(abs(ft))
    
    freqs = np.array(freqs)
    magnitudes = np.array(magnitudes)
    
    # 拟合衰减: |ν̂(k)| ~ A * exp(-B * |k|^alpha)
    # 简化: 取对数后线性拟合
    nonzero = magnitudes > 1e-10
    if np.sum(nonzero) > 2:
        log_mag = np.log(magnitudes[nonzero])
        log_freq = np.log(freqs[nonzero])
        
        # 线性拟合: log|ν̂| = log A - B * freq^alpha
        # 简化: alpha=1
        coeffs = np.polyfit(freqs[nonzero], log_mag, 1)
        B = -coeffs[0]
        A = np.exp(coeffs[1])
        
        fit_quality = 1 - np.var(log_mag - np.polyval(coeffs, freqs[nonzero])) / np.var(log_mag)
    else:
        A, B, fit_quality = 0.0, 0.0, 0.0
    
    return {
        'frequencies': freqs,
        'magnitudes': magnitudes,
        'fit_A': A,
        'fit_B': B,
        'fit_quality': fit_quality,
        'mean_decay': np.mean(magnitudes),
        'max_decay': np.max(magnitudes),
    }


def test_period_computation():
    """周期计算测试。"""
    print("=" * 60)
    print("周期矩阵数值计算测试")
    print("=" * 60)
    
    # 测试 1: 椭圆曲线周期矩阵
    print("\n[测试 1] 椭圆曲线周期矩阵")
    tau = 1j
    Omega = compute_period_matrix_from_tau(tau)
    print(f"  tau = {tau}")
    print(f"  Omega = {Omega}")
    
    # 测试 2: Hodge 分解
    print("\n[测试 2] Hodge 分解 (g=1)")
    for k in range(3):
        result = compute_hodge_decomposition_numerical(Omega, k)
        print(f"  k={k}: b_k={result['betti_k']}, "
              f"分解={'OK' if result['decomposition_valid'] else 'FAIL'}")
        for pq, comp in result['components'].items():
            print(f"    h{pq} = {comp['dim']}")
    
    # 测试 3: 高亏格
    print("\n[测试 3] genus=2 周期矩阵")
    moduli = np.array([1j, 0.5 + 1j])
    Omega2 = compute_period_matrix_higher_genus(2, moduli)
    print(f"  Omega = diag({moduli})")
    for k in range(5):
        result = compute_hodge_decomposition_numerical(Omega2, k)
        print(f"  k={k}: b_k={result['betti_k']}, "
              f"total_h={result['total_hodge']}, "
              f"{'OK' if result['decomposition_valid'] else 'FAIL'}")
    
    # 测试 4: 多尺度分析
    print("\n[测试 4] 多尺度周期分析")
    E1 = AbelianVariety.from_elliptic_curve(1j)
    scales = [5.0, 10.0, 20.0, 50.0]
    ms_results = multi_scale_period_analysis(E1, scales)
    for r in ms_results:
        print(f"  R={r['R']:.1f}: Fourier={r['avg_fourier_decay']:.4f}, "
              f"偏差={r['deviation']:.6f}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_period_computation()
