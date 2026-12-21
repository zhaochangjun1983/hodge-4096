# -*- coding: utf-8 -*-
"""
Laplacian 谱计算 (链C)
======================

作者: 元图V7 数学基础层

核心功能:
    复环面上 Laplace-Dolbeault 算子的特征值谱。
    
与 J_psi(k) 谱共振的对应:
    RH: J_psi(k) 的峰在 gamma_n（零点位置）
    Hodge: Delta_bar 的特征值在 h^{p,q} 对应的子空间
    
    物理图像: 代数 cycle 是"共振模式"，
    Hodge 类是被共振选中的调和形式。
"""

import numpy as np
from typing import List, Tuple, Dict
import logging
import math
from itertools import product as iprod

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.complex_torus import ComplexTorus
from math_foundations.hodge.chain_a.hodge_decomposition import HodgeDecomposition

logger = logging.getLogger("MathFoundations.Hodge.LaplacianSpectrum")


class LaplacianSpectrum:
    """
    复环面上 Laplace-Dolbeault 算子的特征值谱。
    
    数学:
        对 T^n = C^n / Lambda:
            Δ_d = Δ_bar = (1/2) Δ_dolbeault
        
        特征函数: e^{2πi <m, x>}，m ∈ Z^{2n}
        特征值: λ_m = 4π² |Omega^{-T} m|²
    
    与 J_psi(k) 的对应:
        RH: J_psi(k) = Σ x^{i gamma_n} / (i gamma_n - k)
            峰在 k = gamma_n
        Hodge: Δ_bar 的特征值 λ_m
            在 (p,q) 子空间上的投影给出 Hodge 数
    """
    
    def __init__(self, torus: ComplexTorus):
        self.torus = torus
        self.n = torus.n
        self.hodge = HodgeDecomposition(torus)
        
        # 预计算: Gram 矩阵的逆
        Omega = torus.lattice.Omega
        self._G_inv = np.linalg.inv(Omega @ Omega.conj().T)
    
    def eigenvalue(self, m: np.ndarray) -> float:
        """
        计算频率 m 对应的 Laplacian 特征值。
        
        对 T^n = C^n / Lambda:
            lambda_m = |k|^2，其中 k = Omega · m ∈ C^n
            通过 Gram 矩阵: lambda = m^T (Omega^H G^{-1} Omega) m
        
        简化: 对标准格 Omega = [I, iI]，lambda = |m|^2
        
        Args:
            m: Z^{2n} 中的频率向量
        
        Returns:
            特征值 (非负实数)
        """
        m = np.asarray(m, dtype=float)
        Omega = self.torus.lattice.Omega  # n x 2n
        # k = Omega · m ∈ C^n
        k = Omega @ m
        # lambda = |k|^2 = k^H k
        val = float(np.real(np.sum(np.abs(k) ** 2)))
        return max(0.0, val)
    
    def low_spectrum(self, max_eigenvalue: float = 100.0
                      ) -> List[Tuple[float, Tuple[int,...]]]:
        """
        计算低频谱 (λ < max_eigenvalue)。
        
        Returns:
            [(特征值, 频率向量)] 的列表，按特征值排序
        """
        # 估计枚举范围
        sigma_min = np.linalg.svd(self.torus.lattice.Omega, compute_uv=False)[-1]
        max_m = int(math.ceil(math.sqrt(max_eigenvalue) / (2 * math.pi * sigma_min))) + 1
        
        spectrum = []
        freq_range = range(-max_m, max_m + 1)
        
        # 限制计算量
        total_dim = 2 * self.n
        if total_dim > 6:
            # 高维: 只枚举稀疏频率
            for m in iprod(freq_range, repeat=min(total_dim, 4)):
                m_full = np.zeros(total_dim, dtype=float)
                m_full[:len(m)] = m
                ev = self.eigenvalue(m_full)
                if ev <= max_eigenvalue:
                    spectrum.append((ev, tuple(int(x) for x in m_full)))
        else:
            for m in iprod(freq_range, repeat=total_dim):
                m_arr = np.array(m, dtype=float)
                ev = self.eigenvalue(m_arr)
                if ev <= max_eigenvalue:
                    spectrum.append((ev, m))
        
        spectrum.sort(key=lambda x: x[0])
        return spectrum
    
    def spectral_density(self, max_lambda: float, n_bins: int = 50
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算谱密度函数 rho(λ)。
        
        Weyl 定律: N(λ) ~ C_n * vol(T^n) * λ^n
        rho(λ) = dN/dλ ~ n * C_n * vol(T^n) * λ^{n-1}
        
        Returns:
            (lambda_bins, density)
        """
        spectrum = self.low_spectrum(max_lambda)
        eigenvalues = np.array([ev for ev, _ in spectrum])
        
        if len(eigenvalues) == 0:
            return np.zeros(n_bins), np.zeros(n_bins)
        
        bins = np.linspace(0, max_lambda, n_bins + 1)
        density, edges = np.histogram(eigenvalues, bins=bins, density=True)
        
        return (edges[:-1] + edges[1:]) / 2, density
    
    def hodge_decomposition_of_spectrum(self, max_lambda: float
                                          ) -> Dict[Tuple[int,int], List[float]]:
        """
        将特征值谱分解到 (p,q) 子空间。
        
        每个特征值对应一个 (p,q) 类型，由频率模式决定。
        
        Returns:
            {(p,q): [特征值列表]}
        """
        spectrum = self.low_spectrum(max_lambda)
        
        decomposition = {}
        for ev, m in spectrum:
            # 确定 (p,q) 类型
            pq = self._freq_to_hodge_type(m)
            if pq not in decomposition:
                decomposition[pq] = []
            decomposition[pq].append(ev)
        
        return decomposition
    
    def _freq_to_hodge_type(self, m: tuple) -> Tuple[int, int]:
        """
        将频率向量映射到 Hodge 类型 (p,q)。
        
        简化规则:
            前 n 个分量的非零数 → p
            后 n 个分量的非零数 → q
        """
        total = 2 * self.n
        m_padded = list(m) + [0] * (total - len(m))
        
        p = sum(1 for i in range(self.n) if abs(m_padded[i]) > 0)
        q = sum(1 for i in range(self.n, total) if abs(m_padded[i]) > 0)
        
        return (min(p, self.n), min(q, self.n))
    
    def verify_weyl_law(self, max_lambda: float = 50.0) -> Dict:
        """
        验证 Weyl 定律: N(λ) ~ C_n * vol * λ^n。
        
        Returns:
            验证结果
        """
        spectrum = self.low_spectrum(max_lambda)
        
        # 计算 N(λ) = #{ev ≤ λ}
        eigenvalues = sorted([ev for ev, _ in spectrum])
        
        if len(eigenvalues) < 5:
            return {'error': '频谱不足'}
        
        # 拟合: N(λ) ~ A * λ^alpha
        log_lambda = np.log(np.array(eigenvalues[1:]))  # 跳过 0
        log_N = np.log(np.arange(1, len(eigenvalues)))
        
        if len(log_lambda) > 1:
            coeffs = np.polyfit(log_lambda, log_N, 1)
            alpha = coeffs[0]
            A = np.exp(coeffs[1])
        else:
            alpha = 0
            A = 0
        
        # 期望: alpha = n (复维数)
        expected_alpha = self.n
        
        return {
            'n_eigenvalues': len(eigenvalues),
            'fitted_alpha': alpha,
            'expected_alpha': expected_alpha,
            'fitted_A': A,
            'weyl_law_consistent': abs(alpha - expected_alpha) < 0.5,
        }


def test_laplacian_spectrum():
    """Laplacian 谱测试。"""
    print("=" * 60)
    print("Laplacian 谱计算测试")
    print("=" * 60)
    
    # 测试 1: n=1 椭圆曲线
    print("\n[测试 1] 椭圆曲线 (n=1)")
    T1 = ComplexTorus.from_elliptic_curve(1j)
    LS1 = LaplacianSpectrum(T1)
    
    spec = LS1.low_spectrum(max_eigenvalue=50.0)
    print(f"  特征值数: {len(spec)}")
    print(f"  前 10 个:")
    for ev, m in spec[:10]:
        print(f"    lambda={ev:.4f}, m={m}")
    
    # Weyl 定律
    weyl = LS1.verify_weyl_law(max_lambda=50.0)
    print(f"  Weyl 定律: alpha={weyl['fitted_alpha']:.2f} "
          f"(期望 {weyl['expected_alpha']})")
    
    # 测试 2: n=2
    print("\n[测试 2] Abelian 曲面 (n=2)")
    T2 = ComplexTorus(dimension=2)
    LS2 = LaplacianSpectrum(T2)
    
    spec2 = LS2.low_spectrum(max_eigenvalue=30.0)
    print(f"  特征值数: {len(spec2)}")
    
    weyl2 = LS2.verify_weyl_law(max_lambda=30.0)
    print(f"  Weyl 定律: alpha={weyl2['fitted_alpha']:.2f} "
          f"(期望 {weyl2['expected_alpha']})")
    
    # 谱密度
    lambdas, density = LS1.spectral_density(max_lambda=50.0, n_bins=10)
    print(f"\n  谱密度 (n=1, 前 5 bins):")
    for i in range(min(5, len(lambdas))):
        print(f"    lambda={lambdas[i]:.1f}: rho={density[i]:.4f}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_laplacian_spectrum()
