# -*- coding: utf-8 -*-
"""
上同调空间中的 Cycle 测度
=========================

作者: 元图V7 数学基础层

核心数学:
    CycleMeasure 定义在上同调向量空间 H^{2p}(X, R) 中，
    不是定义在簇 X 上。cycle 是 H^{2p}(X, Q) 中的离散格点。
    
    与 PrimePhaseMeasure 的对应（修正2）:
        PrimePhaseMeasure: 质数 {p} → 相位 {θ_p} ∈ S¹（底流形上的测度）
        CycleMeasure: cycle 类 {Z_i} → 上同调类 {[Z_i]} ∈ H^{2p}(X,R)
    
    两者都是"线性/拓扑空间上离散格点的平均测度"，
    但承载空间维度和结构不同。
    
    核心对象:
        1. 球测度: μ(B(center, r)) = #{cycle ∈ B} / #{cycle total}
        2. Fourier 变换: μ̂(k) = Σ cycle · e^{i<k, cycle>}
        3. 收缩球偏差: Δ(r) = sup |μ(B_r) - μ₀(B_r)|

参考文献:
    [Mum] Mumford, Abelian Varieties, 1970
    [Voi] Voisin, Hodge Theory and Complex Algebraic Geometry, 2002
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import logging
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.abelian_variety import AbelianVariety

logger = logging.getLogger("MathFoundations.Hodge.CycleMeasure")


# ============================================================================
# 第1章: Cycle 格点枚举
# ============================================================================

class CycleLattice:
    """
    H^{2p}(X, Q) 中的 cycle 格点。
    
    数学:
        对 Abelian 簇 A = C^n / Lambda:
            H^{2p}(A, Z) ≅ Λ^{2p}(Z^{2n}) (格的 2p 次外幂)
        
        Cycle 格点 = 代数 cycle 类在 H^{2p}(A, R) 中的像
        对主极化: 由 E^p / p! 生成 (E 是 Riemann 形式)
    
    与 RH 框架的对应:
        素数 {p} 的枚举 → cycle 格点的枚举
        两者都是离散对象在连续空间中的分布
    """
    
    def __init__(self, variety: AbelianVariety, p: int, max_coeff: int = 5):
        """
        Args:
            variety: Abelian 簇
            p: 余维数
            max_coeff: 系数枚举范围 [-max_coeff, max_coeff]
        """
        self.variety = variety
        self.p = p
        self.n = variety.n
        self.max_coeff = max_coeff
        
        # H^{2p} 的维度 = C(2n, 2p)
        from math import comb
        self.dim = comb(2 * self.n, 2 * self.p)
        
        # 枚举有理 cycle 格点
        self._lattice_points = self._enumerate_rational_cycles()
        
        logger.info(
            f"Cycle 格点: p={self.p}, dim={self.dim}, "
            f"格点数={len(self._lattice_points)}"
        )
    
    def _enumerate_rational_cycles(self) -> np.ndarray:
        """
        枚举 H^{2p}(A, Q) 中的有理 cycle 格点。
        
        对主极化 Abelian 簇:
            cycle 格点由 E^p 的整数倍生成
            加上更高阶的 cycle (theta 除子的交)
        
        简化: 只枚举 E^k 的线性组合
        """
        from itertools import product as iprod
        
        points = []
        
        if self.p == 0:
            # H^0: 只有常数 0, 1
            points = [np.array([0.0]), np.array([1.0])]
        elif self.p == 1:
            # H^2: 由 Riemann 形式 E 生成
            # 加上格的外幂贡献
            h_11 = self.variety.torus.hodge_number(1, 1)
            
            # 枚举小整数系数的 cycle
            for coeffs in iprod(range(-self.max_coeff, self.max_coeff + 1), 
                                repeat=min(h_11, 3)):
                point = np.zeros(h_11, dtype=float)
                for i, c in enumerate(coeffs):
                    point[i] = c
                points.append(point)
        else:
            # H^{2p}: 由 E^p 生成
            h_pp = self.variety.torus.hodge_number(self.p, self.p)
            
            # E^p 的方向
            E_p = np.zeros(h_pp, dtype=float)
            E_p[0] = 1.0
            
            # 枚举 E^p 的整数倍
            for k in range(-self.max_coeff, self.max_coeff + 1):
                point = k * E_p
                points.append(point)
        
        if not points:
            return np.zeros((0, 1))
        
        return np.array(points)
    
    @property
    def points(self) -> np.ndarray:
        """返回所有 cycle 格点。"""
        return self._lattice_points
    
    @property
    def num_points(self) -> int:
        """cycle 格点数量。"""
        return len(self._lattice_points)


# ============================================================================
# 第2章: Cycle 测度
# ============================================================================

@dataclass
class CycleMeasureResult:
    """收缩球偏差的计算结果。"""
    radius: float           # 球半径
    center: np.ndarray      # 球心
    num_cycles_in_ball: int # 球内 cycle 数
    mu_T_value: float       # cycle 测度的值
    mu_0_value: float       # 均匀测度的值
    deviation: float        # |μ_T - μ₀|
    bound: float            # 理论边界
    ratio: float            # deviation / bound


class CycleMeasure:
    """
    上同调空间 H^{2p}(X, R) 中 cycle 格点的分布测度。
    
    注意（修正2）: 此测度定义在向量空间 H^{2p}(X,R) 中，
    不是定义在簇 X 上。cycle 是 H^{2p}(X,Q) 中的离散格点。
    
    与 PrimePhaseMeasure 的对应:
        PrimePhaseMeasure: 质数 {p} → 相位 {θ_p} ∈ S¹
            μ_T = (1/π(x)) Σ δ_{θ_p}
            μ₀ = dθ/(2π) (Haar 测度)
        
        CycleMeasure: cycle {Z_i} → 上同调类 {[Z_i]} ∈ H^{2p}(X,R)
            ν_R = (1/N(R)) Σ_{|Z_i|<R} δ_{[Z_i]/R}
            ν₀ = 归一化 Lebesgue 测度
    
    两者都是"线性/拓扑空间上离散格点的平均测度"，
    但承载空间维度和结构不同。
    """
    
    def __init__(self, variety: AbelianVariety, p: int, max_coeff: int = 5):
        """
        Args:
            variety: Abelian 簇
            p: 余维数 (测度定义在 H^{2p} 中)
            max_coeff: cycle 系数枚举范围
        """
        self.variety = variety
        self.p = p
        self.lattice = CycleLattice(variety, p, max_coeff)
        
        # 上同调空间的维度
        self.dim = self.lattice.dim
        
        logger.info(
            f"CycleMeasure: p={p}, dim(H^{{2p}})={self.dim}, "
            f"cycle 数={self.lattice.num_points}"
        )
    
    def measure_ball(self, center: np.ndarray, radius: float) -> float:
        """
        计算 cycle 测度在球 B(center, radius) 上的值。
        
        ν_R(B) = #{cycle ∈ B} / #{cycle total}
        
        与 PrimePhaseMeasure.measure_arc() 的对应:
            measure_arc: 计算弧段上的质数比例
            measure_ball: 计算球内的 cycle 比例
        
        Args:
            center: 球心 (在 H^{2p}(X,R) 中)
            radius: 球半径
        
        Returns:
            cycle 测度的值 ∈ [0, 1]
        """
        points = self.lattice.points
        if len(points) == 0:
            return 0.0
        
        # 计算到球心的距离
        distances = np.linalg.norm(points - center, axis=1)
        count = np.sum(distances <= radius)
        
        return float(count) / len(points)
    
    def uniform_measure_ball(self, center: np.ndarray, radius: float,
                               total_radius: float) -> float:
        """
        计算均匀测度在球上的值。
        
        μ₀(B(center, r)) = vol(B(center, r)) / vol(B(0, R))
        
        对 d 维球: vol(B(r)) / vol(B(R)) = (r/R)^d
        
        Args:
            center: 球心
            radius: 球半径
            total_radius: 总半径 (归一化)
        
        Returns:
            均匀测度的值
        """
        if total_radius <= 0:
            return 0.0
        ratio = min(radius / total_radius, 1.0)
        return ratio ** self.dim
    
    def fourier_transform_on_cohomology(self, k: np.ndarray) -> complex:
        """
        计算 cycle 测度的 Fourier 变换。
        
        ν̂(k) = (1/N) Σ_j e^{i<k, Z_j>}
        
        其中 Z_j 是 cycle 格点，k 是频率向量。
        
        与 PrimePhaseMeasure.fourier_coefficient() 的对应:
            μ̂_T(k) = (1/π(x)) Σ_{p≤x} e^{ik·ln(p)}
            ν̂(k) = (1/N) Σ_j e^{i<k, Z_j>}
        
        核心问题:
            RH: μ̂_T(k) → 0 的速率 ⟺ RH
            Hodge: ν̂(k) → 0 的速率 ⟺ cycle 的均匀分布 ⟺ Hodge 猜想
        
        Args:
            k: 频率向量 (在 H^{2p} 的对偶空间中)
        
        Returns:
            Fourier 变换值
        """
        points = self.lattice.points
        if len(points) == 0:
            return complex(0)
        
        # 确保维度匹配
        k = np.asarray(k, dtype=float)
        if len(k) != points.shape[1]:
            # 截断或填充
            if len(k) > points.shape[1]:
                k = k[:points.shape[1]]
            else:
                k = np.pad(k, (0, points.shape[1] - len(k)))
        
        # 计算 Fourier 变换
        phases = points @ k  # (N,)
        result = np.mean(np.exp(1j * phases))
        return complex(result)
    
    def fourier_decay_measurement(self, max_freq: float, n_samples: int = 20
                                    ) -> List[Tuple[float, complex]]:
        """
        测量 Fourier 变换的衰减行为。
        
        扫描 |k| 从 0 到 max_freq，测量 |ν̂(k)| 的衰减。
        
        与 RH 框架的对应:
            fourier_decay_precision() 测量 μ̂_T(k) 的衰减
            这里测量 ν̂(k) 的衰减
        
        物理意义:
            快速衰减 → cycle 均匀分布 → Hodge 猜想成立
            缓慢衰减 → cycle 聚集 → 可能有反例
        
        Args:
            max_freq: 最大频率
            n_samples: 采样数
        
        Returns:
            [(|k|, ν̂(k))] 的列表
        """
        results = []
        
        for i in range(n_samples):
            freq = max_freq * (i + 1) / n_samples
            
            # 随机方向
            k_dir = np.random.randn(self.dim)
            k_dir /= np.linalg.norm(k_dir)
            k = freq * k_dir
            
            ft = self.fourier_transform_on_cohomology(k)
            results.append((freq, ft))
        
        return results
    
    def compute_shrinking_ball_deviation(
        self, R: float, C: float = 1.0,
        n_test_balls: int = 20
    ) -> CycleMeasureResult:
        """
        计算收缩球上的密度偏差。
        
        Δ(R, C) = sup_{B: |B|=C/R} |ν(B) - ν₀(B)|
        
        与 ShrinkingArcDensity 的对应:
            Δ(T, C) = sup_{I: |I|=C/T} |μ_T(I) - μ₀(I)|
            
            这里 T → R (参数), I → B (球), μ_T → ν (cycle 测度)
        
        关键区别（修正2）:
            RH: 弧段在 S^1 (底流形) 上
            Hodge: 球在 H^{2p} (上同调空间) 中
        
        Args:
            R: 参数 (类似 RH 中的 T)
            C: 球体积系数
            n_test_balls: 测试球的数量
        
        Returns:
            CycleMeasureResult
        """
        # 收缩球半径: |B| ~ C/R → r ~ (C/R)^{1/dim}
        if self.dim > 0:
            ball_radius = (C / R) ** (1.0 / self.dim)
        else:
            ball_radius = C / R
        
        # 总半径 (归一化)
        total_radius = 1.0
        mu_0_value = self.uniform_measure_ball(
            np.zeros(self.dim), ball_radius, total_radius
        )
        
        max_deviation = 0.0
        worst_center = np.zeros(self.dim)
        num_in_ball = 0
        
        # 在 cycle 格点附近采样球心
        points = self.lattice.points
        if len(points) == 0:
            return CycleMeasureResult(
                radius=ball_radius,
                center=np.zeros(self.dim),
                num_cycles_in_ball=0,
                mu_T_value=0.0,
                mu_0_value=mu_0_value,
                deviation=mu_0_value,
                bound=2.0 * math.log(R) / R if R > 1 else 1.0,
                ratio=float('inf'),
            )
        
        for i in range(min(n_test_balls, len(points))):
            center = points[i % len(points)]
            
            mu_T = self.measure_ball(center, ball_radius)
            deviation = abs(mu_T - mu_0_value)
            
            if deviation > max_deviation:
                max_deviation = deviation
                worst_center = center.copy()
                num_in_ball = int(np.sum(
                    np.linalg.norm(points - center, axis=1) <= ball_radius
                ))
        
        # 理论边界: O(ln R / R)
        bound = 2.0 * math.log(R) / R if R > 1 else 1.0
        ratio = max_deviation / bound if bound > 0 else float('inf')
        
        return CycleMeasureResult(
            radius=ball_radius,
            center=worst_center,
            num_cycles_in_ball=num_in_ball,
            mu_T_value=self.measure_ball(worst_center, ball_radius),
            mu_0_value=mu_0_value,
            deviation=max_deviation,
            bound=bound,
            ratio=ratio,
        )
    
    def scan_R_values(self, R_values: List[float], C: float = 1.0
                       ) -> List[CycleMeasureResult]:
        """
        扫描一系列 R 值，观察收缩球偏差的衰减趋势。
        
        与 ShrinkingArcDensity.scan_x_values() 的对应:
            x → R (参数)
            Δ(T,C) → Δ(R,C) (偏差)
        """
        results = []
        for R in R_values:
            result = self.compute_shrinking_ball_deviation(R, C)
            results.append(result)
            logger.info(
                f"R={R:.1f}: 半径={result.radius:.4f}, "
                f"偏差={result.deviation:.6f}, "
                f"边界={result.bound:.6f}, "
                f"比值={result.ratio:.4f}"
            )
        return results


# ============================================================================
# 第3章: 数值验证
# ============================================================================

def test_cycle_measure():
    """Cycle 测度测试。"""
    print("=" * 60)
    print("Cycle 测度测试")
    print("=" * 60)
    
    # 测试 1: 椭圆曲线 (n=1, p=1)
    print("\n[测试 1] 椭圆曲线 E, p=1")
    E1 = AbelianVariety.from_elliptic_curve(1j)
    CM = CycleMeasure(E1, p=1, max_coeff=3)
    
    print(f"  H^2 维度: {CM.dim}")
    print(f"  Cycle 格点数: {CM.lattice.num_points}")
    
    # Fourier 衰减
    print("\n  Fourier 衰减测量:")
    decay = CM.fourier_decay_measurement(max_freq=10.0, n_samples=5)
    for freq, ft in decay:
        print(f"    |k|={freq:.2f}: |nu_hat|={abs(ft):.4f}")
    
    # 收缩球偏差
    print("\n  收缩球偏差:")
    R_values = [5.0, 10.0, 20.0, 50.0, 100.0]
    scan = CM.scan_R_values(R_values, C=1.0)
    for r in scan:
        print(f"    R={r.radius:.4f}: deviation={r.deviation:.6f}, "
              f"bound={r.bound:.6f}, ratio={r.ratio:.4f}")
    
    # 测试 2: Abelian 曲面 (n=2, p=1)
    print("\n[测试 2] Abelian 曲面 A, p=1")
    A2 = AbelianVariety(dimension=2)
    CM2 = CycleMeasure(A2, p=1, max_coeff=2)
    
    print(f"  H^2 维度: {CM2.dim}")
    print(f"  Cycle 格点数: {CM2.lattice.num_points}")
    
    decay2 = CM2.fourier_decay_measurement(max_freq=5.0, n_samples=5)
    print("  Fourier 衰减:")
    for freq, ft in decay2:
        print(f"    |k|={freq:.2f}: |nu_hat|={abs(ft):.4f}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_cycle_measure()
