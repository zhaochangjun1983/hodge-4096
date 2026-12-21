# -*- coding: utf-8 -*-
"""
K3 曲面链A: NS格上 cycle 测度与收缩球偏差
==========================================

作者: 元图V7 数学基础层

核心:
    在 NS(X) tensor R (rho 维) 上构造 cycle 测度,
    计算收缩球偏差 Delta(R,C), 检验 O(ln R/R) 衰减。
    
    关键约束:
        nu_R 的支撑仅在 NS(X) tensor R (rho 维),
        不在整个 H^{1,1} 空间。超越 Hodge 类无 cycle 支撑。
"""

import numpy as np
from typing import List, Dict, Tuple
import logging
import math

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.k3.k3_surface import FermatK3, NeronSeveriLattice

logger = logging.getLogger("MathFoundations.Hodge.K3.CycleMeasure")


class K3CycleMeasure:
    """
    K3 曲面上 NS 格的 cycle 测度。
    
    与 Abelian 簇 CycleMeasure 的区别:
        1. 定义域: NS 格 (rho 维) 而非 H^{2p} 空间
        2. 尺度 R: 曲线次数/高度而非格向量模长
        3. 格点结构: NS 格的交点形式更复杂
    """
    
    def __init__(self, k3: FermatK3 = None):
        self.k3 = k3 or FermatK3()
        self.ns = self.k3.ns_lattice
        self.rho = self.ns.rho
    
    def measure_ball(self, center: np.ndarray, radius: float,
                      max_norm: float = 20.0) -> float:
        """
        计算 cycle 测度在球 B(center, radius) 上的值。
        
        nu_R(B) = #{cycle in B} / #{cycle total}
        """
        points = self.ns.generate_lattice_points(max_norm)
        if len(points) == 0:
            return 0.0
        
        dim = min(len(center), points.shape[1])
        distances = np.linalg.norm(points[:, :dim] - center[:dim], axis=1)
        count = np.sum(distances <= radius)
        return float(count) / len(points)
    
    def fourier_transform(self, k: np.ndarray,
                           max_norm: float = 20.0) -> complex:
        """
        cycle 测度的 Fourier 变换。
        
        nu_hat(k) = (1/N) sum_j exp(i <k, Z_j>)
        """
        points = self.ns.generate_lattice_points(max_norm)
        if len(points) == 0:
            return complex(0)
        
        dim = min(len(k), points.shape[1])
        phases = points[:, :dim] @ k[:dim]
        return complex(np.mean(np.exp(1j * phases)))
    
    def shrinking_ball_deviation(self, R: float, C: float = 1.0,
                                   n_test: int = 20) -> Dict:
        """
        收缩球偏差 Delta(R, C)。
        
        与 Abelian 簇的 Delta(T,C) 完全平行。
        """
        points = self.ns.generate_lattice_points(max_norm=R)
        if len(points) == 0:
            return {'R': R, 'ball_radius': 0.0, 'mu_0': 0.0, 'deviation': 0.0, 'bound': 1.0, 'ratio': 0.0}
        
        # 收缩球半径
        ball_radius = (C / R) ** (1.0 / self.rho) if R > 0 else 1.0
        
        # 均匀测度期望
        total_radius = R ** (1.0 / self.rho)
        mu_0 = (ball_radius / total_radius) ** self.rho if total_radius > 0 else 0.0
        
        max_dev = 0.0
        for i in range(min(n_test, len(points))):
            center = points[i % len(points)]
            mu_T = self.measure_ball(center, ball_radius, max_norm=R)
            dev = abs(mu_T - mu_0)
            if dev > max_dev:
                max_dev = dev
        
        bound = 2.0 * math.log(R + 1) / R if R > 1 else 1.0
        ratio = max_dev / bound if bound > 0 else 0.0
        
        return {
            'R': R,
            'ball_radius': ball_radius,
            'mu_0': mu_0,
            'deviation': max_dev,
            'bound': bound,
            'ratio': ratio,
        }
    
    def scan_R(self, R_values: List[float]) -> List[Dict]:
        """扫描 R 值, 观察偏差衰减。"""
        results = []
        for R in R_values:
            r = self.shrinking_ball_deviation(R)
            results.append(r)
            logger.info(f"R={R:.1f}: dev={r['deviation']:.6f}, bound={r['bound']:.6f}")
        return results


def test_k3_cycle_measure():
    """K3 cycle 测度测试。"""
    print("=" * 60)
    print("K3 Cycle Measure Tests")
    print("=" * 60)
    
    k3cm = K3CycleMeasure()
    
    # Test 1: Fourier decay
    print("\n[Test 1] Fourier Decay")
    for freq in [1.0, 5.0, 10.0]:
        k = np.random.randn(k3cm.rho) * freq
        ft = k3cm.fourier_transform(k, max_norm=10.0)
        print(f"  |k|={freq:.1f}: |nu_hat|={abs(ft):.4f}")
    
    # Test 2: Shrinking ball
    print("\n[Test 2] Shrinking Ball Deviation")
    R_values = [5.0, 10.0, 20.0, 50.0]
    scan = k3cm.scan_R(R_values)
    for r in scan:
        print(f"  R={r['R']:.1f}: dev={r['deviation']:.6f}, "
              f"bound={r['bound']:.6f}, ratio={r['ratio']:.4f}")
    
    print("\n" + "=" * 60)
    print("All K3 cycle measure tests completed")
    print("=" * 60)


if __name__ == "__main__":
    test_k3_cycle_measure()
