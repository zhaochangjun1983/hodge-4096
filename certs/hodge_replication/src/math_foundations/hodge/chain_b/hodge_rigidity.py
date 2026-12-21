# -*- coding: utf-8 -*-
"""
Hodge 刚性数值验证 (链B)
========================

作者: 元图V7 数学基础层

核心功能:
    数值验证 Hodge 刚性——调和形式族在有理上同调中的收敛行为。

与 CircleRigidityLemma 的对比（修正3）:
    CircleRigidity: 实流形 S¹，测度弱*收敛 → 弧段均匀
        工具: Stone-Weierstrass + Portmanteau 定理
    HodgeRigidity: 复流形 X，调和形式族 → 有理 cycle 子空间逼近
        工具: Kähler 度量 + Laplace-Dolbeault 算子 + Hodge 定理
    
    共性: 紧致空间上的收敛蕴含离散生成元逼近
    差异: 证明工具难度差距极大
"""

import numpy as np
from typing import List, Tuple, Dict
import logging
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.abelian_variety import AbelianVariety

logger = logging.getLogger("MathFoundations.Hodge.Rigidity")


class HodgeRigidityLemma:
    """
    Hodge 刚性引理（数值版本）。
    
    陈述（数值版）:
        对 Abelian 簇 A 上的调和 (p,p)-形式族 {ω_t}:
            若 ω_t → ω_∞ (在 H^{p,p}(A, R) 中)
            且 ω_∞ ∈ H^{p,p}(A, Q)
            则 ω_∞ 到最近有理 cycle 的距离 → 0
    
    与 CircleRigidityLemma 的对比（修正3）:
        CircleRigidity: μ_T →* μ₀ ⟹ 弧段均匀
            实流形，测度论工具
        HodgeRigidity: ω_t → ω_∞ ∈ H^{2p}(Q) ⟹ cycle 逼近
            复流形，Kähler + Dolbeault 工具
    """
    
    def __init__(self, variety: AbelianVariety):
        self.variety = variety
        self.n = variety.n
    
    def verify_rational_convergence(self, n_steps: int = 20) -> List[Dict]:
        """
        数值验证有理收敛性。
        
        构造调和形式族 ω_t = (1-t) * ω_0 + t * ω_cycle，
        其中 ω_cycle 是有理 cycle 类。
        
        验证: 当 t → 1 时，ω_t 到最近 cycle 的距离 → 0。
        
        Args:
            n_steps: 迭代步数
        
        Returns:
            各步结果列表
        """
        results = []
        
        for p in range(1, self.n + 1):
            h_pp = self.variety.torus.hodge_number(p, p)
            if h_pp == 0:
                continue
            
            # 获取 cycle 基
            cycle_basis = self.variety.hodge_classes(p)
            if cycle_basis.shape[1] == 0:
                continue
            
            # 目标 cycle (有理类)
            omega_cycle = cycle_basis[:, 0].real
            
            # 起始点: 随机 Hodge 类
            np.random.seed(42 + p)
            omega_0 = np.random.randn(h_pp)
            omega_0 /= np.linalg.norm(omega_0)
            
            # 迭代: ω_t = (1-t) * ω_0 + t * ω_cycle
            for step in range(n_steps + 1):
                t = step / n_steps
                omega_t = (1 - t) * omega_0 + t * omega_cycle
                
                # 计算到最近有理 cycle 的距离
                dist = self.compute_distance_to_cycle_lattice(
                    omega_t, p
                )
                
                results.append({
                    'p': p,
                    'step': step,
                    't': t,
                    'distance_to_cycle': dist,
                    'norm': float(np.linalg.norm(omega_t)),
                })
        
        return results
    
    def compute_distance_to_cycle_lattice(self, hodge_class: np.ndarray,
                                            p: int) -> float:
        """
        计算 Hodge 类到最近有理 cycle 的距离。
        
        d(ω, L) = min_{c ∈ L} ||ω - c||
        
        其中 L 是 cycle 格点（有理上同调类的离散集合）。
        
        对 Abelian 簇:
            若 Hodge 猜想成立，则 d = 0 对所有 Hodge 类
        
        Args:
            hodge_class: H^{p,p} 中的类
            p: 余维数
        
        Returns:
            到最近 cycle 的距离
        """
        from math_foundations.hodge.chain_a.cycle_measure import CycleLattice
        
        lattice = CycleLattice(self.variety, p, max_coeff=3)
        points = lattice.points
        
        if len(points) == 0:
            return float('inf')
        
        # 确保维度匹配
        h_class = hodge_class[:points.shape[1]]
        
        # 计算最小距离
        distances = np.linalg.norm(points - h_class, axis=1)
        return float(np.min(distances))
    
    def convergence_rate(self, p: int = 1) -> Dict:
        """
        分析收敛速率。
        
        拟合: d(t) ~ C * (1-t)^alpha
        其中 alpha 是收敛指数。
        
        alpha > 0: 收敛 (cycle 逼近)
        alpha = 0: 不收敛 (可能有反例)
        
        Args:
            p: 余维数
        
        Returns:
            收敛速率分析结果
        """
        h_pp = self.variety.torus.hodge_number(p, p)
        if h_pp == 0:
            return {'error': f'h^{{{p},{p}}} = 0'}
        
        cycle_basis = self.variety.hodge_classes(p)
        omega_cycle = cycle_basis[:, 0].real
        
        np.random.seed(42)
        omega_0 = np.random.randn(h_pp)
        omega_0 /= np.linalg.norm(omega_0)
        
        ts = np.linspace(0, 1, 50)
        distances = []
        
        for t in ts:
            omega_t = (1 - t) * omega_0 + t * omega_cycle
            dist = self.compute_distance_to_cycle_lattice(omega_t, p)
            distances.append(dist)
        
        distances = np.array(distances)
        
        # 拟合: d ~ C * (1-t)^alpha
        nonzero = distances > 1e-10
        if np.sum(nonzero) > 2:
            log_d = np.log(distances[nonzero])
            log_1mt = np.log(1 - ts[nonzero] + 1e-15)
            
            coeffs = np.polyfit(log_1mt, log_d, 1)
            alpha = coeffs[0]
            C = np.exp(coeffs[1])
        else:
            alpha = 0.0
            C = 0.0
        
        return {
            'p': p,
            'alpha': alpha,
            'C': C,
            'initial_distance': distances[0],
            'final_distance': distances[-1],
            'convergence': alpha > 0,
        }


def test_hodge_rigidity():
    """Hodge 刚性测试。"""
    print("=" * 60)
    print("Hodge 刚性引理测试")
    print("=" * 60)
    
    # 测试 1: 椭圆曲线
    print("\n[测试 1] 椭圆曲线 E (n=1)")
    E1 = AbelianVariety.from_elliptic_curve(1j)
    HR = HodgeRigidityLemma(E1)
    
    results = HR.verify_rational_convergence(n_steps=10)
    for r in results:
        print(f"  p={r['p']}, t={r['t']:.2f}: "
              f"dist={r['distance_to_cycle']:.6f}")
    
    # 测试 2: 收敛速率
    print("\n[测试 2] 收敛速率分析")
    rate = HR.convergence_rate(p=1)
    print(f"  p=1: alpha={rate['alpha']:.4f}, "
          f"初始距离={rate['initial_distance']:.6f}, "
          f"最终距离={rate['final_distance']:.6f}")
    print(f"  收敛: {'是' if rate['convergence'] else '否'}")
    
    # 测试 3: Abelian 曲面
    print("\n[测试 3] Abelian 曲面 (n=2)")
    A2 = AbelianVariety(dimension=2)
    HR2 = HodgeRigidityLemma(A2)
    
    for p in [1, 2]:
        rate2 = HR2.convergence_rate(p=p)
        if 'error' not in rate2:
            print(f"  p={p}: alpha={rate2['alpha']:.4f}, "
                  f"收敛={'是' if rate2['convergence'] else '否'}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_hodge_rigidity()
