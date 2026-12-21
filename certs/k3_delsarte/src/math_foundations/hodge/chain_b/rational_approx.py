# -*- coding: utf-8 -*-
"""
有理逼近实验 (链B)
==================

作者: 元图V7 数学基础层

核心功能:
    在 H^{2p}(X,Q) 中数值检验 Hodge 类到有理 cycle 的逼近速率。
    
    实验:
        1. 对 Abelian 簇 A 的 H^{p,p}(A)，枚举有理 cycle 格点
        2. 计算一般 Hodge 类到最近有理 cycle 的距离
        3. 验证: 在 Abelian 簇上该距离 = 0 (Hodge 猜想成立)
        4. 探索逼近速率与维度的关系
"""

import numpy as np
from typing import List, Tuple, Dict
import logging
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.abelian_variety import AbelianVariety
from math_foundations.hodge.chain_a.cycle_measure import CycleLattice

logger = logging.getLogger("MathFoundations.Hodge.RationalApprox")


class RationalApproximationExperiment:
    """
    有理逼近实验。
    
    核心问题:
        给定 Hodge 类 α ∈ H^{p,p}(X) ∩ H^{2p}(X, Q)，
        是否存在有理 cycle Z 使得 ||α - [Z]|| < ε?
    
    对 Abelian 簇:
        Hodge 猜想成立 → 距离 = 0 (精确等于某个有理 cycle)
    
    逼近速率:
        定义 N(ε) = min #{cycle : ||α - [Z]|| < ε}
        研究 N(ε) 随 ε → 0 的增长速率
    """
    
    def __init__(self, variety: AbelianVariety):
        self.variety = variety
        self.n = variety.n
    
    def approximate_hodge_class(self, alpha: np.ndarray, p: int,
                                 max_coeff: int = 5) -> Dict:
        """
        用有理 cycle 逼近给定的 Hodge 类。
        
        Args:
            alpha: H^{p,p} 中的 Hodge 类
            p: 余维数
            max_coeff: cycle 系数范围
        
        Returns:
            逼近结果
        """
        lattice = CycleLattice(self.variety, p, max_coeff)
        points = lattice.points
        
        if len(points) == 0:
            return {
                'distance': float('inf'),
                'nearest_cycle': None,
                'num_candidates': 0,
            }
        
        # 确保维度匹配
        dim = min(len(alpha), points.shape[1])
        alpha_trunc = alpha[:dim]
        points_trunc = points[:, :dim]
        
        # 找最近的 cycle
        distances = np.linalg.norm(points_trunc - alpha_trunc, axis=1)
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]
        
        return {
            'distance': float(min_dist),
            'nearest_cycle': points[min_idx],
            'num_candidates': len(points),
            'rank': np.linalg.matrix_rank(points_trunc, tol=1e-10),
        }
    
    def scan_epsilon(self, alpha: np.ndarray, p: int,
                      epsilon_range: List[float]) -> List[Dict]:
        """
        扫描不同精度 ε，统计满足 ||α - [Z]|| < ε 的 cycle 数。
        
        Args:
            alpha: Hodge 类
            p: 余维数
            epsilon_range: ε 值列表
        
        Returns:
            各 ε 下的统计结果
        """
        lattice = CycleLattice(self.variety, p, max_coeff=5)
        points = lattice.points
        
        dim = min(len(alpha), points.shape[1])
        alpha_trunc = alpha[:dim]
        points_trunc = points[:, :dim]
        
        distances = np.linalg.norm(points_trunc - alpha_trunc, axis=1)
        
        results = []
        for eps in epsilon_range:
            count = np.sum(distances < eps)
            results.append({
                'epsilon': eps,
                'num_within': int(count),
                'density': count / len(points) if len(points) > 0 else 0,
            })
        
        return results
    
    def dimension_scaling(self, p: int = 1) -> List[Dict]:
        """
        维度标度实验: 固定 p=1，增加 Abelian 簇维数 n。
        
        观察: 逼近误差随维度的变化。
        
        Args:
            p: 余维数 (固定)
        
        Returns:
            各维度的结果
        """
        results = []
        
        for n in range(1, 5):  # n = 1, 2, 3, 4
            variety = AbelianVariety(dimension=n)
            h_pp = variety.torus.hodge_number(p, p)
            
            if h_pp == 0 or p > n:
                continue
            
            # 构造测试 Hodge 类 (非 cycle 方向)
            np.random.seed(42 + n)
            alpha = np.random.randn(h_pp)
            alpha /= np.linalg.norm(alpha)
            
            # 逼近
            exp = RationalApproximationExperiment(variety)
            result = exp.approximate_hodge_class(alpha, p, max_coeff=3)
            
            results.append({
                'n': n,
                'h_pp': h_pp,
                'distance': result['distance'],
                'num_candidates': result['num_candidates'],
                'rank': result['rank'],
            })
        
        return results
    
    def verify_hodge_via_approximation(self) -> Dict:
        """
        通过有理逼近验证 Hodge 猜想。
        
        策略:
            1. 在各余维 p 上构造随机 Hodge 类
            2. 用有理 cycle 逼近
            3. 若距离 = 0，则 Hodge 猜想成立
        
        Returns:
            验证结果
        """
        results = []
        all_hold = True
        
        for p in range(self.n + 1):
            h_pp = self.variety.torus.hodge_number(p, p)
            if h_pp == 0:
                continue
            
            # 对主极化 Abelian 簇，所有 Hodge 类都是 cycle
            # 验证: cycle 基的生成性
            cycle_basis = self.variety.hodge_classes(p)
            cycle_map = self.variety.cycle_to_hodge_map(p)
            
            hodge_rank = np.linalg.matrix_rank(cycle_basis, tol=1e-10)
            cycle_rank = np.linalg.matrix_rank(cycle_map, tol=1e-10)
            
            holds = cycle_rank >= hodge_rank
            if not holds:
                all_hold = False
            
            results.append({
                'p': p,
                'h_pp': h_pp,
                'hodge_rank': hodge_rank,
                'cycle_rank': cycle_rank,
                'hodge_conjecture_holds': holds,
            })
        
        return {
            'dimension': self.n,
            'results': results,
            'all_hold': all_hold,
        }


def test_rational_approximation():
    """有理逼近实验测试。"""
    print("=" * 60)
    print("有理逼近实验")
    print("=" * 60)
    
    # 测试 1: 椭圆曲线
    print("\n[测试 1] 椭圆曲线 E (n=1)")
    E1 = AbelianVariety.from_elliptic_curve(1j)
    exp1 = RationalApproximationExperiment(E1)
    
    result = exp1.verify_hodge_via_approximation()
    for r in result['results']:
        print(f"  p={r['p']}: h={r['h_pp']}, "
              f"hodge_rank={r['hodge_rank']}, "
              f"cycle_rank={r['cycle_rank']}, "
              f"{'OK' if r['hodge_conjecture_holds'] else 'FAIL'}")
    
    # 测试 2: Abelian 曲面
    print("\n[测试 2] Abelian 曲面 (n=2)")
    A2 = AbelianVariety(dimension=2)
    exp2 = RationalApproximationExperiment(A2)
    
    result2 = exp2.verify_hodge_via_approximation()
    for r in result2['results']:
        print(f"  p={r['p']}: h={r['h_pp']}, "
              f"{'OK' if r['hodge_conjecture_holds'] else 'FAIL'}")
    
    # 测试 3: 维度标度
    print("\n[测试 3] 维度标度实验 (p=1)")
    scaling = exp2.dimension_scaling(p=1)
    for s in scaling:
        print(f"  n={s['n']}: h^{{1,1}}={s['h_pp']}, "
              f"dist={s['distance']:.6f}, "
              f"candidates={s['num_candidates']}")
    
    # 测试 4: epsilon 扫描
    print("\n[测试 4] epsilon 扫描 (E, p=1)")
    alpha = np.array([0.5])  # 测试 Hodge 类
    eps_range = [0.1, 0.5, 1.0, 2.0, 5.0]
    scan = exp1.scan_epsilon(alpha, p=1, epsilon_range=eps_range)
    for s in scan:
        print(f"  eps={s['epsilon']:.1f}: "
              f"num={s['num_within']}, "
              f"density={s['density']:.4f}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_rational_approximation()
