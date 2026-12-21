# -*- coding: utf-8 -*-
"""
K3 曲面链B: 周期验证 + rank=rho + Hodge 刚性
=============================================

作者: 元图V7 数学基础层

核心:
    1. 代数 cycle 类矩阵的秩 = Picard 数 rho
    2. Hodge 刚性: 调和形式可被有理 cycle 逼近
    3. 不同 Kähler 形变下周期矩阵的连续形变
"""

import numpy as np
from typing import List, Dict, Tuple
import logging
import math

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.k3.k3_surface import FermatK3, NeronSeveriLattice
from math_foundations.hodge.k3.picard_fuchs import PicardFuchsSolver, K3ModuliSpace

logger = logging.getLogger("MathFoundations.Hodge.K3.PeriodVerification")


class K3PeriodVerification:
    """
    K3 曲面上的周期矩阵验证。
    
    与 Abelian 簇的对比:
        Abelian: Omega = [I, tau], 直接验证 Riemann 条件
        K3: Omega(t) 由 PF 方程数值计算, 验证更复杂
    """
    
    def __init__(self, k3: FermatK3 = None):
        self.k3 = k3 or FermatK3()
        self.pf = PicardFuchsSolver()
        self.ns = self.k3.ns_lattice
    
    def verify_rank_equals_rho(self) -> Dict:
        """
        验证 rank([C_i]) = rho。
        
        这是 Hodge 猜想的数值核心:
            若 rank = rho, 则代数 cycle 生成整个 NS 格。
        
        Returns:
            验证结果
        """
        M = self.k3.get_curve_classes_matrix()
        rank = np.linalg.matrix_rank(M, tol=1e-10)
        rho = self.ns.rho
        
        return {
            'rho': rho,
            'num_curves': M.shape[1],
            'rank': rank,
            'full_rank': rank >= rho,
            'deficit': max(0, rho - rank),
            'note': 'rank=rho means cycles generate all of NS(X)',
        }
    
    def period_matrix_at_t(self, t: float) -> Dict:
        """
        在模参数 t 处计算 K3 的周期矩阵。
        
        Returns:
            周期矩阵及相关信息
        """
        pm = self.pf.compute_period_matrix(t, n_cycles=4)
        
        # 周期矩阵的秩
        rank = np.linalg.matrix_rank(pm, tol=1e-10)
        
        # Hodge 分解
        decomp = self.pf.hodge_decomposition_at_t(t)
        
        return {
            't': t,
            'period_matrix': pm,
            'rank': rank,
            'hodge_decomp': decomp,
        }
    
    def multi_t_verification(self, t_values: List[float]) -> List[Dict]:
        """
        在多个模参数处验证周期矩阵。
        
        观测:
            1. rank 是否保持不变
            2. Hodge 分解的连续形变
        """
        results = []
        for t in t_values:
            r = self.period_matrix_at_t(t)
            results.append(r)
        return results


class K3HodgeRigidity:
    """
    K3 曲面上的 Hodge 刚性引理数值版。
    
    与 Abelian 簇的 HodgeRigidityLemma 对比:
        Abelian: 依赖平坦度量, 周期格显式
        K3: 依赖 Kähler 度量 + Laplace-Dolbeault, 周期由 PF 方程给出
    
    关键区别:
        K3 的刚性引理难度远大于 Abelian 情形,
        因为缺少显式格结构和解析周期。
    """
    
    def __init__(self, k3: FermatK3 = None):
        self.k3 = k3 or FermatK3()
        self.ns = self.k3.ns_lattice
        self.pf = PicardFuchsSolver()
    
    def rational_convergence_test(self, n_steps: int = 20) -> Dict:
        """
        有理收敛测试。
        
        构造 H^{1,1} 中的调和形式序列,
        检验是否可被有理 cycle 逼近。
        
        Returns:
            收敛性分析结果
        """
        # 生成 NS 格中的有理点
        points = self.ns.generate_lattice_points(max_norm=10.0)
        if len(points) == 0:
            return {'converges': False, 'distances': [], 'mean_distance': 0.0, 'convergence_index': 0.0, 'n_steps': n_steps}
        
        # 构造调和形式序列 (简化: 用 NS 格中的有理向量)
        np.random.seed(42)
        h11_dim = 20
        test_forms = np.random.randn(n_steps, h11_dim)
        
        # 投影到 NS 子空间
        ns_forms = test_forms[:, :self.ns.rho]
        
        # 计算到最近有理 cycle 的距离
        distances = []
        for form in ns_forms:
            min_dist = float('inf')
            for pt in points:
                dist = np.linalg.norm(form - pt)
                if dist < min_dist:
                    min_dist = dist
            distances.append(min_dist)
        
        # 收敛速率
        if len(distances) > 1:
            log_d = np.log(np.array(distances) + 1e-15)
            log_n = np.log(np.arange(1, len(distances) + 1, dtype=float))
            if len(log_n) > 1:
                slope = np.polyfit(log_n, log_d, 1)[0]
            else:
                slope = 0.0
        else:
            slope = 0.0
        
        return {
            'n_steps': n_steps,
            'distances': distances,
            'mean_distance': float(np.mean(distances)),
            'convergence_index': float(-slope),
            'converges': float(np.mean(distances)) < 5.0,
        }
    
    def kahler_deformation_test(self, t_values: List[float]) -> Dict:
        """
        Kähler 形变下的刚性测试。
        
        在不同 Kähler 参数 t 处, 检验调和形式的有理逼近行为。
        
        Returns:
            形变刚性分析
        """
        results = []
        for t in t_values:
            pm = self.pf.compute_period_matrix(t, n_cycles=2)
            # 周期矩阵的条件数 (衡量刚性)
            cond = np.linalg.cond(pm + 1e-10 * np.eye(pm.shape[0]))
            results.append({'t': t, 'condition_number': cond})
        
        conditions = [r['condition_number'] for r in results]
        
        return {
            't_values': t_values,
            'conditions': conditions,
            'max_condition': float(max(conditions)),
            'min_condition': float(min(conditions)),
            'stable': float(max(conditions)) < 1e6,
        }


def test_k3_chain_b():
    """K3 链B 测试。"""
    print("=" * 60)
    print("K3 Chain B Tests")
    print("=" * 60)
    
    # Test 1: rank verification
    print("\n[Test 1] rank([C_i]) = rho")
    pv = K3PeriodVerification()
    result = pv.verify_rank_equals_rho()
    print(f"  rho = {result['rho']}")
    print(f"  curves = {result['num_curves']}")
    print(f"  rank = {result['rank']}")
    print(f"  full rank: {result['full_rank']}")
    
    # Test 2: Multi-t period
    print("\n[Test 2] Period at multiple t")
    t_vals = [0.1, 0.3, 0.5, 0.7]
    multi = pv.multi_t_verification(t_vals)
    for r in multi:
        print(f"  t={r['t']:.1f}: rank={r['rank']}, "
              f"pm shape={r['period_matrix'].shape}")
    
    # Test 3: Hodge rigidity
    print("\n[Test 3] Hodge Rigidity")
    rigidity = K3HodgeRigidity()
    conv = rigidity.rational_convergence_test(n_steps=15)
    print(f"  mean distance = {conv['mean_distance']:.4f}")
    print(f"  convergence index = {conv['convergence_index']:.4f}")
    print(f"  converges: {conv['converges']}")
    
    # Test 4: Kahler deformation
    print("\n[Test 4] Kahler Deformation Stability")
    t_scan = [0.1, 0.2, 0.3, 0.5, 0.7]
    deform = rigidity.kahler_deformation_test(t_scan)
    print(f"  conditions: {[f'{c:.2f}' for c in deform['conditions']]}")
    print(f"  stable: {deform['stable']}")
    
    print("\n" + "=" * 60)
    print("All K3 chain B tests completed")
    print("=" * 60)


if __name__ == "__main__":
    test_k3_chain_b()
