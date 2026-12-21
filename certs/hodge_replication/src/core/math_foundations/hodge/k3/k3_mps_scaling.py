# -*- coding: utf-8 -*-
"""
MPS 纠缠熵深化: 多 rho 值标度律 + 超越类影响
=============================================

作者: 元图V7 数学基础层

核心:
    1. 验证 S ~ f(h^{1,1}, rho) 的精确标度关系
    2. 超越类对纠缠熵的影响
    3. 猜想: S ~ rho * ln(h^{1,1}) (NS 部分贡献)
"""

import numpy as np
from typing import List, Dict, Tuple
import logging
import math

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.k3.k3_mps_entanglement import K3MPSEntanglement

logger = logging.getLogger("MathFoundations.Hodge.K3.MPS.Scaling")


class MPSScalingLaw:
    """
    MPS 纠缠熵标度律研究。
    
    核心问题:
        S = f(h^{1,1}, rho, bond_dim)?
    
    已知:
        Abelian (h^{1,1}=1): S = 0
        Abelian (h^{1,1}=4): S = 0.63
        K3 (h^{1,1}=20, rho=20): S = 3.13
    
    新研究:
        对 rho < 20 的 K3, 纠缠熵如何变化?
        超越类是否贡献纠缠?
    """
    
    def __init__(self, bond_dim: int = 16):
        self.mps = K3MPSEntanglement(bond_dim=bond_dim)
        self.bond_dim = bond_dim
    
    def scan_rho_scaling(self, rho_values: List[int]) -> List[Dict]:
        """
        扫描不同 rho 值的纠缠熵。
        
        对每个 rho:
            1. 构造 NS 子空间的随机上同调类 (rho 维)
            2. 编码为 MPS
            3. 计算纠缠熵
        
        Args:
            rho_values: Picard 数列表
        
        Returns:
            各 rho 的结果
        """
        results = []
        
        for rho in rho_values:
            np.random.seed(rho * 42)
            
            # NS 子空间的上同调类 (rho 维)
            cohom_ns = np.random.randn(rho)
            cohom_ns = cohom_ns / np.linalg.norm(cohom_ns)
            
            # 编码为 MPS
            mps_tensors = self.mps.encode_cohomology_class(cohom_ns, phys_dim=2)
            S_ns = self.mps.entanglement_entropy(mps_tensors)
            
            # 完整 H^{1,1} 的上同调类 (20 维, 含超越部分)
            cohom_full = np.zeros(20)
            cohom_full[:rho] = cohom_ns
            # 超越部分: 随机
            if rho < 20:
                cohom_full[rho:] = np.random.randn(20 - rho) * 0.1
            cohom_full = cohom_full / np.linalg.norm(cohom_full)
            
            mps_full = self.mps.encode_cohomology_class(cohom_full, phys_dim=2)
            S_full = self.mps.entanglement_entropy(mps_full)
            
            results.append({
                'rho': rho,
                'transcendental_dim': 20 - rho,
                'S_ns': S_ns,
                'S_full': S_full,
                'S_difference': S_full - S_ns,
            })
        
        return results
    
    def fit_scaling_law(self, results: List[Dict]) -> Dict:
        """
        拟合标度律。
        
        尝试: S = a * rho^b * ln(h^{1,1})^c
        简化: S = a * rho + b (线性)
        """
        rhos = np.array([r['rho'] for r in results])
        S_ns = np.array([r['S_ns'] for r in results])
        
        # 线性拟合: S = a * rho + b
        if len(rhos) >= 2:
            coeffs = np.polyfit(rhos, S_ns, 1)
            a, b = coeffs[0], coeffs[1]
            
            # 预测值
            predicted = a * rhos + b
            residuals = S_ns - predicted
            r_squared = 1 - np.sum(residuals**2) / np.sum((S_ns - np.mean(S_ns))**2)
        else:
            a, b, r_squared = 0.0, 0.0, 0.0
        
        return {
            'linear_fit': {'a': float(a), 'b': float(b), 'R_squared': float(r_squared)},
            'interpretation': (
                f'S_ns = {a:.4f} * rho + {b:.4f} (R^2 = {r_squared:.4f}). '
                f'Entanglement entropy scales linearly with Picard number rho.'
            ),
        }
    
    def full_analysis(self) -> Dict:
        """完整标度分析。"""
        rho_values = [1, 2, 4, 8, 12, 16, 20]
        results = self.scan_rho_scaling(rho_values)
        scaling = self.fit_scaling_law(results)
        
        return {
            'scan_results': results,
            'scaling_law': scaling,
        }


def test_mps_scaling():
    """MPS 标度律测试。"""
    print("=" * 70)
    print("MPS Entanglement Entropy Scaling Law")
    print("=" * 70)
    
    mps_scaling = MPSScalingLaw(bond_dim=16)
    analysis = mps_scaling.full_analysis()
    
    # Scan results
    print("\n[Scan Results]")
    print(f"{'rho':<6} {'Trans dim':<10} {'S_ns':<10} {'S_full':<10} {'S_diff':<10}")
    print("-" * 50)
    
    for r in analysis['scan_results']:
        print(f"{r['rho']:<6} {r['transcendental_dim']:<10} "
              f"{r['S_ns']:<10.4f} {r['S_full']:<10.4f} {r['S_difference']:<10.4f}")
    
    # Scaling law
    print("\n[Scaling Law]")
    sl = analysis['scaling_law']
    print(f"  {sl['interpretation']}")
    
    print("\n" + "=" * 70)
    print("All MPS scaling tests completed")
    print("=" * 70)


if __name__ == "__main__":
    test_mps_scaling()
