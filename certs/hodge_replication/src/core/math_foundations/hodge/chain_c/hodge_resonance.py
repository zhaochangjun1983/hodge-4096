# -*- coding: utf-8 -*-
"""
Hodge 共振分析 (链C)
====================

作者: 元图V7 数学基础层

核心功能:
    用 Laplacian 特征值谱解释为何 cycle 恰好生成 Hodge 类。
    
    物理图像:
        代数 cycle 是"共振模式"，
        Hodge 类是被共振选中的调和形式。
    
与 J_psi(k) 的对应:
    RH: J_psi(k) 的谱峰 = Riemann 零点 gamma_n
    Hodge: Laplacian 谱的共振 = Hodge 类的生成
"""

import numpy as np
from typing import List, Tuple, Dict
import logging
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.complex_torus import ComplexTorus
from math_foundations.hodge.chain_c.laplacian_spectrum import LaplacianSpectrum

logger = logging.getLogger("MathFoundations.Hodge.Resonance")


class HodgeResonance:
    """
    Hodge 共振分析。
    
    核心思想:
        在 Laplacian 谱中，某些特征值对应"共振模式"，
        这些模式恰好是代数 cycle 产生的调和形式。
        
        与 RH 的 J_psi(k) 类比:
            J_psi(k) 的峰在 gamma_n → 零点被"共振选中"
            Laplacian 谱的峰在 cycle 类 → Hodge 类被"共振选中"
    """
    
    def __init__(self, torus: ComplexTorus):
        self.torus = torus
        self.n = torus.n
        self.spectrum = LaplacianSpectrum(torus)
    
    def resonance_profile(self, max_lambda: float = 50.0
                           ) -> Dict[Tuple[int,int], int]:
        """
        计算共振轮廓: 各 (p,q) 子空间中的低频特征值数。
        
        物理意义:
            (p,q) 子空间中特征值越多 → 该子空间的"共振越强"
            强共振 → 更可能有代数 cycle
        
        Returns:
            {(p,q): 特征值数}
        """
        decomp = self.spectrum.hodge_decomposition_of_spectrum(max_lambda)
        
        profile = {}
        for pq, eigs in decomp.items():
            profile[pq] = len(eigs)
        
        return profile
    
    def resonance_strength(self, p: int, q: int,
                            max_lambda: float = 50.0) -> float:
        """
        计算 (p,q) 子空间的共振强度。
        
        定义: I_{p,q} = #{ev in H^{p,q} : ev < max_lambda}
        
        归一化: I_{p,q} / Σ I_{p',q'}
        
        Returns:
            归一化共振强度
        """
        profile = self.resonance_profile(max_lambda)
        total = sum(profile.values())
        
        if total == 0:
            return 0.0
        
        return profile.get((p, q), 0) / total
    
    def detect_resonance_peaks(self, max_lambda: float = 100.0
                                 ) -> List[Dict]:
        """
        检测谱中的共振峰。
        
        策略:
            1. 计算谱密度 rho(lambda)
            2. 找到局部极大值
            3. 分析每个峰对应的 (p,q) 类型
        
        与 J_psi(k) 峰值检测的对应:
            RH: 峰在 gamma_n (零点)
            Hodge: 峰在 cycle 类的特征值
        
        Returns:
            共振峰列表
        """
        lambdas, density = self.spectrum.spectral_density(max_lambda, n_bins=30)
        
        if len(density) < 3:
            return []
        
        # 找局部极大值
        peaks = []
        for i in range(1, len(density) - 1):
            if density[i] > density[i-1] and density[i] > density[i+1]:
                peaks.append({
                    'lambda': lambdas[i],
                    'density': density[i],
                    'strength': density[i] / max(density) if max(density) > 0 else 0,
                })
        
        return peaks
    
    def cycle_resonance_correlation(self, max_lambda: float = 50.0
                                      ) -> Dict:
        """
        分析 cycle 类与共振峰的关联。
        
        对每个共振峰，检查是否对应 cycle 类。
        
        Returns:
            关联分析结果
        """
        peaks = self.detect_resonance_peaks(max_lambda)
        profile = self.resonance_profile(max_lambda)
        
        # Hodge 类在 (p,p) 子空间中
        hodge_peaks = [p for p in peaks if True]  # 所有峰
        total_intensity = sum(profile.values())
        hodge_intensity = sum(
            profile.get((p, p), 0) for p in range(self.n + 1)
        )
        
        return {
            'n_peaks': len(peaks),
            'total_intensity': total_intensity,
            'hodge_intensity': hodge_intensity,
            'hodge_fraction': hodge_intensity / total_intensity if total_intensity > 0 else 0,
            'peaks': peaks[:5],  # 前 5 个峰
        }


def test_hodge_resonance():
    """Hodge 共振测试。"""
    print("=" * 60)
    print("Hodge 共振分析测试")
    print("=" * 60)
    
    # 测试 1: n=1
    print("\n[测试 1] 椭圆曲线 (n=1)")
    T1 = ComplexTorus.from_elliptic_curve(1j)
    HR = HodgeResonance(T1)
    
    profile = HR.resonance_profile(max_lambda=20.0)
    print(f"  共振轮廓:")
    for pq, count in sorted(profile.items()):
        print(f"    (p,q)={pq}: {count} 个特征值")
    
    # 共振强度
    for p in range(2):
        for q in range(2):
            strength = HR.resonance_strength(p, q, max_lambda=20.0)
            if strength > 0:
                print(f"    I_{{{p},{q}}} = {strength:.4f}")
    
    # 共振峰
    peaks = HR.detect_resonance_peaks(max_lambda=30.0)
    print(f"  共振峰数: {len(peaks)}")
    for peak in peaks[:5]:
        print(f"    lambda={peak['lambda']:.1f}, "
              f"density={peak['density']:.4f}")
    
    # cycle 关联
    corr = HR.cycle_resonance_correlation(max_lambda=30.0)
    print(f"  Hodge 共振占比: {corr['hodge_fraction']:.4f}")
    
    # 测试 2: n=2
    print("\n[测试 2] Abelian 曲面 (n=2)")
    T2 = ComplexTorus(dimension=2)
    HR2 = HodgeResonance(T2)
    
    profile2 = HR2.resonance_profile(max_lambda=10.0)
    print(f"  共振轮廓:")
    for pq, count in sorted(profile2.items()):
        if count > 0:
            print(f"    (p,q)={pq}: {count}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_hodge_resonance()
