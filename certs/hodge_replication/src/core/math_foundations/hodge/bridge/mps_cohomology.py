# -*- coding: utf-8 -*-
"""
MPS 编码上同调类 (桥接模块)
===========================

作者: 元图V7 数学基础层

核心功能:
    将 PrimeMPSBridge 推广到上同调空间的张量网络编码。
    用 MPS 的纠缠熵捕获 Hodge 数的结构。

与 PrimeMPSBridge 的对应:
    encode_phases_to_mps() → encode_cohomology_to_mps()
    compute_entanglement_entropy() → cohomology_entanglement_entropy()
    
    纠缠熵与 Hodge 数的关系:
        S(l) ~ (c/3) ln l  →  S(l) 反映 Hodge 钻石结构
"""

import numpy as np
from typing import List, Tuple, Dict
import logging
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.abelian_variety import AbelianVariety

logger = logging.getLogger("MathFoundations.Hodge.MPSCohomology")


class CohomologyMPSBridge:
    """
    上同调类的 MPS 编码。
    
    核心思路:
        1. 将 Abelian 簇的上同调类编码为 MPS 张量链
        2. 计算纠缠熵 S(l) 随子系统大小 l 的变化
        3. 分析 S(l) 与 Hodge 数的关系
    
    与 PrimeMPSBridge 的对应:
        质数相位 → 周期向量 (上同调坐标)
        MPS 键维度 → 逼近 Hodge 类的精度
        纠缠熵 → Hodge 数的信息论解释
    
    物理图像:
        上同调类的"量子纠缠"结构反映了代数几何的深层性质。
        Hodge 分解对应 MPS 的 Schmidt 分解。
    """
    
    def __init__(self, variety: AbelianVariety, bond_dim: int = 16):
        self.variety = variety
        self.n = variety.n
        self.bond_dim = bond_dim
    
    def encode_cohomology_to_mps(self, p: int, n_qubits: int = 8
                                    ) -> List[np.ndarray]:
        """
        将 H^{p,p} 中的 cycle 类编码为 MPS。
        
        编码方案:
            1. 取 cycle 格点在 H^{p,p} 中的坐标
            2. 归一化为概率幅
            3. SVD 分解为 MPS 张量链
        
        与 PrimeMPSBridge.encode_phases_to_mps() 的对应:
            质数相位直方图 → cycle 坐标直方图
            物理态 |k⟩ → 上同调基元素
        
        Args:
            p: 余维数
            n_qubits: 量子比特数 (决定分辨率)
        
        Returns:
            MPS 张量列表
        """
        h_pp = self.variety.torus.hodge_number(p, p)
        if h_pp == 0:
            return []
        
        # 获取 cycle 格点
        from math_foundations.hodge.chain_a.cycle_measure import CycleLattice
        lattice = CycleLattice(self.variety, p, max_coeff=3)
        points = lattice.points
        
        if len(points) == 0:
            return []
        
        # 构建概率幅
        dim = min(h_pp, points.shape[1])
        n_bins = 2 ** min(n_qubits, 8)
        
        # 将 cycle 坐标映射到格点
        amplitudes = np.zeros(n_bins, dtype=float)
        for pt in points:
            # 将连续坐标映射到离散格
            idx = int(np.sum(np.abs(pt[:dim])) * n_bins / dim) % n_bins
            amplitudes[idx] += 1.0
        
        # 归一化
        total = np.sum(amplitudes)
        if total > 0:
            amplitudes = np.sqrt(amplitudes / total)
        else:
            return []
        
        # SVD 分解为 MPS
        n_sites = min(n_qubits, int(math.log2(n_bins)))
        if n_sites < 2:
            n_sites = 2
        
        tensors = []
        remaining = amplitudes.reshape(-1)
        
        for i in range(n_sites):
            n_states = 2
            left_dim = 1 if i == 0 else min(self.bond_dim, 2 ** i)
            right_dim = 1 if i == n_sites - 1 else min(self.bond_dim, 2 ** (n_sites - i - 1))
            
            mat_size = left_dim * n_states
            total_needed = mat_size * right_dim
            
            if len(remaining) < total_needed:
                remaining = np.pad(remaining, total_needed - len(remaining))
            
            mat = remaining[:total_needed].reshape(mat_size, right_dim)
            U, S, Vt = np.linalg.svd(mat, full_matrices=False)
            
            k = min(len(S), self.bond_dim)
            U = U[:, :k]
            S = S[:k]
            Vt = Vt[:k, :]
            
            tensor = U.reshape(left_dim, n_states, k) if i < n_sites - 1 else U.reshape(left_dim, n_states, 1)
            tensors.append(tensor)
            
            remaining = (np.diag(S) @ Vt).flatten()
        
        return tensors
    
    def compute_entanglement_entropy(self, mps_tensors: List[np.ndarray],
                                      site: int) -> float:
        """
        计算 MPS 在指定位置的纠缠熵。
        
        简化方法: 直接对 MPS 做全局收缩得到波函数，
        然后计算约化密度矩阵的熵。
        
        Args:
            mps_tensors: MPS 张量列表
            site: 切割位置
        
        Returns:
            纠缠熵值
        """
        if site <= 0 or site >= len(mps_tensors):
            return 0.0
        
        try:
            # 收缩所有张量得到波函数
            psi = mps_tensors[0]
            for i in range(1, len(mps_tensors)):
                psi = np.tensordot(psi, mps_tensors[i], axes=([-1], [0]))
            
            # 展平为向量
            psi_flat = psi.flatten()
            psi_flat = psi_flat / np.linalg.norm(psi_flat) if np.linalg.norm(psi_flat) > 0 else psi_flat
            
            # 计算 Schmidt 分解
            n_total = len(psi_flat)
            dim_left = 2 ** site
            dim_right = n_total // dim_left
            
            if dim_right < 1:
                return 0.0
            
            psi_mat = psi_flat[:dim_left * dim_right].reshape(dim_left, dim_right)
            _, S, _ = np.linalg.svd(psi_mat, full_matrices=False)
            
            S = S[S > 1e-15]
            if len(S) == 0:
                return 0.0
            S = S / np.linalg.norm(S)
            
            entropy = -np.sum(S**2 * np.log(S**2 + 1e-30))
            return float(max(0.0, entropy))
        except Exception:
            return 0.0
    
    def entanglement_spectrum(self, p: int, n_qubits: int = 6
                                ) -> List[Tuple[int, float]]:
        """
        计算纠缠谱: S(l) vs l。
        
        分析纠缠熵随子系统大小的变化，
        与 Hodge 数进行对比。
        
        Args:
            p: 余维数
            n_qubits: 量子比特数
        
        Returns:
            [(site, entropy)] 列表
        """
        mps = self.encode_cohomology_to_mps(p, n_qubits)
        
        if len(mps) < 2:
            return []
        
        spectrum = []
        for site in range(1, len(mps)):
            S = self.compute_entanglement_entropy(mps, site)
            spectrum.append((site, S))
        
        return spectrum
    
    def hodge_number_from_entanglement(self, p: int) -> Dict:
        """
        从纠缠熵提取 Hodge 数信息。
        
        策略:
            1. 计算 S(l) 的渐近斜率
            2. 与 Hodge 数 h^{p,q} 对比
        
        Returns:
            分析结果
        """
        spectrum = self.entanglement_spectrum(p, n_qubits=6)
        
        if len(spectrum) < 2:
            return {'error': '纠缠谱不足'}
        
        sites = np.array([s for s, _ in spectrum], dtype=float)
        entropies = np.array([e for _, e in spectrum], dtype=float)
        
        # 线性拟合: S ~ alpha * l + beta
        if len(sites) > 1:
            coeffs = np.polyfit(sites, entropies, 1)
            alpha = coeffs[0]
        else:
            alpha = 0.0
        
        h_pp = self.variety.torus.hodge_number(p, p)
        
        return {
            'p': p,
            'h_pp': h_pp,
            'entanglement_slope': alpha,
            'max_entropy': float(np.max(entropies)),
            'spectrum': spectrum,
        }


def test_mps_cohomology():
    """MPS 上同调测试。"""
    print("=" * 60)
    print("MPS 上同调编码测试")
    print("=" * 60)
    
    # 测试 1: 椭圆曲线
    print("\n[测试 1] 椭圆曲线 E (n=1)")
    E1 = AbelianVariety.from_elliptic_curve(1j)
    bridge = CohomologyMPSBridge(E1, bond_dim=8)
    
    mps = bridge.encode_cohomology_to_mps(p=1, n_qubits=4)
    print(f"  MPS 张量数: {len(mps)}")
    for i, t in enumerate(mps):
        print(f"    张量 {i}: 形状 {t.shape}")
    
    # 纠缠谱
    spec = bridge.entanglement_spectrum(p=1, n_qubits=4)
    print(f"  纠缠谱:")
    for site, S in spec:
        print(f"    site={site}: S={S:.4f}")
    
    # Hodge 数提取
    result = bridge.hodge_number_from_entanglement(p=1)
    if 'error' not in result:
        print(f"  h^{{1,1}} = {result['h_pp']}")
        print(f"  纠缠斜率 = {result['entanglement_slope']:.4f}")
    
    # 测试 2: Abelian 曲面
    print("\n[测试 2] Abelian 曲面 (n=2)")
    A2 = AbelianVariety(dimension=2)
    bridge2 = CohomologyMPSBridge(A2, bond_dim=8)
    
    for p in [1, 2]:
        spec2 = bridge2.entanglement_spectrum(p=p, n_qubits=4)
        result2 = bridge2.hodge_number_from_entanglement(p=p)
        if 'error' not in result2:
            print(f"  p={p}: h^{{{p},{p}}}={result2['h_pp']}, "
                  f"斜率={result2['entanglement_slope']:.4f}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_mps_cohomology()
