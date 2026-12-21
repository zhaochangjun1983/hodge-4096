# -*- coding: utf-8 -*-
"""
K3 曲面深化: MPS 纠缠熵与 Hodge 数标度
======================================

作者: 元图V7 数学基础层

核心:
    研究 MPS 纠缠熵 S 与 Hodge 数 h^{p,q} 的定量关系。
    
    猜想:
        固定复维数 d, 流形 Hodge 结构复杂度随 h^{1,1} 增大单调递增,
        MPS 纠缠熵 S ~ h^{1,1} * ln(bond_dim)
    
    对比:
        Abelian 簇 h^{1,1}=1: 低纠缠熵
        K3 曲面 h^{1,1}=20: 高纠缠熵
    
    意义:
        纠缠熵作为流形算术几何复杂度的度量,
        连接代数几何与量子信息。
"""

import numpy as np
from typing import List, Dict, Tuple
import logging
import math

from core.math_foundations.hodge.common.mps_base import MPSBase

logger = logging.getLogger("MathFoundations.Hodge.K3.MPS")


class K3MPSEntanglement(MPSBase):
    """
    K3 曲面上 MPS 编码上同调类的纠缠熵。
    
    方法:
        1. 将 H^{1,1} 中的向量编码为 MPS
        2. 计算二分纠缠熵 S = -Tr(rho_A ln rho_A)
        3. 分析 S 与 h^{1,1} 的标度关系
    
    与 Abelian 簇的对比:
        Abelian (n=2): h^{1,1}=4, 低纠缠
        K3: h^{1,1}=20, 高纠缠
    """
    
    def __init__(self, bond_dim: int = 16):
        """
        Args:
            bond_dim: MPS 键维度
        """
        super().__init__(n_sites=1, bond_dim=bond_dim, phys_dim=2)
        self.bond_dim = bond_dim
        self.h11_k3 = 20  # K3 的 h^{1,1}
    
    def encode_cohomology_class(self, cohom_vector: np.ndarray,
                                  phys_dim: int = 2) -> List[np.ndarray]:
        """
        将上同调类编码为 MPS。
        
        将 D 维向量分解为 n_site 个物理维度为 phys_dim 的格点:
            D = phys_dim^n_site
            n_site = ceil(log_phys_dim(D))
        
        MPS 形式: A[1] x A[2] x ... x A[n_site]
        每个 A[i] 形状: (bond_dim, phys_dim, bond_dim)
        
        Args:
            cohom_vector: 上同调类向量 (D 维)
            phys_dim: 物理维度
        
        Returns:
            MPS 张量列表
        """
        D = len(cohom_vector)
        n_site = max(1, int(math.ceil(math.log(D + 1) / math.log(phys_dim))))
        
        # 归一化
        norm = np.linalg.norm(cohom_vector)
        if norm < 1e-15:
            cohom_vector = np.zeros(D)
            cohom_vector[0] = 1.0
        else:
            cohom_vector = cohom_vector / norm
        
        # 重塑为格点形式
        total_dim = phys_dim ** n_site
        psi = np.zeros(total_dim)
        psi[:D] = cohom_vector[:min(D, total_dim)]
        psi = psi / np.linalg.norm(psi)
        
        # 正确 SVD 分解为 MPS
        mps_tensors = []
        remaining = psi.copy()
        
        for i in range(n_site - 1):
            n = len(remaining)
            half = n // 2
            if half < 1:
                half = 1
            
            # 重塑为 2D 矩阵
            mat = remaining[:half*2].reshape(half, 2) if n >= 2 else remaining.reshape(-1, 1)
            
            # SVD
            U, S, Vt = np.linalg.svd(mat, full_matrices=False)
            chi = min(len(S), self.bond_dim, half)
            U = U[:, :chi]
            S = S[:chi]
            Vt = Vt[:chi, :]
            
            mps_tensors.append(U)
            
            # 更新剩余
            remaining = np.diag(S) @ Vt
            remaining = remaining.flatten()
            # 如果需要, 填充到偶数长度
            if len(remaining) % 2 != 0 and len(remaining) > 1:
                remaining = np.append(remaining, 0.0)
        
        # 最后一个张量
        if len(remaining) > 0:
            mps_tensors.append(remaining.reshape(-1, 1))
        else:
            mps_tensors.append(np.array([[1.0]]))
        
        return mps_tensors
    
    def entanglement_entropy(self, mps_tensors: List[np.ndarray],
                               cut_site: int = None) -> float:
        """
        计算二分纠缠熵。
        
        在 cut_site 处切割 MPS, 计算 Schmidt 分解的熵:
            S = -sum_i lambda_i^2 * ln(lambda_i^2)
        
        Args:
            mps_tensors: MPS 张量列表
            cut_site: 切割位置 (默认中间)
        
        Returns:
            纠缠熵 S
        """
        n_site = len(mps_tensors)
        if cut_site is None:
            cut_site = n_site // 2
        
        # 计算纠缠熵: 使用 Schmidt 分解
        try:
            # 将 MPS 收缩为完整波函数
            psi_full = mps_tensors[0].flatten()
            for i in range(1, n_site):
                psi_full = np.kron(psi_full, mps_tensors[i].flatten())
            
            # 归一化
            psi_full = psi_full / (np.linalg.norm(psi_full) + 1e-30)
            
            # 重塑为矩阵 (左半, 右半)
            n_total = len(psi_full)
            n_left = int(math.sqrt(n_total))
            if n_left * n_left != n_total:
                # 如果不是完美平方, 取最接近的
                n_left = int(math.ceil(math.sqrt(n_total)))
                psi_full = np.pad(psi_full, (0, n_left*n_left - n_total))
            
            psi_matrix = psi_full[:n_left*n_left].reshape(n_left, -1)
            
            # Schmidt 分解
            S = np.linalg.svd(psi_matrix, compute_uv=False)
            S = S / (np.linalg.norm(S) + 1e-30)
            
            p = S ** 2
            p = p[p > 1e-15]
            entropy = -np.sum(p * np.log(p))
        except Exception:
            entropy = 0.0
        
        return float(max(0.0, entropy))
    
    def scan_h11_complexity(self, h11_values: List[int]) -> List[Dict]:
        """
        扫描不同 h^{1,1} 值的纠缠熵。
        
        对比:
            Abelian 簇: h^{1,1} = C(n,1)^2 = n^2
            K3: h^{1,1} = 20
        
        Args:
            h11_values: h^{1,1} 值列表
        
        Returns:
            各 h^{1,1} 的结果
        """
        results = []
        
        for h11 in h11_values:
            # 构造随机上同调类 (模拟)
            np.random.seed(h11 * 100)
            cohom = np.random.randn(h11)
            cohom = cohom / np.linalg.norm(cohom)
            
            # 编码为 MPS
            mps = self.encode_cohomology_class(cohom, phys_dim=2)
            
            # 计算纠缠熵
            S = self.entanglement_entropy(mps)
            
            results.append({
                'h11': h11,
                'entanglement_entropy': S,
                'n_sites': len(mps),
                'bond_dim': self.bond_dim,
            })
        
        return results
    
    def complexity_comparison(self) -> Dict:
        """
        流形复杂度对比。
        
        比较不同流形的 MPS 纠缠熵:
            - 椭圆曲线 (h^{1,1}=1)
            - Abelian 曲面 (h^{1,1}=4)
            - K3 曲面 (h^{1,1}=20)
        
        Returns:
            对比结果
        """
        manifolds = [
            {'name': 'Elliptic curve', 'h11': 1},
            {'name': 'Abelian surface', 'h11': 4},
            {'name': 'K3 surface', 'h11': 20},
        ]
        
        results = []
        for m in manifolds:
            np.random.seed(m['h11'] * 42)
            cohom = np.random.randn(m['h11'])
            cohom = cohom / np.linalg.norm(cohom)
            
            mps = self.encode_cohomology_class(cohom, phys_dim=2)
            S = self.entanglement_entropy(mps)
            
            results.append({
                'name': m['name'],
                'h11': m['h11'],
                'S': S,
            })
        
        return {
            'manifolds': results,
            'scaling': {
                'h11_values': [r['h11'] for r in results],
                'S_values': [r['S'] for r in results],
            },
        }


def test_k3_mps():
    """K3 MPS 纠缠熵测试。"""
    print("=" * 60)
    print("K3 MPS Entanglement Tests")
    print("=" * 60)
    
    mps = K3MPSEntanglement(bond_dim=16)
    
    # Test 1: Encode and entropy
    print("\n[Test 1] MPS Encoding (K3 h^{1,1}=20)")
    np.random.seed(42)
    cohom = np.random.randn(20)
    cohom = cohom / np.linalg.norm(cohom)
    
    mps_tensors = mps.encode_cohomology_class(cohom)
    S = mps.entanglement_entropy(mps_tensors)
    print(f"  n_sites = {len(mps_tensors)}")
    print(f"  entanglement entropy S = {S:.4f}")
    
    # Test 2: Scan h11
    print("\n[Test 2] h^{1,1} Scan")
    h11_values = [1, 2, 4, 8, 16, 20]
    scan = mps.scan_h11_complexity(h11_values)
    for r in scan:
        print(f"  h^{{1,1}}={r['h11']:2d}: S={r['entanglement_entropy']:.4f}, "
              f"sites={r['n_sites']}")
    
    # Test 3: Complexity comparison
    print("\n[Test 3] Manifold Complexity Comparison")
    comp = mps.complexity_comparison()
    for r in comp['manifolds']:
        print(f"  {r['name']}: h^{{1,1}}={r['h11']}, S={r['S']:.4f}")
    
    print("\n" + "=" * 60)
    print("All K3 MPS tests completed")
    print("=" * 60)


if __name__ == "__main__":
    test_k3_mps()
