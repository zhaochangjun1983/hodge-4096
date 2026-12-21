# -*- coding: utf-8 -*-
"""
复环面上的 Hodge 分解计算
=========================

作者: 元图V7 数学基础层

核心数学:
    复环面 T^n = C^n / Lambda 上的 Hodge 分解:
        H^k(T^n, C) = ⊕_{p+q=k} H^{p,q}(T^n)
    
    其中 H^{p,q}(T^n) 由调和形式 dz_I ∧ dzbar_J 张成，
    |I|=p, |J|=q, I,J ⊂ {1,...,n}。
    
    注意（修正1）: 这不是 S^1 Fourier 分解的"等价"，
    而是 S^1 一维 Fourier 分析在复多变量、带全纯/反全纯
    分次结构下的直接高维推广。
    
    S^1: L^2(S^1) = span{e^{ikθ}}, k ∈ Z（单指标，无 p,q 双分次）
    T^n: Ω^k(T^n) = ⊕_{p+q=k} Ω^{p,q}（多指标 + p,q 双分次）

与 RH 框架的对应:
    RH: fourier_coefficients() 计算 S^1 上的 Fourier 系数
    Hodge: decompose_form() 计算 T^n 上的 Hodge 分量投影
    
    RH: 单指标 k ∈ Z
    Hodge: 多指标 (I,J) + 双分次 (p,q)

参考文献:
    [GH] Griffiths-Harris, Principles of Algebraic Geometry, Ch. 0-1
    [Voi] Voisin, Hodge Theory and Complex Algebraic Geometry, Ch. 1
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import logging
import math
from itertools import combinations
from math import comb, factorial

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.complex_torus import ComplexTorus

logger = logging.getLogger("MathFoundations.Hodge.Decomposition")


# ============================================================================
# 第1章: (p,q)-形式空间
# ============================================================================

@dataclass
class HarmonicForm:
    """
    复环面上的调和 (p,q)-形式。
    
    数学表示:
        ω = Σ_{|I|=p, |J|=q} c_{IJ} dz_I ∧ dzbar_J
    
    其中 dz_I = dz_{i1} ∧ ... ∧ dz_{ip}，
         dzbar_J = dzbar_{j1} ∧ ... ∧ dzbar_{jq}。
    """
    p: int  # 全纯次数
    q: int  # 反全纯次数
    n: int  # 复维数
    coefficients: np.ndarray  # 系数张量，形状 (C(n,p), C(n,q))
    
    @property
    def degree(self) -> int:
        """总次数 k = p + q。"""
        return self.p + self.q
    
    @property
    def dim_pq(self) -> int:
        """h^{p,q} = C(n,p) * C(n,q)。"""
        return comb(self.n, self.p) * comb(self.n, self.q)
    
    def norm_squared(self) -> float:
        """
        计算 ||ω||^2 = ∫ ω ∧ *ωbar。
        
        对复环面，这等价于系数的 Frobenius 范数平方。
        """
        return float(np.sum(np.abs(self.coefficients) ** 2))
    
    def wedge_product(self, other: 'HarmonicForm') -> 'HarmonicForm':
        """
        计算 ω ∧ η，其中 η 是 (p',q')-形式。
        
        结果: (p+p', q+q')-形式。
        注意: 若 p+p' > n 或 q+q' > n，结果为零。
        """
        if self.n != other.n:
            raise ValueError("形式必须在同一复环面上")
        
        new_p = self.p + other.p
        new_q = self.q + other.q
        
        if new_p > self.n or new_q > self.n:
            # 返回零形式
            return HarmonicForm(
                p=new_p, q=new_q, n=self.n,
                coefficients=np.zeros((1, 1))
            )
        
        # 外积通过系数的 Kronecker 积计算（简化版）
        # 完整实现需要处理反对称化
        new_coeff_shape = (comb(self.n, new_p), comb(self.n, new_q))
        result = np.zeros(new_coeff_shape, dtype=complex)
        
        # 简化: 对一维情形直接计算
        if self.n == 1 and new_p <= 1 and new_q <= 1:
            result[0, 0] = self.coefficients[0, 0] * other.coefficients[0, 0]
        
        return HarmonicForm(p=new_p, q=new_q, n=self.n, coefficients=result)


class HodgeDecomposition:
    """
    复环面 T^n 上的 Hodge 分解。
    
    核心功能:
        1. 计算 Hodge 数 h^{p,q}
        2. 将 k-形式分解为 (p,q) 分量
        3. 计算 Hodge * 算子
        4. 计算 Laplacian 特征值
    
    H^k(T^n, C) = ⊕_{p+q=k} H^{p,q}(T^n)
    
    与 S^1 Fourier 的推广关系:
        S^1 (n=1): L^2 分解只有 k=0,1，无 p,q 双分次
        T^n (n>=1): Dolbeault 分解给出 p,q 双分次
    """
    
    def __init__(self, torus: ComplexTorus):
        self.torus = torus
        self.n = torus.n
        
        # 预计算: 各 (p,q) 子集索引
        self._p_subsets = {}
        self._q_subsets = {}
        for p in range(self.n + 1):
            self._p_subsets[p] = list(combinations(range(self.n), p))
        for q in range(self.n + 1):
            self._q_subsets[q] = list(combinations(range(self.n), q))
        
        logger.info(f"Hodge 分解初始化: n={self.n}")
    
    def hodge_numbers(self, k: int) -> Dict[Tuple[int,int], int]:
        """
        计算 H^k 中各 (p,q) 分量的 Hodge 数。
        
        h^{p,q}(T^n) = C(n,p) * C(n,q) 对 p+q=k
        
        验证 (n=1):
            k=0: h^{0,0} = 1
            k=1: h^{1,0} = 1, h^{0,1} = 1
            k=2: h^{1,1} = 1
        
        验证 (n=2):
            k=0: h^{0,0} = 1
            k=1: h^{1,0} = 2, h^{0,1} = 2
            k=2: h^{2,0} = 1, h^{1,1} = 4, h^{0,2} = 1
            k=3: h^{2,1} = 2, h^{1,2} = 2
            k=4: h^{2,2} = 1
        """
        result = {}
        for p in range(max(0, k - self.n), min(k, self.n) + 1):
            q = k - p
            if 0 <= q <= self.n:
                result[(p, q)] = self.torus.hodge_number(p, q)
        return result
    
    def betti_number(self, k: int) -> int:
        """
        计算第 k 个 Betti 数 b_k = Σ_{p+q=k} h^{p,q}。
        
        对 T^n: b_k = C(2n, k)
        """
        return sum(self.hodge_numbers(k).values())
    
    def total_betti(self) -> int:
        """
        总 Betti 数 Σ b_k = 2^{2n}。
        
        验证:
            n=1: 1 + 2 + 1 = 4 = 2^2
            n=2: 1 + 4 + 6 + 4 + 1 = 16 = 2^4
        """
        return sum(self.betti_number(k) for k in range(2 * self.n + 1))
    
    def decompose_form(self, coefficients: np.ndarray, k: int
                        ) -> Dict[Tuple[int,int], np.ndarray]:
        """
        将 k-形式分解为 (p,q) 分量。
        
        输入: k-形式的系数向量（在 de Rham 基下）
        输出: {(p,q): 投影系数} 的字典
        
        对复环面，de Rham 基与 Dolbeault 基的关系是线性的，
        分解通过投影矩阵实现。
        
        与 RH 框架的对应:
            RH: fourier_coefficients() 将测度分解为 Fourier 分量
            Hodge: decompose_form() 将形式分解为 Hodge 分量
        """
        decomposition = {}
        
        for p in range(max(0, k - self.n), min(k, self.n) + 1):
            q = k - p
            if 0 <= q <= self.n:
                h_pq = self.torus.hodge_number(p, q)
                # 投影到 (p,q) 分量
                # 对复环面，这是简单的子空间投影
                proj = np.zeros(h_pq, dtype=complex)
                
                # 从输入中提取对应分量
                if len(coefficients) >= h_pq:
                    offset = sum(
                        self.torus.hodge_number(pp, k - pp)
                        for pp in range(max(0, k - self.n), p)
                        if 0 <= k - pp <= self.n
                    )
                    end = min(offset + h_pq, len(coefficients))
                    proj[:end-offset] = coefficients[offset:end]
                
                decomposition[(p, q)] = proj
        
        return decomposition
    
    def hodge_star_matrix(self, p: int, q: int) -> np.ndarray:
        """
        计算 Hodge * 算子在 H^{p,q} 上的矩阵表示。
        
        *: Ω^{p,q}(T^n) → Ω^{n-q, n-p}(T^n)
        
        对复环面，* 的作用:
            *(dz_I ∧ dzbar_J) = (-1)^{...} dz_{I^c} ∧ dzbar_{J^c}
        
        其中 I^c = {1,...,n} \\ I 是补集。
        
        性质:
            ** = (-1)^{k} 在 k-形式上，k = p+q
            <α, β> = ∫ α ∧ *βbar
        """
        h_pq = comb(self.n, p) * comb(self.n, q)
        h_target = comb(self.n, self.n-q) * comb(self.n, self.n-p)
        
        # * 矩阵: h_pq × h_target
        star = np.zeros((h_pq, h_target), dtype=complex)
        
        p_subsets = self._p_subsets[p]
        q_subsets = self._q_subsets[q]
        pc_subsets = self._p_subsets[self.n - q]  # 注意: n-q, n-p
        qc_subsets = self._q_subsets[self.n - p]
        
        for i, I in enumerate(p_subsets):
            for j, J in enumerate(q_subsets):
                # 补集
                Ic = tuple(sorted(set(range(self.n)) - set(I)))
                Jc = tuple(sorted(set(range(self.n)) - set(J)))
                
                # 符号: 由排列 (I, I^c) 和 (J, J^c) 的逆序数决定
                sign = self._wedge_sign(I, Ic) * self._wedge_sign(J, Jc)
                
                # 找到目标索引
                if Ic in pc_subsets and Jc in qc_subsets:
                    ii = pc_subsets.index(Ic)
                    jj = qc_subsets.index(Jc)
                    target_idx = ii * comb(self.n, self.n - p) + jj
                    source_idx = i * comb(self.n, q) + j
                    if target_idx < h_target:
                        star[source_idx, target_idx] = sign
        
        return star
    
    def _wedge_sign(self, I: tuple, Ic: tuple) -> int:
        """
        计算 dz_I ∧ dz_{I^c} = sign * dz_1 ∧ ... ∧ dz_n 中的符号。
        """
        # 计算排列 (I, Ic) → (0,1,...,n-1) 的逆序数
        perm = list(I) + list(Ic)
        inversions = 0
        for i in range(len(perm)):
            for j in range(i + 1, len(perm)):
                if perm[i] > perm[j]:
                    inversions += 1
        return (-1) ** inversions
    
    def laplacian_eigenvalue(self, multi_index: np.ndarray) -> float:
        """
        计算 Laplace-Dolbeault 算子 Δ_bar 的特征值。
        
        对复环面 T^n = C^n / Lambda:
            Δ_bar e^{i<k,z>} = |k|^{2} e^{i<k,z>}
        
        其中 k 是频率向量，由 multi_index 通过格的对偶确定。
        
        与 RH 框架的对应:
            RH: J_psi(k) 的谱峰在零点位置 gamma_n
            Hodge: Laplacian 特征值在 Hodge 子空间上
        
        Args:
            multi_index: Z^{2n} 中的多指标
        
        Returns:
            Laplacian 特征值 (非负实数)
        """
        multi_index = np.asarray(multi_index, dtype=float)
        
        # 频率向量: 通过格的对偶映射
        # 对标准格 Omega = [I | iI]: 特征值 = |m|^2
        # 一般格: 通过 Gram 矩阵的逆计算
        Omega = self.torus.lattice.Omega  # n x 2n
        G = Omega @ Omega.conj().T  # n x n (Gram 矩阵)
        
        try:
            G_inv = np.linalg.inv(G)
            # 频率向量在 C^n 中: k = Omega · m
            k_vec = Omega @ multi_index
            # 特征值 = k^H · G^{-1} · k
            eigenvalue = float(np.real(k_vec.conj() @ G_inv @ k_vec))
        except np.linalg.LinAlgError:
            eigenvalue = float(np.sum(np.abs(multi_index) ** 2))
        
        return max(0.0, eigenvalue)
    
    def laplacian_spectrum(self, max_freq: int) -> List[Tuple[float, int, Tuple[int,int]]]:
        """
        计算 Laplacian 的低频谱。
        
        返回: [(特征值, 重数, (p,q))] 的列表，按特征值排序。
        
        物理图像:
            低频特征值对应"大尺度"调和模式
            高频特征值对应"小尺度"振荡
        
        与 RH 框架的对应:
            RH: J_psi(k) 的谱结构反映零点分布
            Hodge: Laplacian 谱反映 Hodge 数的分布
        """
        spectrum = []
        
        # 枚举所有频率
        from itertools import product as iprod
        
        freq_range = range(-max_freq, max_freq + 1)
        for m in iprod(freq_range, repeat=min(2 * self.n, 4)):  # 限制计算量
            m_arr = np.array(m, dtype=float)
            if len(m_arr) < 2 * self.n:
                m_arr = np.pad(m_arr, (0, 2 * self.n - len(m_arr)))
            
            eigenvalue = self.laplacian_eigenvalue(m_arr)
            
            # 确定所属 (p,q) 子空间
            # 简化: 对零特征值，属于所有 (0,0)
            if eigenvalue < 1e-10:
                pq = (0, 0)
            else:
                # 根据频率模式确定 (p,q)
                pq = self._freq_to_pq(m_arr)
            
            spectrum.append((eigenvalue, 1, pq))
        
        # 合并重简并
        spectrum.sort(key=lambda x: x[0])
        return spectrum
    
    def _freq_to_pq(self, freq: np.ndarray) -> Tuple[int, int]:
        """
        将频率向量映射到 (p,q) 子空间。
        
        对复环面，频率的实部对应全 holomorphic 方向，
        虚部对应 anti-holomorphic 方向。
        """
        if len(freq) >= 2 * self.n:
            p = int(np.sum(np.abs(freq[:self.n]) > 0.5))
            q = int(np.sum(np.abs(freq[self.n:]) > 0.5))
        else:
            p = min(int(np.sum(np.abs(freq) > 0.5)), self.n)
            q = 0
        
        return (min(p, self.n), min(q, self.n))
    
    def verify_hodge_symmetry(self) -> Dict:
        """
        验证 Hodge 对称性: h^{p,q} = h^{q,p}。
        
        这是 Hodge 理论的基本性质。
        """
        diamond = self.torus.hodge_diamond()
        violations = []
        
        for (p, q), h_pq in diamond.items():
            h_qp = diamond.get((q, p), 0)
            if h_pq != h_qp:
                violations.append(((p, q), h_pq, (q, p), h_qp))
        
        return {
            "n": self.n,
            "hodge_diamond": diamond,
            "symmetry_satisfied": len(violations) == 0,
            "violations": violations,
        }
    
    def verify_hodge_decomposition(self) -> Dict:
        """
        验证 Hodge 分解: b_k = Σ_{p+q=k} h^{p,q}。
        
        对 T^n: b_k = C(2n, k)。
        """
        results = []
        for k in range(2 * self.n + 1):
            hodge_nums = self.hodge_numbers(k)
            sum_h = sum(hodge_nums.values())
            expected_bk = comb(2 * self.n, k)
            results.append({
                "k": k,
                "hodge_numbers": hodge_nums,
                "sum_h": sum_h,
                "betti_k": expected_bk,
                "match": sum_h == expected_bk,
            })
        
        all_match = all(r["match"] for r in results)
        return {
            "n": self.n,
            "decomposition_results": results,
            "all_match": all_match,
            "total_betti": self.total_betti(),
            "expected_total": 2 ** (2 * self.n),
        }


# ============================================================================
# 第2章: 数值验证
# ============================================================================

def test_hodge_decomposition():
    """Hodge 分解测试。"""
    print("=" * 60)
    print("Hodge 分解测试")
    print("=" * 60)
    
    # 测试 1: n=1 椭圆曲线
    print("\n[测试 1] 椭圆曲线 E (n=1)")
    T1 = ComplexTorus.from_elliptic_curve(1j)
    HD1 = HodgeDecomposition(T1)
    
    result = HD1.verify_hodge_decomposition()
    print(f"  Hodge 分解验证:")
    for r in result["decomposition_results"]:
        print(f"    k={r['k']}: h = {r['hodge_numbers']}, "
              f"sum = {r['sum_h']}, b_k = {r['betti_k']}, "
              f"{'OK' if r['match'] else 'FAIL'}")
    print(f"  总 Betti 数: {result['total_betti']} (期望 {result['expected_total']})")
    
    sym = HD1.verify_hodge_symmetry()
    print(f"  Hodge 对称性: {'通过' if sym['symmetry_satisfied'] else '失败'}")
    
    # 测试 2: n=2 Abelian 曲面
    print("\n[测试 2] Abelian 曲面 (n=2)")
    T2 = ComplexTorus(dimension=2)
    HD2 = HodgeDecomposition(T2)
    
    result2 = HD2.verify_hodge_decomposition()
    print(f"  Hodge 分解验证:")
    for r in result2["decomposition_results"]:
        print(f"    k={r['k']}: sum = {r['sum_h']}, b_k = {r['betti_k']}, "
              f"{'OK' if r['match'] else 'FAIL'}")
    print(f"  总 Betti 数: {result2['total_betti']} (期望 {result2['expected_total']})")
    
    # 测试 3: Laplacian 谱
    print("\n[测试 3] Laplacian 谱 (n=1)")
    spec = HD1.laplacian_spectrum(max_freq=2)
    print(f"  低频谱 (前 10 个):")
    for ev, mult, pq in spec[:10]:
        print(f"    lambda = {ev:.4f}, 重数 = {mult}, (p,q) = {pq}")
    
    # 测试 4: Hodge * 算子 (n=1)
    print("\n[测试 4] Hodge * 算子 (n=1)")
    star_00 = HD1.hodge_star_matrix(0, 0)
    print(f"  *: H^{{0,0}} → H^{{1,1}} 矩阵形状: {star_00.shape}")
    star_10 = HD1.hodge_star_matrix(1, 0)
    print(f"  *: H^{{1,0}} → H^{{0,1}} 矩阵形状: {star_10.shape}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_hodge_decomposition()
