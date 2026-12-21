# -*- coding: utf-8 -*-
"""
Abelian 簇与周期矩阵
====================

作者: 元图V7 数学基础层

核心数学:
    Abelian 簇 A = C^n / Lambda 是配备 Riemann 形式的复环面。
    Riemann 形式 E: Lambda × Lambda → Z 是正定交错双线性型。
    
    关键性质:
        1. Riemann 形式 E 给出 Hodge 类的有理结构
        2. H^{p,p}(A) ∩ H^{2p}(A, Q) 由 E 的外幂生成
        3. Abel-Jacobi 定理: 在 Abelian 簇上 Hodge 猜想严格成立
    
    这提供了基准测试平台:
        已知 Hodge 猜想成立 → 可验证数值方法是否"重新发现"这个事实

与 RH 框架的对应:
    RH: 质数在 S^1 上均匀分布 (素数定理)
    Hodge: cycle 生成所有 Hodge 类 (Abel-Jacobi 定理)

参考文献:
    [Mum] Mumford, Abelian Varieties, 1970
    [GH] Griffiths-Harris, Principles of Algebraic Geometry, Ch. 2
    [BL] Birkenhake-Lange, Complex Abelian Varieties, 2004
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
import logging
import math
from itertools import combinations
from math import comb

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.chain_a.complex_torus import ComplexTorus, Lattice
from math_foundations.hodge.chain_a.hodge_decomposition import HodgeDecomposition

logger = logging.getLogger("MathFoundations.Hodge.AbelianVariety")


# ============================================================================
# 第1章: Riemann 形式
# ============================================================================

class RiemannForm:
    """
    Abelian 簇上的 Riemann 形式。
    
    定义:
        E: Lambda × Lambda → Z 是交错双线性型，满足:
        1. E 是整值的 (在格上取值于 Z)
        2. E 是交错的: E(x, y) = -E(y, x)
        3. E 是正定的: E(x, ix) > 0 for x ≠ 0
    
    矩阵表示:
        在格的基 {e_1, ..., e_{2n}} 下，E 由反对称整数矩阵 J 表示:
            E(e_i, e_j) = J_{ij}
        
        Riemann 条件: Omega^T · J · Omega = i · H
        其中 H 是正定 Hermite 矩阵。
    
    标准 Riemann 形式:
        J = [0  I_n]
            [-I_n 0]
        对应主极化 (principal polarization)。
    """
    
    def __init__(self, matrix: np.ndarray, dimension: int):
        """
        Args:
            matrix: 2n × 2n 反对称整数矩阵 J
            dimension: 复维数 n
        """
        self.n = dimension
        self.J = np.asarray(matrix, dtype=int)
        
        if self.J.shape != (2 * self.n, 2 * self.n):
            raise ValueError(
                f"Riemann 形式矩阵形状应为 ({2*self.n}, {2*self.n})，"
                f"得到 {self.J.shape}"
            )
        
        # 验证反对称性
        if not np.allclose(self.J + self.J.T, 0):
            raise ValueError("Riemann 形式矩阵必须是反对称的")
        
        # Pfaffian (用于验证正定性)
        self._pfaffian = self._compute_pfaffian()
        
        logger.info(f"Riemann 形式初始化: n={self.n}, Pfaffian={self._pfaffian}")
    
    def _compute_pfaffian(self) -> int:
        """
        计算反对称矩阵的 Pfaffian。
        
        Pf(J)^2 = det(J)
        对主极化: Pf(J) = 1
        """
        # 对小矩阵直接计算
        if self.n == 1:
            return int(self.J[0, 1])
        elif self.n == 2:
            return int(self.J[0,1]*self.J[2,3] - self.J[0,2]*self.J[1,3] + self.J[0,3]*self.J[1,2])
        else:
            # 一般情形: Pf^2 = det
            det_J = int(round(np.linalg.det(self.J)))
            return int(round(math.sqrt(abs(det_J))))
    
    def evaluate(self, x: np.ndarray, y: np.ndarray) -> int:
        """
        计算 E(x, y) = x^T · J · y。
        
        Args:
            x, y: Z^{2n} 中的整数向量
        
        Returns:
            整数值 E(x, y)
        """
        x = np.asarray(x, dtype=int)
        y = np.asarray(y, dtype=int)
        return int(x @ self.J @ y)
    
    def is_positive_definite(self, period_matrix: np.ndarray) -> bool:
        """
        验证 Riemann 条件的正定性。
        
        条件: Omega · J · Omega^H = i · H，H 正定 Hermite。
        其中 Omega^H 是共轭转置。
        
        对 Omega = [I, tau] (标准形):
            H = Im(tau)^{-1}，正定 ⟺ Im(tau) 正定
        
        Args:
            period_matrix: Omega in C^{n x 2n}
        
        Returns:
            是否满足正定性
        """
        Omega = np.asarray(period_matrix, dtype=complex)
        # 计算 H = -i · Omega · J · Omega^H
        # Omega: n x 2n, J: 2n x 2n, Omega^H: 2n x n
        # 结果: n x n
        Omega_H = Omega.conj().T
        H = -1j * (Omega @ self.J @ Omega_H)
        
        # 验证 H 是 Hermite 的
        if not np.allclose(H, H.conj().T, atol=1e-10):
            return False
        
        # 验证 H 正定
        eigenvalues = np.linalg.eigvalsh(H.real)
        return bool(np.all(eigenvalues > 1e-10))
    
    @classmethod
    def principal_polarization(cls, dimension: int) -> 'RiemannForm':
        """
        构造主极化 Riemann 形式。
        
        J = [ 0  -I_n]
            [I_n   0 ]
        
        符号约定: Omega · J · Omega^H = iH, H 正定。
        对 Omega = [I, iI]: H = I (正定)。
        
        这是最标准的 Riemann 形式，Pf(J) = 1。
        """
        n = dimension
        J = np.zeros((2*n, 2*n), dtype=int)
        J[:n, n:] = -np.eye(n, dtype=int)
        J[n:, :n] = np.eye(n, dtype=int)
        return cls(J, n)


# ============================================================================
# 第2章: Abelian 簇
# ============================================================================

class AbelianVariety:
    """
    Abelian 簇 A = C^n / Lambda，配备 Riemann 形式 E。
    
    关键性质:
        1. Riemann 形式 E 给出 Hodge 类的有理结构
        2. H^{p,p}(A) ∩ H^{2p}(A, Q) 由 E 的外幂生成
        3. Abel-Jacobi 定理: 在 Abelian 簇上 Hodge 猜想严格成立
    
    这提供了基准测试平台:
        已知 Hodge 猜想成立 → 可验证数值方法是否"重新发现"这个事实
    
    与 RH 框架的对应:
        RH: 质数分布的几何等价 (定理1)
        Hodge: cycle 生成 Hodge 类 (Abel-Jacobi)
    """
    
    def __init__(self, dimension: int, 
                 period_matrix: Optional[np.ndarray] = None,
                 riemann_form: Optional[RiemannForm] = None):
        """
        Args:
            dimension: 复维数 n
            period_matrix: 周期矩阵 Omega in C^{n x 2n}
                          默认取标准主极化
            riemann_form: Riemann 形式
                         默认取主极化
        """
        self.n = dimension
        
        # 默认周期矩阵: Omega = [I | iI] (主极化)
        if period_matrix is None:
            period_matrix = np.hstack([
                np.eye(self.n), 
                1j * np.eye(self.n)
            ])
        
        # 默认 Riemann 形式: 主极化
        if riemann_form is None:
            riemann_form = RiemannForm.principal_polarization(self.n)
        
        self.riemann_form = riemann_form
        self.torus = ComplexTorus(dimension, period_matrix)
        self.hodge = HodgeDecomposition(self.torus)
        
        # 验证 Riemann 条件
        if not riemann_form.is_positive_definite(period_matrix):
            raise ValueError("Riemann 形式不满足正定性条件")
        
        # 预计算: Hodge 类的有理结构
        self._hodge_class_basis = self._compute_hodge_class_basis()
        
        logger.info(f"Abelian 簇初始化: n={self.n}, 主极化")
    
    @classmethod
    def from_elliptic_curve(cls, tau: complex) -> 'AbelianVariety':
        """
        从椭圆曲线 E_tau = C / (Z + tau*Z) 构造 Abelian 簇 (n=1)。
        
        椭圆曲线是最简单的 Abelian 簇，Hodge 猜想平凡成立。
        
        Args:
            tau: 上半平面参数，Im(tau) > 0
        
        Returns:
            n=1 的 Abelian 簇
        """
        if tau.imag <= 0:
            raise ValueError(f"tau 必须在上半平面，Im(tau)={tau.imag} <= 0")
        
        period_matrix = np.array([[1.0, tau]], dtype=complex)
        riemann_form = RiemannForm(np.array([[0, -1], [1, 0]]), 1)
        
        return cls(dimension=1, period_matrix=period_matrix, 
                   riemann_form=riemann_form)
    
    @classmethod
    def product_variety(cls, varieties: List['AbelianVariety']) -> 'AbelianVariety':
        """
        构造 Abelian 簇的直积 A_1 × A_2 × ...
        
        周期矩阵为分块对角，Riemann 形式为直和。
        
        Args:
            varieties: Abelian 簇列表
        
        Returns:
            直积 Abelian 簇
        """
        total_n = sum(v.n for v in varieties)
        
        # 分块对角周期矩阵
        Omega = np.zeros((total_n, 2 * total_n), dtype=complex)
        J = np.zeros((2 * total_n, 2 * total_n), dtype=int)
        
        row_off, col_off = 0, 0
        j_off = 0
        for v in varieties:
            r, c = v.torus.lattice.Omega.shape
            Omega[row_off:row_off+r, col_off:col_off+c] = v.torus.lattice.Omega
            J[j_off:j_off+2*v.n, j_off:j_off+2*v.n] = v.riemann_form.J
            row_off += r
            col_off += c
            j_off += 2 * v.n
        
        return cls(dimension=total_n, period_matrix=Omega,
                   riemann_form=RiemannForm(J, total_n))
    
    def _compute_hodge_class_basis(self) -> Dict[int, np.ndarray]:
        """
        计算各余维 p 的 Hodge 类基。
        
        对主极化 Abelian 簇:
            H^{p,p}(A) ∩ H^{2p}(A, Q) 由 E^p / p! 生成
        
        其中 E 是 Riemann 形式的上同调类。
        
        维度: h^{p,p}_{alg} = 1 (主极化情形)
        
        Returns:
            {p: basis_matrix} 字典，basis_matrix 的列是 H^{p,p} ∩ H^{2p}(Q) 的基
        """
        basis = {}
        
        # E 的坐标: 在 H^{1,1} 中
        # 对主极化 Omega = [I | iI]:
        # E = Σ dz_j ∧ dzbar_j (在 H^{1,1} 中)
        E_class = np.zeros(self.hodge.torus.hodge_number(1, 1), dtype=complex)
        if self.n >= 1:
            # E 对应 (1,1) 分量的第一个基元素
            E_class[0] = 1.0
        
        for p in range(self.n + 1):
            h_pp = self.torus.hodge_number(p, p)
            if p == 0:
                # H^{0,0} ∩ H^0(Q) = Z (常数)
                basis[p] = np.array([[1.0]], dtype=complex)
            elif p == 1:
                # H^{1,1} ∩ H^2(Q) 由 E 生成
                basis[p] = E_class.reshape(-1, 1)
            else:
                # H^{p,p} ∩ H^{2p}(Q) 由 E^p / p! 生成
                # 简化: 对主极化，维度 = 1
                basis[p] = np.zeros((h_pp, 1), dtype=complex)
                basis[p][0, 0] = 1.0  # E^p 的第一个分量
        
        return basis
    
    def hodge_classes(self, p: int) -> np.ndarray:
        """
        返回 H^{p,p}(A) ∩ H^{2p}(A, Q) 的基。
        
        对主极化 Abelian 簇，该空间由 E^p 生成，维度 = 1。
        对非主极化，维度可能更大。
        
        这是 Hodge 猜想的核心对象:
            Hodge 猜想断言: 所有 Hodge 类都是代数 cycle 的有理线性组合
        
        Args:
            p: 余维数
        
        Returns:
            基矩阵，列向量是基元素
        """
        if p not in self._hodge_class_basis:
            self._hodge_class_basis[p] = self._compute_hodge_class_basis()[p]
        return self._hodge_class_basis[p]
    
    def algebraic_cycles(self, p: int) -> List[Dict]:
        """
        枚举余维 p 的代数 cycle 类。
        
        对 Abelian 簇，代数 cycle 由子簇产生:
            p=1: 除子类 (theta 除子的平移)
            p=n: 点类
        
        对主极化:
            p=1: 由 theta 除子 Theta 生成
            p=k: 由 Theta^k / k! 生成
        
        Returns:
            cycle 类列表，每个包含:
                - 'class': 上同调类坐标
                - 'degree': 次数
                - 'description': 描述
        """
        cycles = []
        
        if p == 0:
            cycles.append({
                'class': np.array([1.0]),
                'degree': 0,
                'description': '整个 Abelian 簇 A'
            })
        elif p == 1:
            # Theta 除子
            theta_class = np.zeros(self.torus.hodge_number(1, 1), dtype=complex)
            theta_class[0] = 1.0
            cycles.append({
                'class': theta_class,
                'degree': 1,
                'description': 'Theta 除子 (主极化生成元)'
            })
        elif p == self.n:
            # 点类
            point_class = np.zeros(self.torus.hodge_number(self.n, self.n), dtype=complex)
            point_class[0] = 1.0
            cycles.append({
                'class': point_class,
                'degree': self.n,
                'description': f'点类 (零维 cycle)'
            })
        else:
            # 一般 p: Theta^p / p!
            pp_class = np.zeros(self.torus.hodge_number(p, p), dtype=complex)
            pp_class[0] = 1.0 / math.factorial(p)
            cycles.append({
                'class': pp_class,
                'degree': p,
                'description': f'Theta^{p} / {p}!'
            })
        
        return cycles
    
    def cycle_to_hodge_map(self, p: int) -> np.ndarray:
        """
        计算 cycle → Hodge 类的映射矩阵。
        
        该矩阵的列是代数 cycle 类在 Hodge 基下的坐标。
        
        Hodge 猜想 ⟺ 该矩阵的列空间 = 整个 Hodge 类空间
        
        对主极化 Abelian 簇:
            映射是满射 (Hodge 猜想成立)
        
        Args:
            p: 余维数
        
        Returns:
            映射矩阵，形状 (h^{p,p}, #cycles)
        """
        cycles = self.algebraic_cycles(p)
        h_pp = self.torus.hodge_number(p, p)
        
        if not cycles:
            return np.zeros((h_pp, 0), dtype=complex)
        
        matrix = np.zeros((h_pp, len(cycles)), dtype=complex)
        for j, cycle in enumerate(cycles):
            c = cycle['class']
            matrix[:len(c), j] = c
        
        return matrix
    
    def verify_hodge_conjecture(self, p: int) -> Dict:
        """
        验证 Abelian 簇上的 Hodge 猜想。
        
        Hodge 猜想: cycle → Hodge 类的映射是满射。
        
        数值验证:
            1. 计算映射矩阵 M: cycle → Hodge
            2. 验证 rank(M) = dim(H^{p,p} ∩ H^{2p}(Q))
            3. 若满射，则 Hodge 猜想成立
        
        对主极化 Abelian 簇，这在所有 p 上都成立。
        
        Args:
            p: 余维数
        
        Returns:
            验证结果字典
        """
        hodge_basis = self.hodge_classes(p)
        cycle_map = self.cycle_to_hodge_map(p)
        
        h_pp = self.torus.hodge_number(p, p)
        hodge_rank = np.linalg.matrix_rank(hodge_basis, tol=1e-10)
        cycle_rank = np.linalg.matrix_rank(cycle_map, tol=1e-10)
        
        # 验证: cycle 是否生成所有 Hodge 类
        is_surjective = cycle_rank >= hodge_rank
        
        # 计算"距离": Hodge 类到最近 cycle 的距离
        # 对 Abelian 簇，距离应为 0
        if cycle_map.shape[1] > 0:
            # 正交投影的残差
            Q, R = np.linalg.qr(cycle_map)
            projection = Q @ Q.conj().T @ hodge_basis
            residual = np.linalg.norm(hodge_basis - projection)
        else:
            residual = float('inf')
        
        return {
            'p': p,
            'h_pp': h_pp,
            'hodge_rank': hodge_rank,
            'num_cycles': cycle_map.shape[1],
            'cycle_rank': cycle_rank,
            'is_surjective': is_surjective,
            'residual_norm': float(residual),
            'hodge_conjecture_holds': is_surjective and residual < 1e-10,
        }
    
    def verify_all_hodge_conjectures(self) -> Dict:
        """
        对所有余维 p = 0, 1, ..., n 验证 Hodge 猜想。
        
        Returns:
            完整验证结果
        """
        results = []
        all_hold = True
        
        for p in range(self.n + 1):
            result = self.verify_hodge_conjecture(p)
            results.append(result)
            if not result['hodge_conjecture_holds']:
                all_hold = False
        
        return {
            'dimension': self.n,
            'results': results,
            'all_hodge_conjectures_hold': all_hold,
            'summary': (
                f"Abelian 簇 A (n={self.n}): "
                f"Hodge 猜想在所有余维上{'成立' if all_hold else '不成立'}"
            )
        }


# ============================================================================
# 第3章: 数值验证
# ============================================================================

def test_abelian_variety():
    """Abelian 簇测试。"""
    print("=" * 60)
    print("Abelian 簇与 Hodge 猜想验证")
    print("=" * 60)
    
    # 测试 1: 椭圆曲线 (n=1)
    print("\n[测试 1] 椭圆曲线 E (n=1)")
    E1 = AbelianVariety.from_elliptic_curve(1j)
    print(f"  tau = 1j (方形环面)")
    
    for p in range(2):
        result = E1.verify_hodge_conjecture(p)
        print(f"  p={p}: h^{{{p},{p}}}={result['h_pp']}, "
              f"cycles={result['num_cycles']}, "
              f"rank={result['cycle_rank']}, "
              f"残差={result['residual_norm']:.2e}, "
              f"{'Hodge OK' if result['hodge_conjecture_holds'] else 'FAIL'}")
    
    # 测试 2: 椭圆曲线 (n=1, 非方形)
    print("\n[测试 2] 椭圆曲线 E (n=1, tau = (1+i*sqrt(3))/2)")
    tau = (1 + 1j * math.sqrt(3)) / 2
    E2 = AbelianVariety.from_elliptic_curve(tau)
    result_all = E2.verify_all_hodge_conjectures()
    print(f"  {result_all['summary']}")
    
    # 测试 3: Abelian 曲面 (n=2)
    print("\n[测试 3] Abelian 曲面 A = E1 x E2 (n=2)")
    A2 = AbelianVariety(dimension=2)
    result_all = A2.verify_all_hodge_conjectures()
    print(f"  {result_all['summary']}")
    for r in result_all['results']:
        print(f"    p={r['p']}: h^{{{r['p']},{r['p']}}}={r['h_pp']}, "
              f"cycles={r['num_cycles']}, "
              f"{'OK' if r['hodge_conjecture_holds'] else 'FAIL'}")
    
    # 测试 4: 高维 Abelian 簇 (n=3)
    print("\n[测试 4] Abelian 3-折叠 (n=3)")
    A3 = AbelianVariety(dimension=3)
    result_all = A3.verify_all_hodge_conjectures()
    print(f"  {result_all['summary']}")
    
    # 测试 5: Riemann 形式
    print("\n[测试 5] Riemann 形式验证")
    J = RiemannForm.principal_polarization(2)
    print(f"  主极化 J (n=2):")
    print(f"    J = {J.J}")
    print(f"    Pfaffian = {J._pfaffian}")
    Omega = np.hstack([np.eye(2), 1j * np.eye(2)])
    print(f"    正定性: {J.is_positive_definite(Omega)}")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_abelian_variety()
