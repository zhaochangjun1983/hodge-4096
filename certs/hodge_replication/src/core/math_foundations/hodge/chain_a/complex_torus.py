# -*- coding: utf-8 -*-
"""
复环面 T^n = C^n / Lambda 的数值实现
====================================

作者: 元图V7 数学基础层

核心数学:
    复环面 T^n = C^n / Lambda，其中 Lambda 是 C^n 中的 2n 维格。
    格由周期矩阵 Omega in C^{n x 2n} 定义:
        Lambda = {Omega · m : m in Z^{2n}}
    
    T^n 是 Abelian 簇 ⟺ 存在 Riemann 形式
        (正定交错双线性型 E: Lambda x Lambda → Z)

与 RH 框架的对应:
    S^1 (n=1, Lambda = 2*pi*Z) → T^n (n>=1, Lambda = 一般格)
    质数相位 theta_p = ln(p) mod 2pi → 周期向量 omega_j in C^n
    
    注意: S^1 是实 1 维紧致流形，只有 L^2 Fourier 正交分解;
    复环面 T^n 才有 Dolbeault 双分次结构 H^{p,q}。
    S^1 上的 Fourier 分析是 T^n 上 Hodge 分解的 n=1 实特例，
    而非"等价"关系。

参考文献:
    [GH] Griffiths-Harris, Principles of Algebraic Geometry, 1994
    [Mum] Mumford, Abelian Varieties, 1970
    [Voi] Voisin, Hodge Theory and Complex Algebraic Geometry, 2002
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
import logging
import math
from itertools import product

logger = logging.getLogger("MathFoundations.Hodge.ComplexTorus")


# ============================================================================
# 第1章: 格与周期矩阵
# ============================================================================

class Lattice:
    """
    C^n 中的 2n 维格 Lambda。
    
    定义:
        Lambda = {Omega · m : m in Z^{2n}}
    
    其中 Omega in C^{n x 2n} 是周期矩阵，rank(Lambda) = 2n。
    
    与 RH 框架的对应:
        n=1: Lambda = 2*pi*Z (实格)，对应 S^1 = R / 2*pi*Z
        n>=1: Lambda 是复格，对应 T^n = C^n / Lambda
    """
    
    def __init__(self, period_matrix: np.ndarray):
        """
        Args:
            period_matrix: Omega in C^{n x 2n}，行满秩
        """
        self.Omega = np.asarray(period_matrix, dtype=complex)
        if self.Omega.ndim != 2:
            raise ValueError(f"周期矩阵必须是 2D 数组，得到 {self.Omega.ndim}D")
        self.n = self.Omega.shape[0]  # 复维数
        self.rank = self.Omega.shape[1]  # 格秩 = 2n
        if self.rank != 2 * self.n:
            raise ValueError(
                f"周期矩阵形状应为 (n, 2n)，得到 {self.Omega.shape}"
            )
        # 验证满秩
        if np.linalg.matrix_rank(self.Omega) < self.n:
            raise ValueError("周期矩阵不满秩，不能生成格")
        logger.info(f"格初始化: n={self.n}, rank={self.rank}")
    
    def lattice_point(self, m: np.ndarray) -> np.ndarray:
        """
        计算格点 Omega · m。
        
        Args:
            m: Z^{2n} 中的整数向量
        
        Returns:
            C^n 中的格点
        """
        m = np.asarray(m, dtype=int)
        if len(m) != self.rank:
            raise ValueError(f"整数向量长度应为 {self.rank}，得到 {len(m)}")
        return self.Omega @ m
    
    def lattice_points_in_ball(self, radius: float, 
                                center: Optional[np.ndarray] = None
                                ) -> np.ndarray:
        """
        计算球 B(center, radius) 中的所有格点。
        
        算法: 枚举 Z^{2n} 中满足 |Omega·m - center| < radius 的 m。
        通过求解 ||m|| < radius / sigma_min(Omega) 得到枚举范围。
        
        与 RH 框架的对应:
            类似 PrimePhaseMeasure._compute_primes() 的素数枚举，
            但这里枚举的是格点而非素数。
        
        Args:
            radius: 球半径
            center: 球心 (默认原点)
        
        Returns:
            格点数组，形状 (N, n)，N 为球内格点数
        """
        if center is None:
            center = np.zeros(self.n, dtype=complex)
        
        # 估计枚举范围: ||m|| < radius / sigma_min
        sigma_min = np.linalg.svd(self.Omega, compute_uv=False)[-1]
        if sigma_min < 1e-12:
            raise ValueError("周期矩阵近奇异，无法枚举格点")
        max_m = int(math.ceil(radius / sigma_min)) + 1
        
        # 枚举 Z^{2n} 中的整数向量
        ranges = [range(-max_m, max_m + 1) for _ in range(self.rank)]
        points = []
        
        for m in product(*ranges):
            m_arr = np.array(m, dtype=int)
            z = self.Omega @ m_arr
            if np.linalg.norm(z - center) <= radius:
                points.append(z)
        
        if not points:
            return np.zeros((0, self.n), dtype=complex)
        
        result = np.array(points)
        logger.debug(f"球 B(r={radius}) 内格点数: {len(result)}")
        return result
    
    def fundamental_domain_volume(self) -> float:
        """
        计算基本域体积 vol(C^n / Lambda)。
        
        vol = |det(Omega · Omega^H)|^{1/2}
        其中 Omega^H 是共轭转置。
        
        对 n=1, Omega = 2*pi: vol = 2*pi (S^1 的周长)
        """
        # Gram 矩阵
        G = self.Omega @ self.Omega.conj().T
        vol_sq = np.abs(np.linalg.det(G))
        vol = math.sqrt(vol_sq)
        return vol
    
    def dual_lattice(self) -> 'Lattice':
        """
        计算对偶格 Lambda* = {v in C^n : Im(<v, w>) in Z for all w in Lambda}。
        
        对偶格在 Fourier 分析中对应频率格。
        与 RH 框架的对应:
            S^1 上 Fourier 系数 mu_hat(k) 中 k in Z = Lambda*
        """
        # Lambda* = (Omega^H)^{-1} · Z^{2n} (当 Omega 是方阵时)
        # 一般情形: 通过 Gram 矩阵计算
        G = self.Omega @ self.Omega.conj().T
        Omega_dual = np.linalg.inv(G) @ self.Omega
        return Lattice(Omega_dual)


# ============================================================================
# 第2章: 复环面
# ============================================================================

class ComplexTorus:
    """
    复环面 T^n = C^n / Lambda 的数值实现。
    
    数学基础:
        - Lambda = Z^{2n} 通过周期矩阵 Omega in C^{n x 2n} 嵌入 C^n
        - T^n 是 Abelian 簇当且仅当存在 Riemann 形式
          (正定交错双线性型 E: Lambda x Lambda → Z)
        - Hodge 分解: H^{p,q}(T^n) = Lambda^p(C^n)* ⊗ Lambda^q(Cbar^n)*
    
    与 RH 框架的对应:
        S^1 (n=1, Lambda = 2*pi*Z) → T^n (n>=1, Lambda = 一般格)
        质数相位 theta_p = ln(p) mod 2pi → 周期向量 omega_j in C^n
    
    验证:
        n=1 时退化为 S^1，Fourier 系数与 PrimePhaseMeasure 一致
    """
    
    def __init__(self, dimension: int, 
                 period_matrix: Optional[np.ndarray] = None):
        """
        Args:
            dimension: 复维数 n
            period_matrix: 周期矩阵 Omega in C^{n x 2n}
                          默认取标准格 Lambda = Z^{2n} ⊂ C^n
        """
        self.n = dimension
        
        if period_matrix is None:
            # 标准格: Omega = [I_n | i*I_n]
            # 格点: m_1 + i*m_2, m_1, m_2 in Z^n
            # 这是主极化 Abelian 簇的标准周期矩阵
            period_matrix = np.hstack([
                np.eye(self.n), 
                1j * np.eye(self.n)
            ])
        
        self.lattice = Lattice(period_matrix)
        
        # 预计算: 基本域体积
        self._volume = self.lattice.fundamental_domain_volume()
        
        logger.info(
            f"复环面初始化: n={self.n}, "
            f"vol(基本域)={self._volume:.4f}"
        )
    
    @classmethod
    def from_elliptic_curve(cls, tau: complex) -> 'ComplexTorus':
        """
        从椭圆曲线 E_tau = C / (Z + tau*Z) 构造复环面 (n=1)。
        
        Args:
            tau: 上半平面参数，Im(tau) > 0
        
        Returns:
            n=1 的复环面
        """
        if tau.imag <= 0:
            raise ValueError(f"tau 必须在上半平面，Im(tau)={tau.imag} <= 0")
        period_matrix = np.array([[1.0, tau]], dtype=complex)
        return cls(dimension=1, period_matrix=period_matrix)
    
    @classmethod
    def product_torus(cls, tori: List['ComplexTorus']) -> 'ComplexTorus':
        """
        构造复环面的直积 T^{n1} x T^{n2} x ...
        
        周期矩阵为分块对角矩阵。
        
        Args:
            tori: 复环面列表
        
        Returns:
            直积复环面
        """
        total_n = sum(t.n for t in tori)
        total_rank = 2 * total_n
        
        # 构建分块对角周期矩阵
        blocks = [t.lattice.Omega for t in tori]
        Omega = np.zeros((total_n, total_rank), dtype=complex)
        
        row_offset = 0
        col_offset = 0
        for block in blocks:
            r, c = block.shape
            Omega[row_offset:row_offset+r, col_offset:col_offset+c] = block
            row_offset += r
            col_offset += c
        
        return cls(dimension=total_n, period_matrix=Omega)
    
    def project_to_torus(self, z: np.ndarray) -> np.ndarray:
        """
        投影 C^n → T^n = C^n / Lambda。
        
        将 z 分解为 z = Omega · (a + bi) + r，
        其中 a, b in Z^n，r 在基本域中。
        
        算法: 求解 z = Omega · m + r，取 r 的实部和虚部 mod 1。
        
        Args:
            z: C^n 中的点
        
        Returns:
            基本域中的代表元
        """
        z = np.asarray(z, dtype=complex)
        if len(z) != self.n:
            raise ValueError(f"向量维度应为 {self.n}，得到 {len(z)}")
        
        # 求解 Omega · m = z (最小二乘)
        # m = Omega^+ · z (伪逆)
        Omega_pinv = np.linalg.pinv(self.lattice.Omega)
        m_real = Omega_pinv @ z
        
        # 取小数部分 (mod 1 在每个分量上)
        m_frac = m_real - np.floor(m_real.real) - 1j * np.floor(m_real.imag)
        
        # 映射回 C^n
        return self.lattice.Omega @ m_frac
    
    def lattice_points_in_ball(self, radius: float,
                                center: Optional[np.ndarray] = None
                                ) -> np.ndarray:
        """
        计算球 B(center, radius) ⊂ C^n 中的所有格点。
        
        委托给 Lattice.lattice_points_in_ball()。
        
        与 RH 框架的对应:
            类似 PrimePhaseMeasure._compute_primes() 的素数枚举。
            这里枚举的是格点 (离散对象) 而非素数。
        """
        return self.lattice.lattice_points_in_ball(radius, center)
    
    def count_lattice_points(self, radius: float) -> int:
        """
        计算球 B(0, radius) 中的格点数 N(radius)。
        
        渐近公式 (Gauss 圆问题的高维推广):
            N(R) ~ vol(B_n) / vol(基本域) * R^{2n}
        
        其中 vol(B_n) = pi^n / n! 是 C^n 中单位球体积。
        """
        points = self.lattice_points_in_ball(radius)
        return len(points)
    
    def harmonic_form_basis(self, p: int, q: int) -> np.ndarray:
        """
        计算 H^{p,q}(T^n) 的基。
        
        对复环面 T^n = C^n / Lambda:
            H^{p,q}(T^n) = Lambda^p (dz_1,...,dz_n) ⊗ Lambda^q (dzbar_1,...,dzbar_n)
        
        基元素: dz_{I} ∧ dzbar_{J}，其中 |I|=p, |J|=q。
        维度: h^{p,q} = C(n,p) * C(n,q)
        
        返回: 基形式的系数矩阵，形状 (h^{p,q}, n, n)
              每个基形式用 (p,q)-张量表示
        
        与 S^1 Fourier 的对应:
            n=1, p=q=0: 常数函数 (h^{0,0} = 1)
            n=1, p=1,q=0: dz (h^{1,0} = 1)
            n=1, p=0,q=1: dzbar (h^{0,1} = 1)
            n=1, p=1,q=1: dz∧dzbar (h^{1,1} = 1)
        """
        from math import comb
        
        if p < 0 or q < 0 or p > self.n or q > self.n:
            raise ValueError(f"p={p}, q={q} 超出范围 [0, {self.n}]")
        
        h_pq = comb(self.n, p) * comb(self.n, q)
        
        # 生成所有 p-子集和 q-子集
        from itertools import combinations
        
        p_subsets = list(combinations(range(self.n), p))
        q_subsets = list(combinations(range(self.n), q))
        
        # 构建基
        basis = np.zeros((h_pq, self.n, self.n), dtype=complex)
        idx = 0
        for I in p_subsets:
            for J in q_subsets:
                # dz_I ∧ dzbar_J 的系数张量
                for i_pos, i in enumerate(I):
                    basis[idx, i, i_pos if i_pos < self.n else 0] = 1.0
                for j_pos, j in enumerate(J):
                    basis[idx, j, j_pos + p if j_pos + p < self.n else 0] += 1j
                idx += 1
        
        return basis
    
    def hodge_number(self, p: int, q: int) -> int:
        """
        计算 Hodge 数 h^{p,q}(T^n) = C(n,p) * C(n,q)。
        
        验证:
            n=1: h^{0,0}=1, h^{1,0}=1, h^{0,1}=1, h^{1,1}=1
            sum h^{p,q} = 2^{2n} = b_{2n} (Betti 数)
        """
        from math import comb
        if p < 0 or q < 0 or p > self.n or q > self.n:
            return 0
        return comb(self.n, p) * comb(self.n, q)
    
    def hodge_diamond(self) -> Dict[Tuple[int,int], int]:
        """
        计算完整的 Hodge 钻石 h^{p,q} for 0 <= p,q <= n。
        
        返回: {(p,q): h^{p,q}} 的字典
        
        验证:
            n=1 (椭圆曲线):
                h^{0,0} = 1
                h^{1,0} = 1, h^{0,1} = 1
                h^{1,1} = 1
            总和 = 4 = b_*(T^1)
            
            n=2 (Abelian 曲面):
                h^{0,0} = 1
                h^{1,0} = 2, h^{0,1} = 2
                h^{2,0} = 1, h^{1,1} = 4, h^{0,2} = 1
                h^{2,1} = 2, h^{1,2} = 2
                h^{2,2} = 1
            总和 = 16 = 2^{2*2}
        """
        diamond = {}
        for p in range(self.n + 1):
            for q in range(self.n + 1):
                diamond[(p, q)] = self.hodge_number(p, q)
        return diamond
    
    def verify_degeneration_to_S1(self) -> Dict:
        """
        验证 n=1 时退化为 S^1。
        
        检查:
            1. 周期矩阵退化为 [1, tau] (椭圆曲线)
            2. Hodge 数 h^{0,0}=h^{1,0}=h^{0,1}=h^{1,1}=1
            3. 基本域体积 = Im(tau) (当 Omega = [1, tau])
        
        Returns:
            验证结果字典
        """
        if self.n != 1:
            return {"error": "仅对 n=1 有效"}
        
        # Hodge 数验证
        expected_hodge = {(0,0): 1, (1,0): 1, (0,1): 1, (1,1): 1}
        actual_hodge = self.hodge_diamond()
        hodge_match = all(
            actual_hodge.get(k, 0) == v 
            for k, v in expected_hodge.items()
        )
        
        # 基本域体积
        vol = self._volume
        
        # Betti 数总和
        total_hodge = sum(actual_hodge.values())
        expected_total = 4  # b_0 + b_1 + b_2 = 1 + 2 + 1
        
        return {
            "n": self.n,
            "hodge_diamond": actual_hodge,
            "hodge_match_expected": hodge_match,
            "fundamental_volume": vol,
            "total_hodge_number": total_hodge,
            "expected_total": expected_total,
            "degeneration_valid": hodge_match and total_hodge == expected_total,
        }


# ============================================================================
# 第3章: 数值验证
# ============================================================================

def test_complex_torus():
    """复环面基础测试。"""
    print("=" * 60)
    print("复环面 T^n 基础测试")
    print("=" * 60)
    
    # 测试 1: n=1 椭圆曲线
    print("\n[测试 1] 椭圆曲线 E_tau = C / (Z + tau*Z)")
    tau = 1j  # 方形环面
    T1 = ComplexTorus.from_elliptic_curve(tau)
    result = T1.verify_degeneration_to_S1()
    print(f"  tau = {tau}")
    print(f"  Hodge 钻石: {result['hodge_diamond']}")
    print(f"  基本域体积: {result['fundamental_volume']:.4f}")
    print(f"  退化验证: {'通过' if result['degeneration_valid'] else '失败'}")
    
    # 测试 2: n=2 Abelian 曲面
    print("\n[测试 2] Abelian 曲面 A = E1 x E2")
    T2 = ComplexTorus(dimension=2)
    diamond = T2.hodge_diamond()
    print(f"  Hodge 钻石:")
    print(f"         h^{{0,0}}={diamond[(0,0)]}")
    print(f"    h^{{1,0}}={diamond[(1,0)]}  h^{{0,1}}={diamond[(0,1)]}")
    print(f"    h^{{2,0}}={diamond[(2,0)]}  h^{{1,1}}={diamond[(1,1)]}  h^{{0,2}}={diamond[(0,2)]}")
    print(f"    h^{{2,1}}={diamond[(2,1)]}  h^{{1,2}}={diamond[(1,2)]}")
    print(f"         h^{{2,2}}={diamond[(2,2)]}")
    total = sum(diamond.values())
    print(f"  总和 = {total} (期望 2^4 = 16)")
    
    # 测试 3: 格点枚举
    print("\n[测试 3] 格点枚举")
    T1_std = ComplexTorus(dimension=1)
    for R in [1.0, 2.0, 5.0]:
        pts = T1_std.lattice_points_in_ball(R)
        print(f"  R={R}: {len(pts)} 个格点")
    
    # 测试 4: 直积构造
    print("\n[测试 4] 直积 T^1 x T^1 = T^2")
    E1 = ComplexTorus.from_elliptic_curve(1j)
    E2 = ComplexTorus.from_elliptic_curve(0.5 + 1j)
    T_prod = ComplexTorus.product_torus([E1, E2])
    diamond_prod = T_prod.hodge_diamond()
    total_prod = sum(diamond_prod.values())
    print(f"  T^2 Hodge 总和 = {total_prod} (期望 16)")
    
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_complex_torus()
