# -*- coding: utf-8 -*-
"""
CY3 对称破缺相变引擎
=====================

对标 CY4 Exp11, 构建 CY3 参数化微扰族:
    X_epsilon: x_0^5 + ... + x_4^5 + epsilon * g(x) = 0  in P^4

拓扑常量 (所有光滑五次三fold 共享):
    b_3 = 204, chi = -200
    h^{1,1} = 1, h^{1,2} = h^{2,1} = 101
    Weil weight = 3 (H^3), |alpha| = p^{3/2}

核心方法:
    1. 3+2 拆分卷积点计数: O(q^3) 复杂度
    2. 归一化迹 R(p) = T_1/p^{3/2} 跨素数扫描
    3. 相变签名: Fermat vs 一般型 R(p) 行为对比
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from itertools import product as iter_product
import logging
import time

logger = logging.getLogger("MathFoundations.Hodge.CY3.SymmetryBreaking")


# ============================================================================
# 通用五次三fold (CY3)
# ============================================================================

def _monomial_index_cy3() -> List[Tuple[int, ...]]:
    """生成 (e0,...,e4) 满足 sum(ei)=5 的所有元组."""
    return [t for t in iter_product(range(5), repeat=5) if sum(t) == 5]


class GeneralQuinticCY3:
    """通用五次三fold: f(x_0,...,x_4) = 0 in P^4(F_q).

    多项式由系数字典表示: {(e0,...,e4): coeff}, sum(ei)=5.
    """

    # 拓扑常量 (光滑五次三fold 共享)
    B3_PRIM = 204
    BETTI_3 = 204
    EULER_CHAR = -200
    H11 = 1
    H12 = 101

    def __init__(self, coeffs: Dict[Tuple[int, ...], complex],
                 label: str = ""):
        """
        Args:
            coeffs: 单项式系数 {(e0,...,e4): c}, 仅存储非零项.
            label: 描述标签.
        """
        self.coeffs = {k: v for k, v in coeffs.items() if abs(v) > 1e-15}
        self.label = label
        self._cache = {}  # q -> N_proj

    def _is_fermat(self) -> bool:
        """检查是否为纯 Fermat 型 (仅对角项 x_i^5)."""
        fermat_monos = {tuple(5 if j == i else 0 for j in range(5))
                        for i in range(5)}
        return set(self.coeffs.keys()) == fermat_monos

    def point_count_affine_fp(self, p: int) -> int:
        """仿射点计数 #{x in F_p^5 : f(x)=0}.

        Fermat 型: 3+2 拆分卷积 O(p^3).
        通用型: 向量化全空间枚举 O(p^5).
        """
        q = p
        if self._is_fermat():
            return self._point_count_fermat_split(q)
        return self._point_count_vectorized(q)

    def _point_count_fermat_split(self, q: int) -> int:
        """Fermat 专用: 3+2 拆分卷积 O(q^3)."""
        # 5 次幂分布
        power_dist = np.zeros(q, dtype=np.int64)
        for x in range(q):
            power_dist[pow(x, 5, q)] += 1

        # triple[s] = #{(x0,x1,x2): x0^5+x1^5+x2^5 = s}
        pair = np.zeros(q, dtype=np.int64)
        for a in range(q):
            if power_dist[a] == 0:
                continue
            for b in range(q):
                if power_dist[b] == 0:
                    continue
                pair[(a + b) % q] += power_dist[a] * power_dist[b]

        triple = np.zeros(q, dtype=np.int64)
        for s in range(q):
            if pair[s] == 0:
                continue
            for c in range(q):
                if power_dist[c] == 0:
                    continue
                triple[(s + c) % q] += pair[s] * power_dist[c]

        # 2 变量部分: pair2[s] = #{(x3,x4): x3^5+x4^5 = s}
        pair2 = pair  # 与 pair 相同

        # 5 变量: total = sum_s triple[s] * pair2[(-s) % q]
        total = 0
        for s in range(q):
            total += int(triple[s]) * int(pair2[(-s) % q])
        return int(total)

    def _point_count_vectorized(self, q: int) -> int:
        """通用型: 向量化全空间枚举 O(p^5).

        内存: q^5 * 8 bytes. p=11: ~1.3MB, p=31: ~27MB.
        """
        # 预计算幂表
        pw = {}
        for mono in self.coeffs:
            for j, e in enumerate(mono):
                if e > 0 and (j, e) not in pw:
                    pw[(j, e)] = np.array([pow(x, e, q) for x in range(q)],
                                          dtype=np.int64)

        # 生成全空间 (q^5, 5)
        ranges = [np.arange(q, dtype=np.int32)] * 5
        grid = np.meshgrid(*ranges, indexing='ij')
        pts = np.stack([g.ravel() for g in grid], axis=1)  # (q^5, 5)

        # 向量化求值
        f_vals = np.zeros(len(pts), dtype=np.int64)
        for mono, coeff in self.coeffs.items():
            c = int(coeff.real) % q
            if c == 0:
                continue
            term = np.full(len(pts), c, dtype=np.int64)
            for j in range(5):
                if mono[j] > 0:
                    term = (term * pw[(j, mono[j])][pts[:, j]]) % q
            f_vals = (f_vals + term) % q

        return int(np.sum(f_vals == 0))

    def point_count_projective_fp(self, p: int) -> int:
        """射影点计数 #X(F_p) = (N_aff - 1) / (p - 1)."""
        if p in self._cache:
            return self._cache[p]

        n_aff = self.point_count_affine_fp(p)
        n_proj = (n_aff - 1) // (p - 1)
        self._cache[p] = n_proj
        return int(n_proj)


# ============================================================================
# 微扰族构造
# ============================================================================

def fermat_coefficients_cy3() -> Dict[Tuple[int, ...], complex]:
    """Fermat CY3 系数: x_0^5 + x_1^5 + x_2^5 + x_3^5 + x_4^5."""
    return {tuple(5 if j == i else 0 for j in range(5)): complex(1)
            for i in range(5)}


def build_perturbation_cy3(level: int = 1, epsilon: float = 1.0
                           ) -> Dict[Tuple[int, ...], complex]:
    """构造 CY3 微扰族系数.

    Level 1: g = x0*x1*x2*x3*x4 (完全非对角, 破缺 (Z/5)^4 -> Z/5)
    Level 2: g = x0^3*x1*x2 + x1^3*x2*x3*x4 (部分破缺)

    Args:
        level: 微扰层级 (1 或 2)
        epsilon: 微扰强度

    Returns:
        系数字典 (Fermat + eps * g)
    """
    coeffs = fermat_coefficients_cy3()

    if level == 1:
        # g = x0*x1*x2*x3*x4: 指数 (1,1,1,1,1)
        mono = (1, 1, 1, 1, 1)
        coeffs[mono] = coeffs.get(mono, 0) + complex(epsilon)

    elif level == 2:
        # g = x0^3*x1*x2 + x1^3*x2*x3*x4
        mono1 = (3, 1, 1, 0, 0)
        mono2 = (0, 3, 1, 1, 1)  # sum = 6 != 5, adjust
        # Corrected: need sum=5
        mono2 = (0, 3, 1, 1, 0)  # sum = 5
        coeffs[mono1] = coeffs.get(mono1, 0) + complex(epsilon)
        coeffs[mono2] = coeffs.get(mono2, 0) + complex(epsilon)

    else:
        raise ValueError(f"Unknown perturbation level: {level}")

    return coeffs
