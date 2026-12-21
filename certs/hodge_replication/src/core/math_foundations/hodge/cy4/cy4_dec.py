# -*- coding: utf-8 -*-
"""
CY4 DEC: 8 维离散外微分框架
==========================================

将 DEC 框架从 6 维 (CY3) 扩展到 8 维 (CY4).
继承自 DiscreteExteriorCalculus 通用基类.

8 维实流形上的 DEC:
    - 0-形式: 顶点标量
    - 1-形式: 有向边
    - 2-形式: 有向三角形
    - 3-形式: 有向四面体
    - 外微分: d_0, d_1, d_2
    - Hodge 星: * 作用在 3-形式上

关键特性 (vs CY3):
    - 环境空间 R^12 (6 复数坐标)
    - 流形维数 8 (复维 4)
    - *^2 = (-1)^{3*(8-3)} = (-1)^15 = -1 on 3-forms (与 CY3 相同)
    - 四面体体积在 12D 环境空间中直接计算 (Gram 3x3)
"""

import numpy as np
from typing import Dict, Optional
import logging

from core.math_foundations.hodge.common.dec_base import DiscreteExteriorCalculus

logger = logging.getLogger("MathFoundations.Hodge.CY4.DEC")


class CY4DEC(DiscreteExteriorCalculus):
    """
    CY4 上的 8 维离散外微分框架.

    继承自 DiscreteExteriorCalculus 基类,
    仅指定 CY4 特有的维度参数.

    环境空间: R^12 (6 复数 = 12 实数)
    流形维数: 8
    """

    def __init__(self, points: np.ndarray, k_neighbors: int = 35,
                 n_harmonic: int = 821):
        """
        Args:
            points: (n_points, 12) 点云坐标 (R^12 中的 8 维流形)
            k_neighbors: k-NN 邻居数 (CY4 推荐 35, 高斯核加权)
            n_harmonic: 预期调和形式数 (= b_4 = 821 for CY4)
        """
        super().__init__(
            points=points,
            manifold_dim=8,
            ambient_dim=points.shape[1],  # 12
            k_neighbors=k_neighbors,
            n_harmonic=n_harmonic,
        )


def test_cy4_dec():
    """CY4 DEC 测试."""
    print("=" * 70)
    print("CY4 DEC Framework Test")
    print("=" * 70)

    # 创建点云
    from core.math_foundations.hodge.cy4.cy4_geometry import CY4Geometry
    geom = CY4Geometry(n_points=200, seed=42)

    # 创建 DEC
    dec = CY4DEC(geom.points_real12, k_neighbors=20)

    # 外微分
    d0 = dec.exterior_derivative_d0()
    d1 = dec.exterior_derivative_d1()
    d2 = dec.exterior_derivative_d2()

    print(f"\nExterior derivatives:")
    print(f"  d0: {d0.shape}")
    print(f"  d1: {d1.shape}")
    print(f"  d2: {d2.shape}")

    # d^2 = 0
    verify = dec.verify_d_squared_zero()
    print(f"\n{verify['summary']}")
    print(f"  d^2=0: {verify['d_squared_zero']}")

    # 体积
    volumes = dec._compute_tet_volumes()
    print(f"\nTet volumes: [{np.min(volumes):.6f}, {np.max(volumes):.6f}], "
          f"mean={np.mean(volumes):.6f}")
    print(f"  No zero: {np.all(volumes >= 0)}")
    print(f"  No negative: {np.all(volumes >= 0)}")

    # Hodge 星
    star = dec.compute_hodge_star_3()
    star_diag = star.diagonal()
    print(f"\nHodge star on 3-forms: {star.shape}")
    print(f"  Diag range: [{star_diag.min():.4f}, {star_diag.max():.4f}]")

    # 切空间正交性
    orth = dec.verify_tangent_orthogonality(n_test=5)
    print(f"\n{orth['summary']}")

    print("\n" + "=" * 70)
    print("CY4 DEC test completed")
    print("=" * 70)


if __name__ == "__main__":
    test_cy4_dec()
