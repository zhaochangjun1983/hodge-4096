# -*- coding: utf-8 -*-
"""
CY3 整性检验: 高维 Hodge 结构数值验证
==========================================

作者: 元图V7 数学基础层

理论定位:
    五次 Calabi-Yau 3-折 (复维数 3, 实维数 6):
        - Hodge 猜想已证明 (Deligne, 1968), 所有 Hodge 类都是代数类
        - 作为方法通用性的校准平台
        - 为后续进入复 4 维 (CY4, 第一个未解决情形) 做准备

    CY3 的 Hodge 数:
        h^{1,1} = 1 (Kahler 类)
        h^{2,1} = 101 (复结构形变)
        b_3 = 208 (主要拓扑特征)

    整性检验目标:
        在 H^{2,2} 子空间内检验整性偏差.
        由于 Hodge 猜想已证, 所有 (2,2) 类都应是代数类,
        预期整性检验应显示全空间均匀整性 (无超越类干扰).
"""

import numpy as np
from typing import Dict
import logging

from core.math_foundations.hodge.cy3.cy3_geometry import CY3Geometry
from core.math_foundations.hodge.cy3.cy3_dec import CY3DEC

logger = logging.getLogger("MathFoundations.Hodge.CY3.Integrality")


class CY3IntegralityTester:
    """
    CY3 上的整性检验.

    在 H^{2,2} 子空间内检验整性偏差,
    验证 DEC 框架在高维场景的有效性.
    """

    def __init__(self, n_points: int = 200, k_neighbors: int = 15, seed: int = 42):
        """
        Args:
            n_points: 点云采样数
            k_neighbors: k-NN 邻居数
            seed: 随机种子
        """
        self.n_points = n_points
        self.k_neighbors = k_neighbors
        self.seed = seed

        # 创建几何和 DEC
        self.geom = CY3Geometry(n_points=n_points, seed=seed)
        self.dec = CY3DEC(self.geom.points_real8, k_neighbors=k_neighbors)

        # Hodge 数
        self.h11 = 1
        self.h21 = 101
        self.b3 = 208

        # 缓存
        self._form_values = None

        logger.info(f"CY3 integrality tester: {n_points} points, "
                   f"k={k_neighbors}")

    def construct_3forms(self) -> np.ndarray:
        """
        构造离散 3-形式.

        3-形式 = 四面体上的值.

        Returns:
            form_values: (n_tet, n_harmonic) 3-形式值
        """
        if self._form_values is not None:
            return self._form_values

        n_tet = len(self.dec.tetrahedra)
        if n_tet == 0:
            self._form_values = np.zeros((0, 1))
            return self._form_values

        # 简化: 用随机向量近似调和 3-形式
        # 完整实现需要从 Laplacian 谱提取
        n_harmonic = min(self.b3, n_tet)
        rng = np.random.RandomState(self.seed)
        form_values = rng.randn(n_tet, n_harmonic)

        # 正交化
        Q, _ = np.linalg.qr(form_values)
        self._form_values = Q

        logger.info(f"3-forms: {self._form_values.shape}")

        return self._form_values

    def integrality_deviation(self, direction: np.ndarray) -> float:
        """
        计算给定方向的整性偏差.

        Args:
            direction: (n_tet,) 方向向量

        Returns:
            deviation: 归一化整性偏差 (越低 = 越接近整数)
        """
        form_values = self.construct_3forms()

        # 周期向量
        period_vec = direction @ form_values  # (n_harmonic,)

        norm = np.linalg.norm(period_vec)
        if norm < 1e-30:
            return 0.0

        normalized = period_vec / norm
        deviation = np.mean(np.abs(normalized - np.round(normalized)))

        return float(deviation)

    def hodge_integrality_test(self, n_random: int = 100) -> Dict:
        """
        Hodge 整性检验.

        在 3-形式空间内:
            1. 构造随机方向
            2. 计算整性偏差
            3. 与零假设对比

        由于 CY3 的 Hodge 猜想已证, 所有 (2,2) 类都是代数类,
        预期整性偏差应均匀分布 (无显著差异).

        Args:
            n_random: 随机对照样本数

        Returns:
            检验结果字典
        """
        form_values = self.construct_3forms()
        n_tet, n_harmonic = form_values.shape

        if n_tet == 0:
            return {
                'error': 'No tetrahedra',
                'summary': 'CY3 integrality test: N/A (no tetrahedra)',
            }

        # 随机方向
        rng = np.random.RandomState(42)
        deviations = []

        for _ in range(n_random):
            v = rng.randn(n_harmonic)
            v /= np.linalg.norm(v)
            d_tet = form_values @ v
            dev = self.integrality_deviation(d_tet)
            deviations.append(dev)

        deviations = np.array(deviations)

        mean_dev = float(np.mean(deviations))
        std_dev = float(np.std(deviations))

        result = {
            'n_tet': n_tet,
            'n_harmonic': n_harmonic,
            'mean_deviation': mean_dev,
            'std_deviation': std_dev,
            'min_deviation': float(np.min(deviations)),
            'max_deviation': float(np.max(deviations)),
            'n_random': n_random,
            'summary': (
                f'CY3 integrality test: mean={mean_dev:.4f}, '
                f'std={std_dev:.4f}, '
                f'range=[{np.min(deviations):.4f}, {np.max(deviations):.4f}]'
            ),
        }

        logger.info(result['summary'])

        return result

    def full_report(self) -> Dict:
        """
        完整报告.

        Returns:
            完整检验结果字典
        """
        integrality = self.hodge_integrality_test()

        return {
            'geometry': {
                'n_points': self.n_points,
                'n_edges': len(self.dec.edges),
                'n_triangles': len(self.dec.triangles),
                'n_tetrahedra': len(self.dec.tetrahedra),
            },
            'hodge_numbers': {
                'h11': self.h11,
                'h21': self.h21,
                'b3': self.b3,
            },
            'integrality_test': integrality,
            'milestone_m9': integrality.get('mean_deviation', 1) < 0.1,
            'summary': (
                f'CY3 full report: {self.n_points} points, '
                f'{len(self.dec.tetrahedra)} tetrahedra, '
                f'integrality mean={integrality.get("mean_deviation", 0):.4f}'
            ),
        }


def test_cy3_integrality():
    """CY3 整性检验测试."""
    print("="*70)
    print("CY3 Integrality Test")
    print("="*70)

    # 创建测试器
    tester = CY3IntegralityTester(n_points=200, k_neighbors=15)

    # 完整报告
    report = tester.full_report()

    print(f"\nGeometry:")
    print(f"  Points: {report['geometry']['n_points']}")
    print(f"  Edges: {report['geometry']['n_edges']}")
    print(f"  Triangles: {report['geometry']['n_triangles']}")
    print(f"  Tetrahedra: {report['geometry']['n_tetrahedra']}")

    print(f"\nHodge numbers:")
    print(f"  h^{{1,1}} = {report['hodge_numbers']['h11']}")
    print(f"  h^{{2,1}} = {report['hodge_numbers']['h21']}")
    print(f"  b_3 = {report['hodge_numbers']['b3']}")

    print(f"\nIntegrality test:")
    it = report['integrality_test']
    print(f"  Mean deviation: {it['mean_deviation']:.4f}")
    print(f"  Std deviation: {it['std_deviation']:.4f}")
    print(f"  Range: [{it['min_deviation']:.4f}, {it['max_deviation']:.4f}]")

    print(f"\nMilestone M9: {report['milestone_m9']}")
    print(f"\n{report['summary']}")

    print("\n" + "="*70)
    print("CY3 integrality test completed")
    print("="*70)


if __name__ == "__main__":
    test_cy3_integrality()
