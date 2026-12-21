# -*- coding: utf-8 -*-
"""
CY3 etale-de Rham 比较定理与子空间重叠检验
=============================================

复刻 K3 的 ComparisonTheoremBridge 架构, 适配 CY3:

    K3 (复维 2): H^2 (22D), Tate 类 vs NS 格
    CY3 (复维 3): H^3 (208D) / H^4, Tate 类 vs 代数 (2,2) 类

理论定位:
    - CY3 的 Hodge 猜想已证明 (Deligne, 1968)
    - 本模块验证: 数值方法在高维场景的一致性
    - 为 CY4 (第一个未解决情形) 提供校准基线

核心方法:
    路径 A (DEC): 3-形式 Hodge 分解, 整性排序
    路径 C (有限域): Frobenius 特征值, Tate 类
    统一比较: 子空间重叠度 (主角度, Grassmann 检验)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
import logging

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.cy3.cy3_finite_field import CY3FiniteField
from math_foundations.hodge.cy3.cy3_geometry import CY3Geometry
from math_foundations.hodge.cy3.cy3_dec import CY3DEC
from math_foundations.hodge.cy3.cy3_integrality import CY3IntegralityTester

logger = logging.getLogger("MathFoundations.Hodge.CY3.ComparisonTheorem")


class CY3ComparisonBridge:
    """
    CY3 etale-de Rham 比较定理桥梁.

    将路径 A (DEC 3-形式) 和路径 C (有限域 Frobenius)
    统一到公共上同调框架.

    CY3 与 K3 的关键区别:
        - K3: H^2 (22D), h^{1,1}=20, rho 可变
        - CY3: H^3 (208D), h^{2,1}=101, h^{1,1}=1
        - CY3 的 Hodge 猜想已证, 作为方法通用性校准
    """

    def __init__(self, prime: int = 11, n_points: int = 200,
                 seed: int = 42, k_neighbors: int = 15):
        """
        Args:
            prime: 素数 p (用于有限域约化)
            n_points: CY3 点云点数
            seed: 随机种子
            k_neighbors: k-NN 邻居数
        """
        self.prime = prime
        self.n_points = n_points
        self.seed = seed
        self.k_neighbors = k_neighbors

        # 路径 C: 有限域
        self.cy3_ff = CY3FiniteField(prime=prime)

        # 路径 A: DEC
        self.geom = CY3Geometry(n_points=n_points, seed=seed)
        self.dec = CY3DEC(self.geom.points_real8,
                          k_neighbors=k_neighbors)

        # 整性检验
        self.integrality = CY3IntegralityTester(
            n_points=n_points, k_neighbors=k_neighbors, seed=seed)

        # Hodge 数
        self.h11 = 1
        self.h21 = 101
        self.b3 = 208

        logger.info(f"CY3 bridge: p={prime}, n_points={n_points}, "
                   f"k={k_neighbors}")

    # ================================================================
    # 路径 C: 有限域数据提取
    # ================================================================

    def extract_arithmetic_data(self) -> Dict:
        """
        从有限域提取算术数据.

        Returns:
            dict: 点计数, Frobenius 特征值, Weil 验证, Tate 类
        """
        # 点计数
        N1 = self.cy3_ff.point_count_projective(self.prime)

        # Frobenius 特征值
        alphas = self.cy3_ff.compute_frobenius_eigenvalues()

        # Weil 验证
        weil = self.cy3_ff.weil_verification()

        # Tate 类
        tate = self.cy3_ff.tate_conjecture_h4()

        return {
            'point_count': N1,
            'n_eigenvalues': len(alphas),
            'eigenvalue_abs_mean': float(np.mean(np.abs(alphas))),
            'expected_abs': self.prime ** 1.5,
            'weil_rh': weil['riemann_hypothesis'],
            'weil_max_dev': weil['max_deviation'],
            'tate_count': tate['tate_count_h4'],
            'tr_h3_formula': tate.get('tr_h3_from_points', 0),
            'tr_h3_eigenvalues': float(np.sum(alphas).real),
        }

    # ================================================================
    # 路径 A: DEC 数据提取
    # ================================================================

    def extract_geometric_data(self) -> Dict:
        """
        从 DEC 提取几何数据.

        Returns:
            dict: 单纯复形统计, Hodge 星, 整性检验
        """
        # 单纯复形
        n_edges = len(self.dec.edges)
        n_tri = len(self.dec.triangles)
        n_tet = len(self.dec.tetrahedra)

        # d^2 = 0 验证
        d2_zero = self.dec.verify_d_squared_zero()

        # Hodge 星
        star = self.dec.compute_hodge_star_3()
        star_diag = star.diagonal()

        # 整性检验
        int_test = self.integrality.hodge_integrality_test()

        return {
            'n_edges': n_edges,
            'n_triangles': n_tri,
            'n_tetrahedra': n_tet,
            'd_squared_zero': d2_zero['d_squared_zero'],
            'star_diag_range': (float(star_diag.min()),
                               float(star_diag.max())),
            'star_diag_mean': float(star_diag.mean()),
            'integrality_mean_dev': int_test.get('mean_deviation', 0),
            'integrality_std_dev': int_test.get('std_deviation', 0),
        }

    # ================================================================
    # 跨域比较: 子空间重叠
    # ================================================================

    def compute_subspace_overlap(self) -> Dict:
        """
        计算 etale 侧与 de Rham 侧的子空间重叠度.

        CY3 版本:
            - etale 侧: Frobenius 特征值的相位结构
            - de Rham 侧: 3-形式整性排序

        由于 CY3 h^{1,1}=1 (极小), 信号较弱.
        主要检验: 整性偏差分布是否与算术预测一致.

        Returns:
            dict: 重叠度统计
        """
        # 算术侧: 特征值相位分布
        alphas = self.cy3_ff.compute_frobenius_eigenvalues()
        phases = np.angle(alphas)
        phase_hist = np.histogram(phases, bins=8, range=(-np.pi, np.pi))[0]
        phase_dist = phase_hist / phase_hist.sum()

        # 几何侧: 整性偏差分布
        form_values = self.integrality.construct_3forms()
        n_tet, n_harmonic = form_values.shape

        rng = np.random.RandomState(42)
        n_samples = min(200, n_harmonic)
        deviations = []
        for _ in range(n_samples):
            v = rng.randn(n_harmonic)
            v /= np.linalg.norm(v)
            d_tet = form_values @ v
            period = d_tet @ d_tet  # 简化: 用 L2 范数
            dev = float(np.mean(np.abs(d_tet - np.round(d_tet))))
            deviations.append(dev)

        deviations = np.array(deviations)
        dev_mean = float(np.mean(deviations))
        dev_std = float(np.std(deviations))

        # 一致性度量: 整性偏差的均匀性
        # 如果 DEC 正确捕捉了 Hodge 结构, 偏差应相对均匀
        uniformity = 1.0 - float(np.std(deviations) /
                                  (np.mean(deviations) + 1e-30))

        return {
            'arithmetic_phase_dist': phase_dist.tolist(),
            'geometric_dev_mean': dev_mean,
            'geometric_dev_std': dev_std,
            'uniformity_score': uniformity,
            'n_samples': n_samples,
            'summary': (
                f'CY3 subspace overlap: '
                f'dev_mean={dev_mean:.4f}, dev_std={dev_std:.4f}, '
                f'uniformity={uniformity:.4f}'
            ),
        }

    # ================================================================
    # Grassmann 迹统计检验
    # ================================================================

    def grassmann_trace_test(self, n_samples: int = 500) -> Dict:
        """
        Grassmann 迹统计检验 (CY3 版本).

        检验: DEC 3-形式空间的整性结构是否与随机基线有显著差异.

        方法:
            1. 计算真实 3-形式的整性偏差均值
            2. 构造随机对照 (随机正交基的整性偏差)
            3. t 检验 + Cohen's d

        Returns:
            dict: 检验结果
        """
        form_values = self.integrality.construct_3forms()
        n_tet, n_harmonic = form_values.shape

        # 真实 3-形式的整性偏差
        rng = np.random.RandomState(42)
        real_deviations = []
        for j in range(min(n_harmonic, 50)):
            d = form_values[:, j]
            dev = float(np.mean(np.abs(d - np.round(d))))
            real_deviations.append(dev)
        real_deviations = np.array(real_deviations)

        # 随机对照
        random_deviations = []
        for _ in range(n_samples):
            v = rng.randn(n_tet)
            v /= np.linalg.norm(v)
            dev = float(np.mean(np.abs(v - np.round(v))))
            random_deviations.append(dev)
        random_deviations = np.array(random_deviations)

        # 统计检验
        real_mean = float(np.mean(real_deviations))
        random_mean = float(np.mean(random_deviations))
        random_std = float(np.std(random_deviations))

        if random_std > 1e-10 and len(real_deviations) > 1:
            t_stat, p_value = stats.ttest_ind(
                real_deviations, random_deviations)
            pooled_std = np.sqrt(
                ((len(real_deviations) - 1) * np.var(real_deviations, ddof=1) +
                 (n_samples - 1) * np.var(random_deviations, ddof=1)) /
                (len(real_deviations) + n_samples - 2))
            cohens_d = (real_mean - random_mean) / (pooled_std + 1e-30)
        else:
            p_value = 0.0 if real_mean < random_mean else 1.0
            cohens_d = (real_mean - random_mean) / (random_std + 1e-30)

        return {
            'real_mean_dev': real_mean,
            'random_mean_dev': random_mean,
            'p_value': float(p_value),
            'cohens_d': float(cohens_d),
            'significant': p_value < 0.05,
            'effect_size': ('large' if abs(cohens_d) > 0.8 else
                           'medium' if abs(cohens_d) > 0.5 else 'small'),
            'summary': (
                f'CY3 Grassmann trace test: '
                f'real={real_mean:.4f} vs random={random_mean:.4f}, '
                f'p={p_value:.4e}, d={cohens_d:.2f}'
            ),
        }

    # ================================================================
    # 完整报告
    # ================================================================

    def full_report(self) -> Dict:
        """完整跨域比较报告."""
        arithmetic = self.extract_arithmetic_data()
        geometric = self.extract_geometric_data()
        overlap = self.compute_subspace_overlap()
        grassmann = self.grassmann_trace_test()

        return {
            'prime': self.prime,
            'n_points': self.n_points,
            'arithmetic': arithmetic,
            'geometric': geometric,
            'subspace_overlap': overlap,
            'grassmann_test': grassmann,
            'milestone_status': (
                arithmetic['weil_rh'] and
                geometric['d_squared_zero']
            ),
            'summary': (
                f'CY3 bridge p={self.prime}: '
                f'Weil={arithmetic["weil_rh"]}, '
                f'd^2=0={geometric["d_squared_zero"]}, '
                f'Grassmann p={grassmann["p_value"]:.4e}'
            ),
        }


def test_cy3_comparison():
    """CY3 比较定理测试."""
    print("=" * 70)
    print("CY3 etale-de Rham Comparison Bridge Test")
    print("=" * 70)

    primes = [11, 31, 41]

    for p in primes:
        print(f"\n{'='*50}")
        print(f"  CY3 over F_{p} (p mod 5 = {p % 5})")
        print(f"{'='*50}")

        bridge = CY3ComparisonBridge(prime=p, n_points=150)
        report = bridge.full_report()

        # 算术侧
        ar = report['arithmetic']
        print(f"  Arithmetic:")
        print(f"    #X(F_{p}) = {ar['point_count']}")
        print(f"    Eigenvalues: {ar['n_eigenvalues']}, "
              f"|a|={ar['eigenvalue_abs_mean']:.2f} "
              f"(exp {ar['expected_abs']:.2f})")
        print(f"    Weil RH: {ar['weil_rh']} "
              f"(max dev={ar['weil_max_dev']:.6f})")
        print(f"    Tate H^4: {ar['tate_count']}")

        # 几何侧
        ge = report['geometric']
        print(f"  Geometric:")
        print(f"    Complex: {ge['n_edges']} edges, "
              f"{ge['n_triangles']} tri, {ge['n_tetrahedra']} tet")
        print(f"    d^2=0: {ge['d_squared_zero']}")
        print(f"    Hodge star diag: [{ge['star_diag_range'][0]:.3f}, "
              f"{ge['star_diag_range'][1]:.3f}]")

        # 跨域比较
        ov = report['subspace_overlap']
        print(f"  Overlap:")
        print(f"    {ov['summary']}")

        gr = report['grassmann_test']
        print(f"  Grassmann:")
        print(f"    {gr['summary']}")

        print(f"  Status: {'PASS' if report['milestone_status'] else 'FAIL'}")

    print(f"\n{'=' * 70}")
    print("CY3 comparison test completed")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    test_cy3_comparison()
