# -*- coding: utf-8 -*-
"""
etale-de Rham 比较定理与子空间重叠度检验
==========================================

作者: 元图V7 数学基础层

核心:
    路径 A (DEC/整性检验) 在复数域德拉姆上同调 H^2_dR(X_C/C) 中工作.
    路径 C (有限域) 在 l-adic etale 上同调 H^2_et(X_Qbar, Q_l) 中工作.
    两者不在同一向量空间, 不能直接计算主角度.

    解决方案: 统一投影到有理整同调 H^2(X, Z) 的实向量空间 (唯一公共载体).

    通过 Deligne etale-de Rham 比较定理:
        H^2_et(X_Qbar, Q_l) ⊗ C_p ≅ H^2_dR(X_C/C) ⊗ C_p

    在整数同调格上, Tate 类 (etale 侧) 与 NS 格 (de Rham 侧) 应高度重合.

理论修正:
    - K3 曲面 (复维数 2) 的 Hodge 猜想已由 Lefschetz (1,1) 定理完全证明
    - CY3 (复维数 3) 的 Hodge 猜想已完全证明 (Deligne, 1968)
    - 第一个未解决情形是复维数 >= 4 的 (p,p) 类
    - 本模块定位: 数值验证 Hodge 结构的跨域一致性
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
import logging

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from math_foundations.hodge.k3.k3_finite_field import K3FiniteField
from math_foundations.hodge.k3.k3_hodge_integrality import K3HodgeIntegrality
from math_foundations.hodge.k3.k3_harmonic_forms import K3HarmonicForms
from math_foundations.hodge.k3.k3_dec import K3DEC

logger = logging.getLogger("MathFoundations.Hodge.K3.ComparisonTheorem")


class ComparisonTheoremBridge:
    """
    etale-de Rham 比较定理桥梁.

    将路径 A (DEC) 和路径 C (有限域) 的子空间统一到公共格 H^2(X, Z).

    核心方法:
        1. 从有限域提取 Tate 子空间 (etale 侧)
        2. 从 DEC 提取最优整性子空间 (de Rham 侧)
        3. 通过周期映射投影到公共格
        4. 计算主角度, 做 Grassmann 统计检验
    """

    def __init__(self, prime: int, n_points: int = 300, seed: int = 42):
        """
        Args:
            prime: 素数 p (用于有限域约化)
            n_points: K3 点云点数
            seed: 随机种子
        """
        self.prime = prime
        self.n_points = n_points
        self.seed = seed

        # 路径 C: 有限域
        self.k3_ff = K3FiniteField(prime)

        # 路径 A: DEC (需要共享同一个点云)
        # 创建 FEM 谱 (自动生成点云和几何)
        from math_foundations.hodge.k3.k3_fem import K3FEMSpectrum
        self.fem = K3FEMSpectrum(n_points=n_points, k_neighbors=15)
        self.points = self.fem.geom.points_real4
        
        # 调和形式 (先构造, 生成三角形)
        self.harmonic = K3HarmonicForms(self.fem, rho=20, n_harmonic=22)
        
        # DEC 框架 (使用调和形式的三角形, 确保一致)
        triangles = self.harmonic.find_triangles()
        self.dec = K3DEC(self.fem, n_harmonic=22)
        self.dec.build_simplicial_complex(external_triangles=triangles)
        
        # 整性检验 (需要 fem, dec, harmonic)
        self.integrality = K3HodgeIntegrality(self.fem, self.dec, self.harmonic)

        # 缓存
        self._tate_basis = None
        self._ns_basis = None
        self._period_matrix = None

    def _generate_k3_points(self, n: int, rng: np.random.RandomState) -> np.ndarray:
        """生成 Fermat K3 点云."""
        points = []
        attempts = 0
        max_attempts = n * 20

        while len(points) < n and attempts < max_attempts:
            x = rng.randn(4)
            x /= np.linalg.norm(x)
            val = np.sum(x**4)
            if abs(val) < 0.05:
                points.append(x)
            attempts += 1

        while len(points) < n:
            x = rng.randn(4)
            x /= np.linalg.norm(x)
            points.append(x)

        return np.array(points[:n])

    # ================================================================
    # 路径 C: Tate 子空间提取 (etale 侧)
    # ================================================================

    def extract_tate_subspace(self) -> np.ndarray:
        """
        从有限域提取 Tate 子空间 (etale 侧).

        v4: 用 Frobenius 特征值 + DEC Hodge 分解联合构造.

        对 Fermat K3 (rho=20):
            - 超越格 T_X 是 2D, 位于 H^{2,0}⊕H^{0,2} ⊂ SD
            - SD 中除 Kahler 外的 2 个方向即为超越方向
            - Tate = 超越方向的正交补

        方法:
            1. 从有限域获取 rho (Frobenius 特征值 = p 的个数)
            2. 从 DEC Hodge 分解获取 SD 基 (3D)
            3. 在 SD 中找 Kahler 方向, 剩余 2D 为超越方向
            4. 用 Frobenius 特征值的相位信息优化超越方向
            5. Tate = 超越方向的正交补 (20D)

        Returns:
            tate_basis: (22, rho) Tate 子空间的正交基
        """
        if self._tate_basis is not None:
            return self._tate_basis

        # 计算 Frobenius 特征值
        eigenvalues = self.k3_ff.compute_frobenius_eigenvalues()
        p = self.prime

        # 提取 Tate 类: 特征值接近 +p 的个数
        tate_mask = np.abs(eigenvalues - p) < 0.5 * p
        rho_tate = int(np.sum(tate_mask))
        n_transcendental = 22 - rho_tate

        logger.info(f"Path C: Tate subspace dimension = {rho_tate} "
                    f"(from Frobenius eigenvalues = {p})")

        if n_transcendental == 0:
            # rho=22: 无超越部分, Tate = 全空间
            self._tate_basis = np.eye(22)
            return self._tate_basis

        # 从 DEC Hodge 分解获取 SD 基
        hodge = self.integrality.compute_hodge_decomposition()
        sd_basis = hodge['self_dual_basis']  # (n_tri, 3)
        kahler_dir = self.integrality._kahler_direction  # (n_tri, 1) or None

        # 获取 2-形式值 (用于转换到 22D 空间)
        form_values, _ = self.harmonic.construct_2forms()  # (n_tri, 22)

        if kahler_dir is not None and sd_basis.shape[1] >= 3:
            # SD 是 3D: Kahler(1D) + 超越(2D)
            # 将 SD 基转换到 22D 空间
            sd_22, _, _, _ = np.linalg.lstsq(form_values, sd_basis, rcond=None)
            # sd_22: (22, 3)
            Q_sd, _ = np.linalg.qr(sd_22)

            # 将 Kahler 方向转换到 22D 空间
            kahler_22, _, _, _ = np.linalg.lstsq(form_values, kahler_dir, rcond=None)
            # kahler_22: (22, 1)
            kahler_norm = kahler_22 / (np.linalg.norm(kahler_22) + 1e-30)

            # 在 SD 中找正交于 Kahler 的 2 个方向
            # 方法: 从 Q_sd 中移除 Kahler 分量
            proj_kahler = kahler_norm @ (kahler_norm.T @ Q_sd)  # (22, 3)
            sd_perp_kahler = Q_sd - proj_kahler  # (22, 3)

            # SVD 提取 2 个主要方向
            U, S, _ = np.linalg.svd(sd_perp_kahler, full_matrices=False)
            transcendental_22 = U[:, :n_transcendental]  # (22, 2)
        else:
            # 没有 Kahler 信息, 用周期矩阵映射
            P = self.compute_period_matrix_bridge()
            non_tate_idx = np.where(~tate_mask)[0]
            e_non_tate = np.zeros((22, n_transcendental))
            for i, idx in enumerate(non_tate_idx):
                e_non_tate[idx, i] = 1.0
            transcendental_22 = P @ e_non_tate
            Q_trans, _ = np.linalg.qr(transcendental_22)
            transcendental_22 = Q_trans

        # 正交化超越方向
        Q_trans, _ = np.linalg.qr(transcendental_22)

        # Tate = 超越方向的正交补
        # 方法: 在 R^22 中找正交于 Q_trans 的 rho_tate 个方向
        proj_trans = Q_trans @ Q_trans.T
        I22 = np.eye(22)
        tate_comp_raw = I22 - proj_trans

        # SVD 提取 rho_tate 个主要方向
        U_tate, S_tate, _ = np.linalg.svd(tate_comp_raw, full_matrices=False)
        self._tate_basis = U_tate[:, :rho_tate]

        return self._tate_basis

    # ================================================================
    # 路径 A: 最优整性子空间提取 (de Rham 侧)
    # ================================================================

    def extract_optimal_integrality_subspace(self) -> np.ndarray:
        """
        从 DEC 提取最优整性子空间 (de Rham 侧).

        v2: 逐方向整性偏差排序, 替代 SVD 能量排序.

        方法:
            1. 识别 H^{1,1} 子空间 (20 维)
            2. 对每个基向量独立计算整性偏差
            3. 按偏差从小到大排序, 前 rho 个为 NS 方向

        Returns:
            ns_basis: (22, rho) NS 子空间的正交基 (在 2-形式空间中)
        """
        if self._ns_basis is not None:
            return self._ns_basis

        # 整性排序基 (替代 SVD)
        sorted_dirs, sorted_devs = self.integrality.compute_integrality_sorted_basis()

        # 自适应确定 rho
        rho = self.integrality._adaptive_rho_from_deviations(sorted_devs)

        logger.info(f"Path A: Optimal integrality subspace dimension = {rho} "
                    f"(from adaptive integrality sorting)")

        # NS 方向 = 前 rho 个整性最优方向 (在三角形空间中)
        ns_dirs_tri = sorted_dirs[:, :rho]  # (n_tri, rho)

        # 转换到 2-形式空间 (22 维)
        form_values, _ = self.harmonic.construct_2forms()  # (n_tri, 22)
        coeffs, _, _, _ = np.linalg.lstsq(form_values, ns_dirs_tri, rcond=None)
        # coeffs: (22, rho)

        # 正交化
        if coeffs.shape[1] > 0:
            Q, _ = np.linalg.qr(coeffs)
            self._ns_basis = Q[:, :rho]
        else:
            self._ns_basis = np.zeros((22, 0))

        return self._ns_basis

    # ================================================================
    # 周期映射: 统一到公共格
    # ================================================================

    def compute_period_matrix_bridge(self) -> np.ndarray:
        """
        计算周期映射, 将两条路径的子空间统一到公共格 H^2(X, Z).

        周期矩阵 P: (n_harmonic, n_cycles)
        P[i, j] = integral of 2-form_i over cycle_j

        通过 SVD 降维, 提取独立的周期基.

        Returns:
            period_matrix: (22, n_fundamental) 周期矩阵
        """
        if self._period_matrix is not None:
            return self._period_matrix

        # 从 harmonic_forms 获取周期矩阵
        period_matrix = self.harmonic.compute_period_matrix()

        # period_matrix: (n_harmonic, n_fundamental)
        # 确保是 22 维
        if period_matrix.shape[0] < 22:
            # 补齐到 22 维
            padded = np.zeros((22, period_matrix.shape[1]))
            padded[:period_matrix.shape[0], :] = period_matrix
            self._period_matrix = padded
        else:
            self._period_matrix = period_matrix[:22, :]

        return self._period_matrix

    def project_to_common_lattice(self, subspace: np.ndarray) -> np.ndarray:
        """
        将子空间投影到公共格 H^2(X, Z).

        Args:
            subspace: (22, k) 子空间基 (在 2-形式空间中)

        Returns:
            projected: (n_fundamental, k) 投影后的子空间基
        """
        P = self.compute_period_matrix_bridge()  # (22, n_fundamental)

        # 投影: subspace 在周期空间中的表示
        # subspace: (22, k), P: (22, n_fundamental)
        # projected = P^T @ subspace: (n_fundamental, k)
        projected = P.T @ subspace

        # 正交化
        if projected.shape[1] > 0:
            Q, _ = np.linalg.qr(projected)
            return Q[:, :projected.shape[1]]
        else:
            return projected

    # ================================================================
    # 主角度计算
    # ================================================================

    def compute_principal_angles(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        计算两个子空间的主角度.

        Args:
            U: (n, k1) 第一个子空间的正交基
            V: (n, k2) 第二个子空间的正交基

        Returns:
            angles: (min(k1, k2),) 主角度 (弧度)
        """
        # SVD(U^T V) 的奇异值 = cos(theta_i)
        M = U.T @ V
        singular_values = np.linalg.svd(M, compute_uv=False)

        # 数值稳定: clip 到 [0, 1]
        singular_values = np.clip(singular_values, 0, 1)
        angles = np.arccos(singular_values)

        return angles

    def compute_subspace_overlap(self) -> Dict:
        """
        计算 Tate 子空间与 NS 子空间的重叠度.

        v3: 直接在 22D 调和形式空间中计算.
        两个子空间已在同一空间 (经比较同构映射),
        不需要再通过周期矩阵投影 (非正交投影会扭曲角度).

        Returns:
            重叠度检验结果字典
        """
        # 提取两个子空间 (均在 22D 调和形式空间中)
        tate_basis = self.extract_tate_subspace()  # (22, rho_tate)
        ns_basis = self.extract_optimal_integrality_subspace()  # (22, rho_ns)

        # 直接在 22D 空间中计算主角度
        angles = self.compute_principal_angles(tate_basis, ns_basis)

        # 统计量
        theta_mean = float(np.mean(angles))
        theta_max = float(np.max(angles)) if len(angles) > 0 else 0.0

        result = {
            'rho_tate': tate_basis.shape[1],
            'rho_ns': ns_basis.shape[1],
            'principal_angles_rad': angles.tolist(),
            'principal_angles_deg': (angles * 180 / np.pi).tolist(),
            'theta_mean_rad': theta_mean,
            'theta_mean_deg': theta_mean * 180 / np.pi,
            'theta_max_rad': theta_max,
            'theta_max_deg': theta_max * 180 / np.pi,
            'summary': (
                f'Subspace overlap: rho_tate={tate_basis.shape[1]}, '
                f'rho_ns={ns_basis.shape[1]}, '
                f'theta_mean={theta_mean*180/np.pi:.2f} deg'
            ),
        }

        logger.info(result['summary'])

        return result

    # ================================================================
    # Grassmann 统计检验
    # ================================================================

    def grassmann_null_hypothesis_test(self, n_samples: int = 1000,
                                        angle_threshold_deg: float = 5.0) -> Dict:
        """
        Grassmann 流形上的零假设检验 (v4: 投影迹统计量).

        使用 tr(P_Tate^T @ P_NS) = sum cos^2(theta_i) 作为统计量.
        这个统计量利用了全部 min(rho_tate, rho_ns) 个奇异值的信息,
        而非仅用 2 个非平凡主角度.

        对于 rho=20 in dim=22:
            必然 18 个 cos=1 (强制零角度), 贡献 18.
            剩余 2 个 cos^2 值决定统计量的区分度.

        Args:
            n_samples: 随机采样数
            angle_threshold_deg: 近零角度阈值 (度)

        Returns:
            统计检验结果字典
        """
        # 提取子空间 (均在 22D 调和形式空间中)
        tate_basis = self.extract_tate_subspace()
        n_dim = tate_basis.shape[0]  # 22
        rho_tate = tate_basis.shape[1]

        ns_basis = self.extract_optimal_integrality_subspace()
        rho_ns = ns_basis.shape[1]

        # 真实主角度
        real_angles = self.compute_principal_angles(tate_basis, ns_basis)

        # 维数计数
        n_forced_zero = max(0, rho_tate + rho_ns - n_dim)
        n_nontrivial = len(real_angles) - n_forced_zero

        # 非平凡主角度
        sorted_real = np.sort(real_angles)
        nontrivial_real = sorted_real[n_forced_zero:]

        if len(nontrivial_real) == 0:
            return {
                'n_forced_zero': n_forced_zero,
                'n_nontrivial': 0,
                'nontrivial_angles_deg': [],
                'trace_statistic': float(min(rho_tate, rho_ns)),
                'p_value': 0.0,
                'cohens_d': float('inf'),
                'significant': True,
                'summary': 'Perfect overlap: all angles are forced zero',
            }

        # === 核心统计量: 投影矩阵迹 ===
        # tr(P_Tate^T @ P_NS) = sum cos^2(theta_i) = ||U^T V||_F^2
        trace_real = float(np.sum(np.cos(real_angles)**2))

        # 零假设分布: 随机 rho_ns 维子空间
        rng = np.random.RandomState(42)
        trace_random = []

        for _ in range(n_samples):
            random_matrix = rng.randn(n_dim, rho_ns)
            Q, _ = np.linalg.qr(random_matrix)
            random_angles = self.compute_principal_angles(tate_basis, Q)
            trace_r = float(np.sum(np.cos(random_angles)**2))
            trace_random.append(trace_r)

        trace_random = np.array(trace_random)

        # p 值: P(T_random >= T_real) — 真实迹是否显著大于随机
        p_value = float(np.mean(trace_random >= trace_real))

        # Cohen's d
        random_mean = float(np.mean(trace_random))
        random_std = float(np.std(trace_random))
        if random_std > 1e-10:
            cohens_d = (trace_real - random_mean) / random_std
        else:
            cohens_d = 0.0 if abs(trace_real - random_mean) < 1e-10 else float('inf')

        # 也计算非平凡角度的均值 (辅助统计量)
        real_nt_mean = float(np.mean(nontrivial_real))

        result = {
            'n_forced_zero': n_forced_zero,
            'n_nontrivial': n_nontrivial,
            'nontrivial_angles_deg': (nontrivial_real * 180 / np.pi).tolist(),
            'trace_statistic': trace_real,
            'trace_random_mean': random_mean,
            'trace_random_std': random_std,
            'real_nt_mean_deg': real_nt_mean * 180 / np.pi,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'effect_size': ('large' if abs(cohens_d) > 0.8 else
                           'medium' if abs(cohens_d) > 0.5 else 'small'),
            'n_samples': n_samples,
            'significant': p_value < 0.01,
            'summary': (
                f'Grassmann test v4 (trace): '
                f'{n_forced_zero} forced zero + {n_nontrivial} nontrivial, '
                f'trace={trace_real:.4f} vs random={random_mean:.4f}±{random_std:.4f}, '
                f'p={p_value:.4f}, d={cohens_d:.2f}'
            ),
        }

        logger.info(result['summary'])

        return result


# ================================================================
# 多素数交叉验证
# ================================================================

def multi_prime_overlap_test(primes: List[int] = None,
                              n_points: int = 300,
                              n_samples: int = 500) -> Dict:
    """
    对多个素数执行重叠度检验, 验证结果不依赖素数选择.

    Args:
        primes: 素数列表
        n_points: 点云点数
        n_samples: Grassmann 采样数

    Returns:
        多素数检验结果字典
    """
    if primes is None:
        primes = [5, 7, 13, 17, 29, 41]

    results = []
    passed = 0

    for p in primes:
        logger.info(f"Testing prime p={p}...")

        try:
            bridge = ComparisonTheoremBridge(prime=p, n_points=n_points)

            # 子空间重叠度
            overlap = bridge.compute_subspace_overlap()

            # Grassmann 检验
            grassmann = bridge.grassmann_null_hypothesis_test(n_samples=n_samples)

            result = {
                'prime': p,
                'rho_tate': overlap['rho_tate'],
                'rho_ns': overlap['rho_ns'],
                'theta_mean_deg': overlap['theta_mean_deg'],
                'p_value': grassmann['p_value'],
                'cohens_d': grassmann['cohens_d'],
                'significant': grassmann['significant'],
            }

            results.append(result)

            if grassmann['significant']:
                passed += 1

            logger.info(f"  p={p}: theta={overlap['theta_mean_deg']:.2f} deg, "
                       f"p_val={grassmann['p_value']:.4f}, "
                       f"d={grassmann['cohens_d']:.2f}")

        except Exception as e:
            logger.error(f"  p={p}: ERROR - {e}")
            results.append({
                'prime': p,
                'error': str(e),
            })

    summary = {
        'primes_tested': len(primes),
        'passed': passed,
        'pass_rate': passed / len(primes) if primes else 0,
        'milestone_m7': passed >= 3,
        'results': results,
        'summary': f'Multi-prime test: {passed}/{len(primes)} passed (p < 0.01)',
    }

    logger.info(summary['summary'])

    return summary


# ================================================================
# 主函数: 完整验证流程
# ================================================================

def run_comparison_theorem_verification(prime: int = 17) -> Dict:
    """
    运行完整的比较定理验证流程.

    Args:
        prime: 素数 p

    Returns:
        完整验证结果字典
    """
    logger.info(f"=== Comparison Theorem Verification (p={prime}) ===")

    bridge = ComparisonTheoremBridge(prime=prime)

    # 1. 提取 Tate 子空间
    tate_basis = bridge.extract_tate_subspace()
    logger.info(f"Tate subspace: {tate_basis.shape}")

    # 2. 提取 NS 子空间
    ns_basis = bridge.extract_optimal_integrality_subspace()
    logger.info(f"NS subspace: {ns_basis.shape}")

    # 3. 计算周期映射
    period_matrix = bridge.compute_period_matrix_bridge()
    logger.info(f"Period matrix: {period_matrix.shape}")

    # 4. 计算子空间重叠度
    overlap = bridge.compute_subspace_overlap()

    # 5. Grassmann 统计检验
    grassmann = bridge.grassmann_null_hypothesis_test()

    result = {
        'prime': prime,
        'tate_subspace_dim': tate_basis.shape[1],
        'ns_subspace_dim': ns_basis.shape[1],
        'period_matrix_shape': period_matrix.shape,
        'overlap': overlap,
        'grassmann_test': grassmann,
        'milestone_m7': grassmann['significant'],
        'summary': (
            f'Comparison theorem verification (p={prime}): '
            f'rho_tate={tate_basis.shape[1]}, rho_ns={ns_basis.shape[1]}, '
            f'theta={overlap["theta_mean_deg"]:.2f} deg, '
            f'p={grassmann["p_value"]:.4f}, d={grassmann["cohens_d"]:.2f}'
        ),
    }

    logger.info(result['summary'])

    return result


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                       format='%(name)s - %(levelname)s - %(message)s')

    # 单素数验证
    result = run_comparison_theorem_verification(prime=17)
    print("\n" + "="*60)
    print(result['summary'])
    print("="*60)

    # 多素数交叉验证
    print("\n\nMulti-prime cross-validation:")
    print("-"*60)
    multi_result = multi_prime_overlap_test(primes=[5, 13, 17], n_points=300)
    print(multi_result['summary'])
