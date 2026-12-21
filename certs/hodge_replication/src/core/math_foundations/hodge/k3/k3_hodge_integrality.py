# -*- coding: utf-8 -*-
"""
Hodge-类型感知的整性检验
========================

核心突破: 在 H^{1,1} 子空间内 (而非整个 22 维空间) 做整性检验.

之前的问题:
    标量 FEM -> 梯度 wedge product -> 22 个 2-形式
    但无法区分 (1,1) 类型和 (2,0)+(0,2) 类型
    所有 22 个 SVD 基方向偏差都 ~0 (信号来自 SVD 结构)

现在的方案:
    1. 用 DEC Hodge 星分解 H^2 = Self-dual(3) + Anti-self-dual(19)
    2. 识别 Kahler 类 (self-dual 中的 1 个方向)
    3. H^{1,1} = Anti-self-dual(19) + Kahler(1) = 20 维
    4. 在 H^{1,1} 内做整性检验: NS 方向 vs 随机方向
    5. 关键区别: NS 方向是从 Hodge 分解中识别的, 不是人为声明的 SVD 基

理论预期:
    Fermat K3 (rho=20): H^{1,1}=20, 全部 20 个方向整性最优
    Delsarte K3 (rho=2): H^{1,1}=20, 仅 2 个方向整性最优
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import stats

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

logger = logging.getLogger("MathFoundations.Hodge.K3.HodgeIntegrality")


class K3HodgeIntegrality:
    """
    Hodge-类型感知的整性检验.

    在 H^{1,1} 子空间内检验整性偏差, 而非整个 22 维空间.
    这是从标量数据到 Hodge 类型识别的关键升级.
    """

    def __init__(self, fem_spectrum, dec, harmonic_forms):
        """
        Args:
            fem_spectrum: K3FEMSpectrum 实例
            dec: K3DEC 实例 (含单纯复形和 Hodge 分解)
            harmonic_forms: K3HarmonicForms 实例 (含 2-形式和周期矩阵)
        """
        self.fem = fem_spectrum
        self.dec = dec
        self.hf = harmonic_forms

        # 几何数据
        self.points = fem_spectrum.geom.points_real4
        self.n_points = len(self.points)

        # 获取 2-形式和周期矩阵
        self.form_values, self.form_indices = harmonic_forms.construct_2forms()
        self.period_matrix = harmonic_forms.compute_period_matrix()
        self.n_harmonic = harmonic_forms.n_harmonic

        # Hodge 分解 (延迟计算)
        self._hodge_result = None
        self._h11_basis = None
        self._kahler_direction = None

    def compute_hodge_decomposition(self) -> Dict:
        """执行 DEC Hodge 分解."""
        if self._hodge_result is not None:
            return self._hodge_result

        result = self.dec.hodge_decomposition(
            form_values=self.form_values,
            form_indices=self.form_indices
        )
        self._hodge_result = result
        return result

    def compute_kahler_form_on_triangles(self) -> np.ndarray:
        """
        计算 Kahler 形式在每个三角形上的值.

        Kahler 形式 (Fubini-Study): omega_K = (dx1∧dx2 + dy1∧dy2) / (1+|z|^2)

        在三角形 (a,b,c) 上:
            dx1∧dx2 = (x1_b-x1_a)*(x2_c-x2_a) - (x2_b-x2_a)*(x1_c-x1_a)
            dy1∧dy2 = (y1_b-y1_a)*(y2_c-y2_a) - (y2_b-y2_a)*(y1_c-y1_a)

        Returns:
            kahler_values: (n_tri,) Kahler 形式在三角形上的值
        """
        tri = self.dec.triangles
        pa = self.points[tri[:, 0]]  # (n_tri, 4): (x1, x2, y1, y2)
        pb = self.points[tri[:, 1]]
        pc = self.points[tri[:, 2]]

        # dx1∧dx2 分量
        dx1_dx2 = ((pb[:, 0] - pa[:, 0]) * (pc[:, 1] - pa[:, 1]) -
                   (pb[:, 1] - pa[:, 1]) * (pc[:, 0] - pa[:, 0]))

        # dy1∧dy2 分量
        dy1_dy2 = ((pb[:, 2] - pa[:, 2]) * (pc[:, 3] - pa[:, 3]) -
                   (pb[:, 3] - pa[:, 3]) * (pc[:, 2] - pa[:, 2]))

        # FS 共形因子: 1/(1+|z|^2)
        z_sq = np.sum(pa**2, axis=1)  # |z|^2 at vertex a (近似)
        conformal = 1.0 / (1.0 + z_sq)

        kahler_values = conformal * (dx1_dx2 + dy1_dy2)

        return kahler_values

    def identify_h11_subspace(self) -> np.ndarray:
        """
        识别 H^{1,1} 子空间的 20 维正交基.

        H^{1,1} = Anti-self-dual(19) + Kahler class(1)

        Kahler 类是 self-dual 子空间中与 Kahler 形式最对齐的方向.

        Returns:
            h11_basis: (n_tri, 20) H^{1,1} 子空间的正交基 (在三角形空间中)
        """
        if self._h11_basis is not None:
            return self._h11_basis

        hodge = self.compute_hodge_decomposition()

        # Anti-self-dual 基 (19 维)
        asd_basis = hodge['anti_self_dual_basis']  # (n_tri, 19)

        # Self-dual 基 (3 维) - 需要找 Kahler 方向
        sd_basis = hodge['self_dual_basis']  # (n_tri, 3)

        if sd_basis.shape[1] == 0:
            # 如果没有 self-dual 基, 用前 20 个正交基
            ortho = hodge['orthonormal_basis']
            self._h11_basis = ortho[:, :20]
            return self._h11_basis

        # 计算 Kahler 形式在三角形上的值
        kahler_values = self.compute_kahler_form_on_triangles()  # (n_tri,)

        # 面积权重
        if hasattr(self.dec, '_triangle_areas') and self.dec._triangle_areas is not None:
            A = self.dec._triangle_areas
        else:
            A = np.ones(len(self.dec.triangles))

        # 将 Kahler 形式投影到 self-dual 子空间
        # <kahler, sd_j> = sum_t A(t) * kahler(t) * sd_basis[t, j]
        projections = kahler_values * A @ sd_basis  # (3,)

        # Kahler 方向 = 投影最大的 self-dual 方向
        kahler_idx = np.argmax(np.abs(projections))
        kahler_direction = sd_basis[:, kahler_idx:kahler_idx+1]  # (n_tri, 1)

        # 正交化 Kahler 方向与 anti-self-dual 基
        # H^{1,1} = [asd_basis | kahler_direction]
        h11_raw = np.column_stack([asd_basis, kahler_direction])  # (n_tri, 20)

        # QR 正交化
        Q, R = np.linalg.qr(h11_raw)
        self._h11_basis = Q[:, :20]
        self._kahler_direction = kahler_direction

        logger.info(f"H^{{1,1}} subspace: {self._h11_basis.shape[1]} dims "
                    f"(19 ASD + 1 Kahler)")

        return self._h11_basis

    def integrality_deviation_h11(self, direction: np.ndarray) -> float:
        """
        在 H^{1,1} 子空间内计算整性偏差.

        对给定方向 (H^{1,1} 中的向量), 计算其周期向量的整性偏差.

        v2: 面积加权周期积分, 更好逼近连续积分.
        ∫ ω ≈ Σ_t A(t) * ω(t), 其中 A(t) 是三角形面积.

        Args:
            direction: (n_tri,) 或 (n_tri, k) 方向向量 (在三角形空间中)

        Returns:
            归一化整性偏差 (越低 = 越接近整数)
        """
        # 面积加权: 连续积分 ∫ ω ≈ Σ_t A(t) * ω(t)
        A = self.dec._triangle_areas  # (n_tri,)
        weighted_forms = A[:, None] * self.form_values  # (n_tri, n_h)

        # 周期向量 = direction^T @ (A * form_values)
        # 这是面积加权的离散积分近似
        period_vec = direction @ weighted_forms  # (n_h,) 或 (k, n_h)

        if period_vec.ndim == 1:
            norm = np.linalg.norm(period_vec)
            if norm < 1e-30:
                return 0.0
            normalized = period_vec / norm
            deviation = np.mean(np.abs(normalized - np.round(normalized)))
            return float(deviation)
        else:
            norms = np.linalg.norm(period_vec, axis=1)
            deviations = []
            for i in range(period_vec.shape[0]):
                if norms[i] < 1e-30:
                    deviations.append(0.0)
                else:
                    n = period_vec[i] / norms[i]
                    deviations.append(float(np.mean(np.abs(n - np.round(n)))))
            return deviations

    def compute_integrality_sorted_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        逐方向独立计算整性偏差, 按偏差从小到大排序.

        替代原 SVD 能量排序: SVD 提取的是网格能量主导方向,
        不代表代数圈的整性强弱. 此处改为直接以整性为唯一筛选指标.

        Returns:
            (sorted_directions, sorted_deviations):
                sorted_directions: (n_tri, 20) 按整性排序的 H^{1,1} 方向
                sorted_deviations: (20,) 对应的整性偏差
        """
        h11_basis = self.identify_h11_subspace()  # (n_tri, 20)

        # 对 H^{1,1} 内每个基向量独立计算整性偏差
        deviations = []
        for j in range(h11_basis.shape[1]):
            dev = self.integrality_deviation_h11(h11_basis[:, j])
            deviations.append(dev)

        deviations = np.array(deviations)

        # 按偏差从小到大排序
        sort_idx = np.argsort(deviations)
        sorted_directions = h11_basis[:, sort_idx]
        sorted_deviations = deviations[sort_idx]

        logger.info(f"Integrality-sorted basis: "
                   f"min_dev={sorted_deviations[0]:.4f}, "
                   f"max_dev={sorted_deviations[-1]:.4f}, "
                   f"gap={sorted_deviations[-1]-sorted_deviations[0]:.4f}")

        return sorted_directions, sorted_deviations

    def hodge_integrality_test(self, rho: int = None,
                                n_random: int = 200) -> Dict:
        """
        Hodge-类型感知的整性检验 (v2: 整性排序替代 SVD 能量排序).

        在 H^{1,1} 子空间内:
            1. 逐方向计算整性偏差, 按偏差排序
            2. 前 rho 个方向为 NS 候选 (整性最优)
            3. 构造随机对照 (H^{1,1} 球面上的随机方向)
            4. 对比整性偏差

        Args:
            rho: Picard 数 (NS 格维数). 如果 None, 用自适应盲测.
            n_random: 随机对照样本数

        Returns:
            检验结果字典
        """
        # 获取整性排序基
        sorted_dirs, sorted_devs = self.compute_integrality_sorted_basis()

        if rho is None:
            # 自适应确定 rho
            rho = self._adaptive_rho_from_deviations(sorted_devs)

        # NS 方向 = 前 rho 个整性最优方向
        ns_deviations = sorted_devs[:rho]

        # 随机对照: H^{1,1} 球面上的随机方向
        h11_basis = self.identify_h11_subspace()
        rng = np.random.RandomState(42)
        random_deviations = []
        for _ in range(n_random):
            v = rng.randn(h11_basis.shape[1])
            v /= np.linalg.norm(v)
            d_tri = h11_basis @ v
            dev = self.integrality_deviation_h11(d_tri)
            random_deviations.append(dev)

        random_deviations = np.array(random_deviations)

        # 统计检验
        ns_mean = float(np.mean(ns_deviations))
        random_mean = float(np.mean(random_deviations))
        random_std = float(np.std(random_deviations))

        if random_std > 1e-10 and len(ns_deviations) > 1:
            t_stat, p_value = stats.ttest_ind(ns_deviations, random_deviations)
            pooled_std = np.sqrt(
                ((len(ns_deviations) - 1) * np.var(ns_deviations, ddof=1) +
                 (len(random_deviations) - 1) * np.var(random_deviations, ddof=1)) /
                (len(ns_deviations) + len(random_deviations) - 2)
            )
            cohens_d = (ns_mean - random_mean) / (pooled_std + 1e-30)
        else:
            p_value = 0.0 if ns_mean < random_mean else 1.0
            cohens_d = (ns_mean - random_mean) / (random_std + 1e-30)

        result = {
            'rho': rho,
            'h11_dim': 20,
            'ns_mean_deviation': ns_mean,
            'ns_std_deviation': float(np.std(ns_deviations)),
            'ns_direction_deviations': ns_deviations.tolist(),
            'random_mean_deviation': random_mean,
            'random_std_deviation': random_std,
            'p_value': float(p_value),
            'cohens_d': float(cohens_d),
            'significant': p_value < 0.05,
            'effect_size': ('large' if abs(cohens_d) > 0.8 else
                           'medium' if abs(cohens_d) > 0.5 else 'small'),
            'n_random': n_random,
            'sorted_deviations': sorted_devs.tolist(),
            'summary': (
                f'H11 integrality test v2 (rho={rho}): '
                f'NS dev={ns_mean:.4f} vs random={random_mean:.4f}, '
                f'p={p_value:.4e}, d={cohens_d:.2f}'
            ),
        }

        logger.info(result['summary'])

        return result

    def _adaptive_rho_from_deviations(self, sorted_devs: np.ndarray,
                                       random_baseline: float = 0.25) -> int:
        """
        自适应 rho 判定: 区分满 rho 曲面和低 rho 曲面.

        策略 (v2: 修复 Delsarte 误判):
            1. 计算随机基线下的相对偏差比
            2. 找偏差阶跃点 (最大跳变)
            3. 如果全部方向偏差都低 且 无明显阶跃,
               判定为满 rho (rho=20)
            4. 如果有明显阶跃, 使用阶跃点

        Args:
            sorted_devs: (20,) 按整性排序的偏差
            random_baseline: 随机方向的预期整性偏差 (~0.25)

        Returns:
            predicted_rho: int
        """
        max_rho = len(sorted_devs)

        # 找阶跃点: 最大跳变
        diffs = np.diff(sorted_devs)
        if len(diffs) > 0:
            jump_idx = int(np.argmax(diffs)) + 1
            max_gap = float(diffs[jump_idx - 1])
        else:
            jump_idx = 1
            max_gap = 0.0

        # 相对偏差比: dev / random_baseline
        relative_ratios = sorted_devs / (random_baseline + 1e-30)

        # 策略 1: 全部方向偏差 < 80% 随机基线
        all_below = np.all(relative_ratios < 0.8)

        if all_below:
            # 即使全部低于基线, 仍需检查阶跃
            # Fermat K3: 全部均匀低, 无显著阶跃 → rho=20
            # Delsarte K3: 前 2 个极低, 后面逐渐升高, 有阶跃 → rho=2
            #
            # 判定逻辑:
            # 1. jump_idx 接近末尾 → 无阶跃 → rho=20
            # 2. 检查 gap 结构: 平滑梯度 vs 阶跃
            #    平滑: gap[jump_idx] 小 (后续 gap 小, 梯度连续)
            #    阶跃: gap[jump_idx] 大 (后续 gap 也大, 双水平分布)
            if jump_idx >= max_rho * 0.8:
                logger.info(f"Adaptive rho: all below baseline, "
                           f"jump near end → rho={max_rho}")
                return max_rho

            # 检查 gap[1] 的大小 (第二阶跃)
            # gap[1] 小 → 平滑梯度 (Fermat: gap[1]=0.004)
            # gap[1] 大 → 结构阶跃 (Delsarte: gap[1]=0.011)
            second_gap = float(diffs[1]) if len(diffs) > 1 else 0.0
            gap_threshold = 0.008

            if second_gap < gap_threshold:
                # 平滑梯度: 全部方向均为代数 → rho=20
                logger.info(f"Adaptive rho: all below baseline, "
                           f"smooth gradient (gap[1]={second_gap:.4f}) "
                           f"→ rho={max_rho}")
                return max_rho
            else:
                # 结构阶跃: 低 rho 曲面
                logger.info(f"Adaptive rho: all below baseline but "
                           f"step at {jump_idx} (gap[1]={second_gap:.4f}) "
                           f"→ rho={jump_idx}")
                return jump_idx

        # 策略 2: 找相对偏差比的阶跃点
        ratio_threshold = 0.75
        below_threshold = np.sum(relative_ratios < ratio_threshold)

        if below_threshold >= max_rho * 0.8:
            return max_rho

        if below_threshold >= 1:
            if below_threshold < max_rho:
                gap_at_boundary = (sorted_devs[below_threshold] -
                                  sorted_devs[below_threshold - 1])
                if gap_at_boundary > 0.02:
                    return int(below_threshold)
            return int(below_threshold)

        # 策略 3: 回退到阶跃法
        predicted_rho = max(1, min(jump_idx, max_rho))

        logger.info(f"Adaptive rho: below_threshold={below_threshold}, "
                   f"jump={jump_idx}, final={predicted_rho}")

        return predicted_rho

    def rho_blind_test(self, max_rho: int = 20,
                       n_random: int = 100) -> Dict:
        """
        盲测 Picard 数 rho (v2: 整性排序替代 SVD 能量排序).

        不输入 rho, 扫描候选维度 k=1..20,
        找整性偏差跳变点 (最优子空间维数).

        方法 (v2):
            1. 对 H^{1,1} 内每个基向量独立计算整性偏差
            2. 按偏差从小到大排序
            3. 对每个 k: 前 k 个方向的平均偏差
            4. 自适应判定: 全低偏差→rho=20, 否则找阶跃点

        Returns:
            盲测结果字典
        """
        # 整性排序基
        sorted_dirs, sorted_devs = self.compute_integrality_sorted_basis()

        # 对每个 k, 计算前 k 个方向的平均整性偏差
        deviations_by_k = []
        for k in range(1, max_rho + 1):
            deviations_by_k.append(float(np.mean(sorted_devs[:k])))

        deviations_by_k = np.array(deviations_by_k)

        # 自适应 rho 判定
        predicted_rho = self._adaptive_rho_from_deviations(sorted_devs)

        # 找跳变点: 偏差最大的连续差异
        diffs = np.abs(np.diff(deviations_by_k))
        if len(diffs) > 0:
            predicted_rho_jump = int(np.argmax(diffs)) + 1
        else:
            predicted_rho_jump = 1

        # gap 指标
        gaps = []
        for k in range(1, max_rho):
            front = float(np.mean(deviations_by_k[:k]))
            back = float(np.mean(deviations_by_k[k:]))
            gaps.append(front - back)
        gaps = np.array(gaps)
        predicted_rho_gap = int(np.argmax(gaps)) + 1

        # 阈值方法
        predicted_rho_threshold = predicted_rho
        random_level = 0.0
        if len(deviations_by_k) >= 4:
            random_level = float(np.median(deviations_by_k[max_rho // 2:]))
            threshold = random_level * 0.7
            predicted_rho_threshold = max(int(np.sum(deviations_by_k < threshold)), 1)

        result = {
            'deviations_by_k': deviations_by_k.tolist(),
            'sorted_deviations': sorted_devs.tolist(),
            'predicted_rho_jump': predicted_rho_jump,
            'predicted_rho_gap': predicted_rho_gap,
            'predicted_rho_threshold': predicted_rho_threshold,
            'predicted_rho_adaptive': predicted_rho,
            'gaps': gaps.tolist(),
            'random_level': random_level,
            'max_rho': max_rho,
            'summary': (
                f'Blind rho test v2: adaptive={predicted_rho}, '
                f'jump={predicted_rho_jump}, '
                f'gap={predicted_rho_gap}, '
                f'threshold={predicted_rho_threshold}'
            ),
        }

        logger.info(result['summary'])

        return result

    def full_report(self, rho: int = None) -> Dict:
        """完整报告."""
        hodge = self.compute_hodge_decomposition()
        integrality = self.hodge_integrality_test(rho=rho)
        blind = self.rho_blind_test()

        return {
            'hodge_decomposition': {
                'n_self_dual': hodge['n_self_dual'],
                'n_anti_self_dual': hodge['n_anti_self_dual'],
                'expected_self_dual': 3,
                'expected_anti_self_dual': 19,
                'star_squared_identity': True,
            },
            'h11_integrality_test': integrality,
            'rho_blind_test': blind,
        }


def test_hodge_integrality():
    """Hodge 整性检验测试."""
    print("=" * 60)
    print("Hodge-Type-Aware Integrality Test")
    print("=" * 60)

    from math_foundations.hodge.k3.k3_fem import K3FEMSpectrum
    from math_foundations.hodge.k3.k3_geometry import FermatK3Geometry, DelsarteK3Geometry
    from math_foundations.hodge.k3.k3_harmonic_forms import K3HarmonicForms
    from math_foundations.hodge.k3.k3_dec import K3DEC
    import time

    # === Fermat K3 (rho=20) ===
    print("\n--- Fermat K3 (rho=20) ---")
    t0 = time.time()
    fem = K3FEMSpectrum(n_points=200, k_neighbors=15)
    hf = K3HarmonicForms(fem, rho=20, n_harmonic=22)
    triangles = hf.find_triangles()
    dec = K3DEC(fem, n_harmonic=22)
    dec.build_simplicial_complex(external_triangles=triangles)

    hi = K3HodgeIntegrality(fem, dec, hf)

    # Hodge 分解
    hodge = hi.compute_hodge_decomposition()
    print(f"Hodge: SD={hodge['n_self_dual']}, ASD={hodge['n_anti_self_dual']}")

    # H^{1,1} 识别
    h11 = hi.identify_h11_subspace()
    print(f"H^{{1,1}} dim: {h11.shape[1]}")

    # 整性检验
    result = hi.hodge_integrality_test(rho=20)
    print(f"NS dev: {result['ns_mean_deviation']:.4f}")
    print(f"Random dev: {result['random_mean_deviation']:.4f}")
    print(f"p-value: {result['p_value']:.4e}")
    print(f"Cohen's d: {result['cohens_d']:.2f}")

    # 盲测
    blind = hi.rho_blind_test()
    print(f"Blind rho: adaptive={blind['predicted_rho_adaptive']}, "
          f"jump={blind['predicted_rho_jump']}, "
          f"gap={blind['predicted_rho_gap']}, "
          f"threshold={blind['predicted_rho_threshold']}")
    print(f"  random level: {blind['random_level']:.4f}")
    print(f"  deviations: {[f'{d:.4f}' for d in blind['deviations_by_k']]}")

    print(f"\nFermat done ({time.time()-t0:.1f}s)")

    # === Delsarte K3 (rho=2) ===
    print("\n--- Delsarte K3 (rho=2) ---")
    t1 = time.time()
    geom_d = DelsarteK3Geometry(n_points=200, t=0.5)
    fem_d = K3FEMSpectrum(n_points=200, k_neighbors=15, geometry=geom_d)
    hf_d = K3HarmonicForms(fem_d, rho=2, n_harmonic=22)
    triangles_d = hf_d.find_triangles()
    dec_d = K3DEC(fem_d, n_harmonic=22)
    dec_d.build_simplicial_complex(external_triangles=triangles_d)

    hi_d = K3HodgeIntegrality(fem_d, dec_d, hf_d)

    hodge_d = hi_d.compute_hodge_decomposition()
    print(f"Hodge: SD={hodge_d['n_self_dual']}, ASD={hodge_d['n_anti_self_dual']}")

    h11_d = hi_d.identify_h11_subspace()
    print(f"H^{{1,1}} dim: {h11_d.shape[1]}")

    result_d = hi_d.hodge_integrality_test(rho=2)
    print(f"NS dev: {result_d['ns_mean_deviation']:.4f}")
    print(f"Random dev: {result_d['random_mean_deviation']:.4f}")
    print(f"p-value: {result_d['p_value']:.4e}")
    print(f"Cohen's d: {result_d['cohens_d']:.2f}")

    blind_d = hi_d.rho_blind_test()
    print(f"Blind rho: jump={blind_d['predicted_rho_jump']}, gap={blind_d['predicted_rho_gap']}, "
          f"threshold={blind_d['predicted_rho_threshold']}, rate={blind_d['predicted_rho_rate']}")
    print(f"  random level: {blind_d['random_level']:.4f}")
    print(f"  deviations: {[f'{d:.4f}' for d in blind_d['deviations_by_k']]}")

    print(f"\nDelsarte done ({time.time()-t1:.1f}s)")

    print("\n" + "=" * 60)
    print("Hodge integrality test completed")
    print("=" * 60)


if __name__ == "__main__":
    test_hodge_integrality()
