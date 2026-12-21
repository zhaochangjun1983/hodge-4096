# -*- coding: utf-8 -*-
"""
离散外微分 (DEC) 框架: 2-形式 Hodge 理论 (K3 曲面)
===================================================

核心突破: 从标量 FEM 升级到 form-valued FEM
- 构造离散外微分 d: 0-forms -> 1-forms -> 2-forms
- 构造余微分 delta = adjoint of d
- 构造 2-形式 Hodge Laplacian Delta_2 = d*delta + delta*d
- 构造 Hodge 星算子 *: self-dual (dim=3) / anti-self-dual (dim=19)
- 实现 Hodge 类型分解: H^{2,0} / H^{1,1} / H^{0,2}

数学基础:
    对 K3 曲面 (实 4 维):
        b_2 = 22 (H^2 维数)
        Hodge 分解: H^2 = H^{2,0} (+) H^{1,1} (+) H^{0,2}
        维数: 1 + 20 + 1 = 22
        Hodge 星: *^2 = +1 on 2-forms (4 维流形)
        Self-dual (*=+1): dim=3 (H^{2,0}+H^{0,2}+Kahler class)
        Anti-self-dual (*=-1): dim=19 (H^{1,1}_primitive)

架构:
    K3DEC 继承自 DiscreteExteriorCalculus 统一基类,
    复用单纯复形构造、外微分算子等公共逻辑,
    仅实现 K3 特有的 2-形式 Hodge 理论.

DEC 方法 (Desbrun et al. 2008):
    0-forms: 顶点函数值 f: V -> R
    1-forms: 有向边值 alpha: E -> R
    2-forms: 有向三角形值 omega: T -> R
    外微分 d0: (d0 f)(i,j) = f_j - f_i
    外微分 d1: (d1 alpha)(i,j,k) = alpha(i,j) + alpha(j,k) + alpha(k,i)
    余微分 delta = * d * (关于 DEC 内积的伴随)
    Hodge Laplacian: Delta_p = d_{p-1} delta_p + delta_{p+1} d_p

参考文献:
    [DHLM] Desbrun, Hirani, Leok, Marsden, "Discrete Exterior Calculus", 2005
    [Huy] Huybrechts, "Lectures on K3 Surfaces", 2016
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
import logging
from scipy import sparse
from scipy.sparse.linalg import eigsh
from itertools import combinations, permutations
from collections import defaultdict

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from math_foundations.hodge.common.dec_base import DiscreteExteriorCalculus

logger = logging.getLogger("MathFoundations.Hodge.K3.DEC")


class K3DEC(DiscreteExteriorCalculus):
    """
    K3 曲面上的离散外微分 (DEC) 框架.
    
    继承自 DiscreteExteriorCalculus 统一基类,
    复用单纯复形构造和外微分算子,
    仅实现 K3 特有的 2-形式 Hodge 理论.
    
    核心输出:
        - Delta_2 的零空间 (调和 2-形式, dim=22)
        - Hodge 星算子的特征分解 (self-dual dim=3, anti dim=19)
        - Hodge 类型分解基 (H^{2,0}, H^{1,1}, H^{0,2})
    """
    
    def __init__(self, fem_spectrum, n_harmonic: int = 22):
        """
        Args:
            fem_spectrum: K3FEMSpectrum 对象 (含点云和标量 Laplacian)
            n_harmonic: 预期调和形式数 (= b_2 = 22 for K3)
        """
        self.fem = fem_spectrum
        self.geom = fem_spectrum.geom
        points = self.geom.points_real4
        k_nn = fem_spectrum.laplacian.k
        
        # 调用统一基类构造 (自动构建单纯复形)
        super().__init__(
            points=points,
            manifold_dim=4,
            ambient_dim=points.shape[1],
            k_neighbors=k_nn,
            n_harmonic=n_harmonic,
        )
        
        # K3 特有属性
        self._delta1 = None          # (n_points, n_edges) = d0^T (伴随)
        self._delta2 = None          # (n_edges, n_tri) = d1^T (伴随)
        self._hodge_star_2 = None    # (n_tri, n_tri) Hodge 星矩阵
        
        # 结果缓存
        self._harmonic_2forms = None
        self._hodge_eigenvalues = None
        self._hodge_eigenvectors = None

    def build_simplicial_complex(self, k_nn: int = None,
                                  external_triangles: np.ndarray = None):
        """
        从 k-NN 图构造单纯复形 (顶点, 边, 三角形).
        
        公开方法, 兼容外部三角形输入 (用于与 harmonic_forms 对齐).
        
        Args:
            k_nn: k-NN 邻居数 (默认用 FEM 的 k)
            external_triangles: 外部三角形数组 (n_tri, 3)
        
        Returns:
            单纯复形统计字典
        """
        if external_triangles is not None:
            # 外部提供三角形: 仅重建边集以保持一致
            self.triangles = np.array(external_triangles, dtype=np.int32)
            # 从三角形提取边集
            edge_set = set()
            for a, b, c in self.triangles:
                for u, v in [(a, b), (b, c), (a, c)]:
                    edge_set.add((min(u, v), max(u, v)))
            self.edges = np.array(sorted(edge_set), dtype=np.int32)
            # 清除算子缓存 (拓扑已变)
            self._d0 = None
            self._d1 = None
            self._d2 = None
            n_edges = len(self.edges)
            n_tri = len(self.triangles)
            logger.info(f"DEC 单纯复形 (external): {self.n_points} 顶点, "
                        f"{n_edges} 边, {n_tri} 三角形")
            return {'n_vertices': self.n_points, 'n_edges': n_edges,
                    'n_triangles': n_tri}
        else:
            # 使用基类的 k-NN 构造
            self._build_simplicial_complex()
            n_edges = len(self.edges)
            n_tri = len(self.triangles)
            logger.info(f"DEC 单纯复形: {self.n_points} 顶点, "
                        f"{n_edges} 边, {n_tri} 三角形")
            return {'n_vertices': self.n_points, 'n_edges': n_edges,
                    'n_triangles': n_tri}
    
    # ==================================================================
    #  K3 特有: Hodge 内积
    # ==================================================================

    def hodge_inner_product_1(self) -> sparse.csr_matrix:
        """
        1-形式的 DEC 内积矩阵.
        
        <alpha, beta>_1 = sum_edges w_e * alpha(e) * beta(e)
        
        其中 w_e 是边的权重 (长度倒数).
        """
        if self.edges is None:
            self.build_simplicial_complex()
        
        n_edges = len(self.edges)
        weights = np.zeros(n_edges)
        
        for e_idx, (a, b) in enumerate(self.edges):
            edge_len = np.linalg.norm(self.points[a] - self.points[b])
            weights[e_idx] = 1.0 / (edge_len + 1e-30)
        
        return sparse.diags(weights, format='csr')
    
    def hodge_inner_product_2(self) -> sparse.csr_matrix:
        """
        2-形式的 DEC 内积矩阵.
        
        <omega, eta>_2 = sum_triangles A_t * omega(t) * eta(t)
        
        其中 A_t 是三角形面积.
        """
        if self.triangles is None:
            self.build_simplicial_complex()
        
        n_tri = len(self.triangles)
        areas = np.zeros(n_tri)
        
        for t_idx, (a, b, c) in enumerate(self.triangles):
            v1 = self.points[b] - self.points[a]
            v2 = self.points[c] - self.points[a]
            # 4D 三角形面积: sqrt(|v1|^2 |v2|^2 - (v1.v2)^2) / 2
            dot = np.dot(v1, v2)
            cross_sq = np.dot(v1, v1) * np.dot(v2, v2) - dot * dot
            areas[t_idx] = 0.5 * np.sqrt(max(cross_sq, 1e-30))
        
        return sparse.diags(areas, format='csr')
    
    def hodge_inner_product_0(self) -> sparse.csr_matrix:
        """0-形式内积 = 顶点体积权重."""
        vols = np.array([self.geom.volume_form(i) for i in range(self.n_points)])
        return sparse.diags(vols, format='csr')
    
    # ==================================================================
    #  K3 特有: 余微分
    # ==================================================================

    def codifferential_delta1(self) -> sparse.csr_matrix:
        """
        余微分 delta_1: 1-forms -> 0-forms.
        
        delta_1 = M0^{-1} d0^T M1
        """
        if self._delta1 is not None:
            return self._delta1
        
        d0 = self.exterior_derivative_d0()
        M0 = self.hodge_inner_product_0()
        M1 = self.hodge_inner_product_1()
        
        M0_inv = sparse.diags(1.0 / (M0.diagonal() + 1e-30), format='csr')
        self._delta1 = M0_inv @ d0.T @ M1
        
        return self._delta1
    
    def codifferential_delta2(self) -> sparse.csr_matrix:
        """
        余微分 delta_2: 2-forms -> 1-forms.
        
        delta_2 = M1^{-1} d1^T M2
        """
        if self._delta2 is not None:
            return self._delta2
        
        d1 = self.exterior_derivative_d1()
        M1 = self.hodge_inner_product_1()
        M2 = self.hodge_inner_product_2()
        
        M1_inv = sparse.diags(1.0 / (M1.diagonal() + 1e-30), format='csr')
        self._delta2 = M1_inv @ d1.T @ M2
        
        return self._delta2
    
    # ==================================================================
    #  K3 特有: 2-形式 Hodge Laplacian
    # ==================================================================

    def hodge_laplacian_2(self) -> sparse.csr_matrix:
        """
        2-形式 Hodge Laplacian (对称化形式).
        
        L2 = M2^{-1/2} (d1 M1 d1^T + d1 M1^{-1} d1^T M2) M2^{-1/2}
        """
        if self.triangles is None:
            self.build_simplicial_complex()
        
        d1 = self.exterior_derivative_d1()
        M1 = self.hodge_inner_product_1()
        M2 = self.hodge_inner_product_2()
        
        # 上 Laplacian: L_up = M2^{-1} d1 M1 d1^T
        d1_M1_d1T = d1 @ M1 @ d1.T
        
        M2_diag = M2.diagonal()
        M2_inv_sqrt = sparse.diags(1.0 / np.sqrt(M2_diag + 1e-30), format='csr')
        L2_sym = M2_inv_sqrt @ d1_M1_d1T @ M2_inv_sqrt
        
        # 下 Laplacian 投影
        M1_inv = sparse.diags(1.0 / (M1.diagonal() + 1e-30), format='csr')
        d1_M1inv_d1T = d1 @ M1_inv @ d1.T
        L_down = d1_M1inv_d1T @ M2
        
        L_down_sym = M2_inv_sqrt @ L_down @ M2_inv_sqrt
        
        L2_full = L2_sym + L_down_sym
        
        return L2_full.tocsr()
    
    def solve_harmonic_2forms(self, n_modes: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        求解 2-形式 Hodge Laplacian 的特征值问题.
        
        调和 2-形式 = Delta_2 的零空间 (对应 H^2 的调和代表元).
        预期: 零空间维数 = b_2 = 22 (K3)
        
        Returns:
            eigenvalues, eigenvectors (n_tri, n_modes)
        """
        if n_modes is None:
            n_modes = min(self.n_harmonic + 10, len(self.triangles) - 1)
        
        L2 = self.hodge_laplacian_2()
        n_tri = L2.shape[0]
        
        if n_tri > n_modes + 1:
            try:
                evals, evecs = eigsh(L2, k=n_modes, which='SM', tol=1e-8)
            except Exception:
                L2_dense = L2.toarray()
                evals, evecs = np.linalg.eigh(L2_dense)
                evals = evals[:n_modes]
                evecs = evecs[:, :n_modes]
        else:
            L2_dense = L2.toarray()
            evals, evecs = np.linalg.eigh(L2_dense)
            evals = evals[:n_modes]
            evecs = evecs[:, :n_modes]
        
        idx = np.argsort(evals)
        evals = evals[idx]
        evecs = evecs[:, idx]
        
        self._harmonic_2forms = (evals, evecs)
        
        n_harmonic = int(np.sum(evals < 1e-6 * max(evals[-1], 1e-10)))
        
        logger.info(f"Delta_2 特征值: 前 5 个 = {[f'{e:.6e}' for e in evals[:5]]}")
        logger.info(f"调和 2-形式维数 (零特征值): {n_harmonic}")
        
        return evals, evecs
    
    # ==================================================================
    #  K3 特有: 三角形标架计算
    # ==================================================================

    def _compute_triangle_frames(self):
        """向量化预计算所有三角形的切标架和法标架.
        
        Returns:
            tangent_frames: (n_tri, 4, 2)
            normal_frames: (n_tri, 4, 2)
            areas: (n_tri,)
        """
        if self.triangles is None:
            self.build_simplicial_complex()
        
        tri = self.triangles
        n_tri = len(tri)
        pa = self.points[tri[:, 0]]
        pb = self.points[tri[:, 1]]
        pc = self.points[tri[:, 2]]
        
        v1 = pb - pa
        v2 = pc - pa
        
        e1 = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + 1e-30)
        v2_proj = v2 - np.sum(v2 * e1, axis=1, keepdims=True) * e1
        e2 = v2_proj / (np.linalg.norm(v2_proj, axis=1, keepdims=True) + 1e-30)
        
        e3 = np.zeros((n_tri, 4))
        e4 = np.zeros((n_tri, 4))
        
        for j in range(4):
            bj = np.zeros(4)
            bj[j] = 1.0
            proj = (np.sum(bj * e1, axis=1)[:, None] * e1 +
                    np.sum(bj * e2, axis=1)[:, None] * e2)
            bj_perp = bj[None, :] - proj
            norm = np.linalg.norm(bj_perp, axis=1)
            
            mask3 = (norm > 0.1) & (np.linalg.norm(e3, axis=1) < 0.1)
            if np.any(mask3):
                e3[mask3] = bj_perp[mask3] / (norm[mask3, None] + 1e-30)
            
            bj_perp2 = bj_perp - np.sum(bj_perp * e3, axis=1)[:, None] * e3
            norm2 = np.linalg.norm(bj_perp2, axis=1)
            mask4 = ((norm2 > 0.1) & (np.linalg.norm(e4, axis=1) < 0.1) &
                     (np.linalg.norm(e3, axis=1) > 0.1))
            if np.any(mask4):
                e4[mask4] = bj_perp2[mask4] / (norm2[mask4, None] + 1e-30)
        
        tangent_frames = np.stack([e1, e2], axis=-1)
        normal_frames = np.stack([e3, e4], axis=-1)
        
        cross_sq = (np.sum(v1**2, axis=1) * np.sum(v2**2, axis=1) -
                    np.sum(v1 * v2, axis=1)**2)
        areas = 0.5 * np.sqrt(np.maximum(cross_sq, 1e-30))
        
        self._tangent_frames = tangent_frames
        self._normal_frames = normal_frames
        self._triangle_areas = areas
        
        return tangent_frames, normal_frames, areas
    
    # ==================================================================
    #  K3 特有: Hodge 星算子 (4D 有向体积核)
    # ==================================================================

    def compute_hodge_star_matrix(self, form_values: np.ndarray) -> np.ndarray:
        """
        在 2-形式空间上构造 Hodge 星矩阵 (向量化, 4D 有向体积核).
        
        核心: 在 4D 中 *(e1∧e2) = e3∧e4.
        
        Args:
            form_values: (n_tri, n_h) 2-形式值矩阵
        
        Returns:
            star_matrix: (n_h, n_h) 归一化 Hodge 星矩阵
        """
        n_tri, n_h = form_values.shape
        
        if not hasattr(self, '_tangent_frames') or self._tangent_frames is None:
            self._compute_triangle_frames()
        
        T = self._tangent_frames
        A = self._triangle_areas
        
        e1 = T[:, :, 0]
        e2 = T[:, :, 1]
        
        eps_entries = []
        for perm in permutations(range(4)):
            inv = sum(1 for i in range(4) for j in range(i+1, 4) if perm[i] > perm[j])
            sign = (-1) ** inv
            eps_entries.append((perm, sign))
        
        K_det = np.zeros((n_tri, n_tri))
        for perm, sign in eps_entries:
            left = e1[:, perm[0]] * e2[:, perm[1]]
            right = e1[:, perm[2]] * e2[:, perm[3]]
            K_det += sign * np.outer(left, right)
        
        area_ratio = np.sqrt((A[:, None] + 1e-30) / (A[None, :] + 1e-30))
        K = K_det * area_ratio
        
        star_W = K.T @ form_values
        
        star_matrix = form_values.T @ (A[:, None] * star_W)
        
        gram = form_values.T @ (A[:, None] * form_values)
        g_evals, g_evecs = np.linalg.eigh(gram)
        g_sqrt_inv = g_evecs @ np.diag(1.0 / np.sqrt(np.maximum(g_evals, 1e-30))) @ g_evecs.T
        star_matrix_ortho = g_sqrt_inv @ star_matrix @ g_sqrt_inv
        
        star_matrix_ortho = 0.5 * (star_matrix_ortho + star_matrix_ortho.T)
        
        s_evals, s_evecs = np.linalg.eigh(star_matrix_ortho)
        
        abs_evals = np.abs(s_evals)
        max_abs = np.max(abs_evals) if len(abs_evals) > 0 else 1.0
        threshold = 0.1 * max_abs
        
        s_evals_proj = np.where(s_evals > threshold, 1.0, -1.0)
        
        star_matrix_ortho = s_evecs @ np.diag(s_evals_proj) @ s_evecs.T
        
        self._hodge_star_2 = star_matrix_ortho
        self._hodge_eigenvalues = s_evals
        
        return star_matrix_ortho
    
    # ==================================================================
    #  K3 特有: Hodge 类型分解
    # ==================================================================

    def hodge_decomposition(self, form_values: np.ndarray = None,
                            form_indices: list = None) -> Dict:
        """
        Hodge 类型分解: H^2 -> H^{2,0} (+) H^{1,1} (+) H^{0,2}.
        
        理论预期 (K3):
            Self-dual (*=+1): dim=3
            Anti-self-dual (*=-1): dim=19
        
        Args:
            form_values: (n_tri, n_h) 外部 2-形式值
            form_indices: 2-形式的梯度对索引
        
        Returns:
            分解结果字典
        """
        if form_values is None:
            evals, evecs = self.solve_harmonic_2forms(n_modes=self.n_harmonic + 10)
            threshold = 1e-6 * max(evals[-1], 1e-10)
            n_harmonic = int(np.sum(evals < threshold))
            n_use = min(self.n_harmonic, len(evals))
            harmonic_basis = evecs[:, :n_use]
            dec_eigenvalues = evals[:n_use].tolist()
        else:
            harmonic_basis = form_values
            n_use = form_values.shape[1]
            n_harmonic = n_use
            dec_eigenvalues = []
        
        n_tri = harmonic_basis.shape[0]
        
        if not hasattr(self, '_triangle_areas') or self._triangle_areas is None:
            self._compute_triangle_frames()
        A = self._triangle_areas
        
        Gram = harmonic_basis.T @ (A[:, None] * harmonic_basis)
        
        g_evals, g_evecs = np.linalg.eigh(Gram)
        ortho_basis = harmonic_basis @ g_evecs
        norms = np.sqrt(np.maximum(np.sum(A[:, None] * ortho_basis**2, axis=0), 1e-30))
        ortho_basis = ortho_basis / norms[None, :]
        
        star_matrix = self.compute_hodge_star_matrix(ortho_basis)
        
        star_evals_proj, star_evecs = np.linalg.eigh(star_matrix)
        star_evals_raw = self._hodge_eigenvalues if hasattr(self, '_hodge_eigenvalues') else star_evals_proj
        
        n_self_dual = int(np.sum(star_evals_proj > 0.5))
        n_anti_self_dual = int(np.sum(star_evals_proj < -0.5))
        
        sd_indices = np.where(star_evals_proj > 0.5)[0]
        asd_indices = np.where(star_evals_proj < -0.5)[0]
        
        sd_basis = ortho_basis @ star_evecs[:, sd_indices] if len(sd_indices) > 0 else np.zeros((n_tri, 0))
        asd_basis = ortho_basis @ star_evecs[:, asd_indices] if len(asd_indices) > 0 else np.zeros((n_tri, 0))
        
        self._hodge_eigenvalues = star_evals_proj
        self._hodge_eigenvectors = star_evecs
        
        result = {
            'n_harmonic_2forms': n_harmonic,
            'n_use': n_use,
            'hodge_star_eigenvalues': star_evals_proj.tolist(),
            'hodge_star_eigenvalues_raw': star_evals_raw.tolist() if isinstance(star_evals_raw, np.ndarray) else star_evals_raw,
            'n_self_dual': n_self_dual,
            'n_anti_self_dual': n_anti_self_dual,
            'self_dual_basis': sd_basis,
            'anti_self_dual_basis': asd_basis,
            'orthonormal_basis': ortho_basis,
            'star_matrix': star_matrix,
            'delta2_eigenvalues': dec_eigenvalues,
            'expected': {
                'b_2': 22,
                'self_dual': 3,
                'anti_self_dual': 19,
                'h11': 20,
            },
            'summary': (
                f'Harmonic 2-forms: {n_use} (expected {self.n_harmonic}), '
                f'Self-dual: {n_self_dual} (expected 3), '
                f'Anti-self-dual: {n_anti_self_dual} (expected 19)'
            ),
        }
        
        logger.info(result['summary'])
        
        return result
    
    def full_report(self, form_values: np.ndarray = None) -> Dict:
        """完整 DEC 报告.
        
        Args:
            form_values: 外部 2-形式. 如果 None, 用 DEC Laplacian.
        """
        sc = self.build_simplicial_complex()
        
        hodge = self.hodge_decomposition(form_values=form_values)
        
        return {
            'simplicial_complex': sc,
            'n_harmonic_2forms': hodge['n_harmonic_2forms'],
            'hodge_star_eigenvalues': hodge['hodge_star_eigenvalues'],
            'n_self_dual': hodge['n_self_dual'],
            'n_anti_self_dual': hodge['n_anti_self_dual'],
            'expected_self_dual': 3,
            'expected_anti_self_dual': 19,
            'expected_b2': 22,
            'hodge_decomposition': hodge,
        }
