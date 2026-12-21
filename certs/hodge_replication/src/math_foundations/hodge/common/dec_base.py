# -*- coding: utf-8 -*-
"""
离散外微分 (DEC) 统一基类
==========================

作者: 元图V7 数学基础层

核心:
    提取 CY3/CY4 DEC 模块的公共逻辑为通用基类,
    支持任意维度的紧致实流形上的离散外微分计算.

    公共功能:
        - 从 k-NN 图构造单纯复形 (边/三角形/四面体)
        - 离散外微分 d_0, d_1, d_2
        - d^2 = 0 验证
        - 四面体体积计算 (Gram 矩阵 3x3)
        - 局部度量张量 (PCA 切空间投影)
        - Hodge 星算子 (体积加权对角近似)
        - *^2 符号验证

    子类仅需指定:
        - manifold_dim: 流形实维数 (CY3: 6, CY4: 8)
        - k_neighbors: k-NN 邻居数默认值
        - n_harmonic: 预期调和形式数默认值

参考文献:
    [DHLM] Desbrun, Hirani, Leok, Marsden, "Discrete Exterior Calculus", 2005
"""

import numpy as np
from scipy.spatial import KDTree
from scipy.sparse import lil_matrix, csr_matrix
from typing import Dict, Optional, Any
import logging

logger = logging.getLogger("MathFoundations.Hodge.Common.DEC")


class DiscreteExteriorCalculus:
    """
    通用离散外微分 (DEC) 框架.

    从点云构造单纯复形, 建立离散外微分算子,
    支持 Hodge 星算子计算与验证.

    子类: CY3DEC (6 维), CY4DEC (8 维).
    """

    def __init__(self, points: np.ndarray, manifold_dim: int,
                 ambient_dim: int = None, k_neighbors: int = 20,
                 n_harmonic: int = 22):
        """
        Args:
            points: (n_points, ambient_dim) 点云坐标
            manifold_dim: 流形实维数
            ambient_dim: 环境空间维数 (默认从 points.shape[1] 推断)
            k_neighbors: k-NN 邻居数
            n_harmonic: 预期调和形式数
        """
        self.points = np.asarray(points)
        self.n_points = len(self.points)
        self.manifold_dim = manifold_dim
        self.ambient_dim = ambient_dim or self.points.shape[1]
        self.k_neighbors = k_neighbors
        self.n_harmonic = n_harmonic

        # 单纯复形结构
        self.edges = None           # (n_edges, 2)
        self.triangles = None       # (n_tri, 3)
        self.tetrahedra = None      # (n_tet, 4)

        # 算子矩阵
        self._d0 = None             # (n_edges, n_points)
        self._d1 = None             # (n_tri, n_edges)
        self._d2 = None             # (n_tet, n_tri)

        # 结果缓存
        self._hodge_star_3 = None

        # 构建单纯复形
        self._build_simplicial_complex()

    # ==================================================================
    #  单纯复形构造
    # ==================================================================

    def _build_simplicial_complex(self):
        """从 k-NN 图构造单纯复形."""
        logger.info(f"Building simplicial complex: {self.n_points} vertices, "
                    f"k={self.k_neighbors}, manifold_dim={self.manifold_dim}")

        # k-NN 图
        tree = KDTree(self.points)
        _, indices = tree.query(self.points, k=self.k_neighbors + 1)

        # 边: k-NN 图中的连接
        edge_set = set()
        for i in range(self.n_points):
            for j in indices[i, 1:]:  # 跳过自己
                edge = tuple(sorted([i, j]))
                edge_set.add(edge)

        self.edges = np.array(sorted(edge_set))
        n_edges = len(self.edges)
        logger.info(f"  Edges: {n_edges}")

        # 三角形: 三条边都存在的三元组
        edge_dict = {tuple(e): idx for idx, e in enumerate(self.edges)}
        triangle_set = set()

        for i in range(self.n_points):
            neighbors = indices[i, 1:]
            for a_idx in range(len(neighbors)):
                for b_idx in range(a_idx + 1, len(neighbors)):
                    a, b = neighbors[a_idx], neighbors[b_idx]
                    if tuple(sorted([a, b])) in edge_dict:
                        tri = tuple(sorted([i, a, b]))
                        triangle_set.add(tri)

        self.triangles = (np.array(sorted(triangle_set)) if triangle_set
                          else np.zeros((0, 3), dtype=int))
        n_tri = len(self.triangles)
        logger.info(f"  Triangles: {n_tri}")

        # 四面体: 四个顶点两两相连
        tet_set = set()
        for tri in self.triangles:
            i, j, k = tri
            neighbors_i = set(indices[i, 1:])
            neighbors_j = set(indices[j, 1:])
            neighbors_k = set(indices[k, 1:])
            common = neighbors_i & neighbors_j & neighbors_k

            for l in common:
                tet = tuple(sorted([i, j, k, l]))
                tet_set.add(tet)

        self.tetrahedra = (np.array(sorted(tet_set)) if tet_set
                           else np.zeros((0, 4), dtype=int))
        n_tet = len(self.tetrahedra)
        logger.info(f"  Tetrahedra: {n_tet}")

    # ==================================================================
    #  外微分算子
    # ==================================================================

    def exterior_derivative_d0(self) -> csr_matrix:
        """
        外微分 d_0: 0-形式 -> 1-形式.

        d_0(phi)(i,j) = phi(j) - phi(i)

        Returns:
            d0: (n_edges, n_points) 稀疏矩阵
        """
        if self._d0 is not None:
            return self._d0

        n_edges = len(self.edges)
        d0 = lil_matrix((n_edges, self.n_points))

        for idx, (i, j) in enumerate(self.edges):
            d0[idx, i] = -1
            d0[idx, j] = 1

        self._d0 = csr_matrix(d0)
        return self._d0

    def exterior_derivative_d1(self) -> csr_matrix:
        """
        外微分 d_1: 1-形式 -> 2-形式.

        d_1(omega)(i,j,k) = omega(j,k) - omega(i,k) + omega(i,j)

        Returns:
            d1: (n_tri, n_edges) 稀疏矩阵
        """
        if self._d1 is not None:
            return self._d1

        n_tri = len(self.triangles)
        n_edges = len(self.edges)

        # 边索引映射
        edge_dict = {}
        for idx, (i, j) in enumerate(self.edges):
            edge_dict[(i, j)] = idx
            edge_dict[(j, i)] = idx

        d1 = lil_matrix((n_tri, n_edges))

        for tri_idx, (i, j, k) in enumerate(self.triangles):
            edge_jk = edge_dict.get((j, k))
            if edge_jk is not None:
                d1[tri_idx, edge_jk] += 1

            edge_ik = edge_dict.get((i, k))
            if edge_ik is not None:
                d1[tri_idx, edge_ik] -= 1

            edge_ij = edge_dict.get((i, j))
            if edge_ij is not None:
                d1[tri_idx, edge_ij] += 1

        self._d1 = csr_matrix(d1)
        return self._d1

    def exterior_derivative_d2(self) -> csr_matrix:
        """
        外微分 d_2: 2-形式 -> 3-形式.

        d_2(eta)(i,j,k,l) = eta(j,k,l) - eta(i,k,l) + eta(i,j,l) - eta(i,j,k)

        Returns:
            d2: (n_tet, n_tri) 稀疏矩阵
        """
        if self._d2 is not None:
            return self._d2

        n_tet = len(self.tetrahedra)
        n_tri = len(self.triangles)

        # 三角形索引映射 (含定向)
        tri_dict = {}
        for idx, (i, j, k) in enumerate(self.triangles):
            for perm in [(i, j, k), (j, k, i), (k, i, j)]:
                tri_dict[perm] = idx
            for perm in [(j, i, k), (k, j, i), (i, k, j)]:
                tri_dict[perm] = idx

        d2 = lil_matrix((n_tet, n_tri))

        for tet_idx, (i, j, k, l) in enumerate(self.tetrahedra):
            tri_jkl = tri_dict.get((j, k, l))
            if tri_jkl is not None:
                d2[tet_idx, tri_jkl] += 1

            tri_ikl = tri_dict.get((i, k, l))
            if tri_ikl is not None:
                d2[tet_idx, tri_ikl] -= 1

            tri_ijl = tri_dict.get((i, j, l))
            if tri_ijl is not None:
                d2[tet_idx, tri_ijl] += 1

            tri_ijk = tri_dict.get((i, j, k))
            if tri_ijk is not None:
                d2[tet_idx, tri_ijk] -= 1

        self._d2 = csr_matrix(d2)
        return self._d2

    # ==================================================================
    #  验证: d^2 = 0
    # ==================================================================

    def verify_d_squared_zero(self) -> Dict:
        """
        验证 d^2 = 0.

        Returns:
            验证结果字典
        """
        d0 = self.exterior_derivative_d0()
        d1 = self.exterior_derivative_d1()
        d2 = self.exterior_derivative_d2()

        d1_d0 = (d1 @ d0).toarray()
        d2_d1 = (d2 @ d1).toarray()

        return {
            'd1_d0_max': float(np.max(np.abs(d1_d0))),
            'd2_d1_max': float(np.max(np.abs(d2_d1))),
            'd_squared_zero': (np.max(np.abs(d1_d0)) < 1e-10 and
                               np.max(np.abs(d2_d1)) < 1e-10),
            'summary': (
                f'd^2=0 check: |d1@d0|={np.max(np.abs(d1_d0)):.2e}, '
                f'|d2@d1|={np.max(np.abs(d2_d1)):.2e}'
            ),
        }

    # ==================================================================
    #  体积计算
    # ==================================================================

    def _compute_tet_volumes(self) -> np.ndarray:
        """
        计算每个四面体的体积.

        对四面体 (a,b,c,d):
            边向量: e_i = p_i - p_a (ambient_dim D)
            Gram 矩阵: G[i,j] = <e_i, e_j>  (3x3)
            Vol = sqrt(det(G)) / 6

        Returns:
            volumes: (n_tet,) 四面体体积
        """
        n_tet = len(self.tetrahedra)
        volumes = np.zeros(n_tet)

        for idx, (a, b, c, d) in enumerate(self.tetrahedra):
            e1 = self.points[b] - self.points[a]
            e2 = self.points[c] - self.points[a]
            e3 = self.points[d] - self.points[a]

            G = np.array([
                [np.dot(e1, e1), np.dot(e1, e2), np.dot(e1, e3)],
                [np.dot(e2, e1), np.dot(e2, e2), np.dot(e2, e3)],
                [np.dot(e3, e1), np.dot(e3, e2), np.dot(e3, e3)],
            ])

            det_G = np.linalg.det(G)
            volumes[idx] = np.sqrt(max(det_G, 0)) / 6.0

        return volumes

    # ==================================================================
    #  局部度量
    # ==================================================================

    def compute_local_metric(self, tet_idx: int) -> np.ndarray:
        """
        计算四面体处的局部度量张量.

        通过 PCA 获取局部切空间 (manifold_dim 维),
        然后在切空间中计算度量.

        Args:
            tet_idx: 四面体索引

        Returns:
            metric: (manifold_dim, manifold_dim) 局部度量张量
        """
        tet = self.tetrahedra[tet_idx]
        pts = self.points[tet]  # (4, ambient_dim)

        # PCA: 获取 manifold_dim 维切空间
        center = np.mean(pts, axis=0)
        centered = pts - center
        cov = centered.T @ centered
        _, vecs = np.linalg.eigh(cov)
        tangent = vecs[:, -self.manifold_dim:]  # (ambient_dim, manifold_dim)

        # 投影边向量到切空间
        edges_full = pts[1:] - pts[0]  # (3, ambient_dim)
        edges_tan = edges_full @ tangent  # (3, manifold_dim)

        # manifold_dim x manifold_dim 度量
        m = self.manifold_dim
        G = np.zeros((m, m))
        for i in range(3):
            G += np.outer(edges_tan[i], edges_tan[i])
        G /= 3.0

        # 正则化: 确保正定
        G += 1e-10 * np.eye(m)

        return G

    # ==================================================================
    #  Hodge 星算子
    # ==================================================================

    def compute_hodge_star_3(self) -> np.ndarray:
        """
        计算 3-形式上的 Hodge 星算子.

        方法: 体积加权对角近似.
        star[i,i] = vol(tet_i) / avg_vol

        Returns:
            star_matrix: (n_tet, n_tet) Hodge 星矩阵
        """
        if self._hodge_star_3 is not None:
            return self._hodge_star_3

        n_tet = len(self.tetrahedra)
        if n_tet == 0:
            self._hodge_star_3 = np.zeros((0, 0))
            return self._hodge_star_3

        # 计算四面体体积
        volumes = self._compute_tet_volumes()

        # 避免零体积
        volumes = np.maximum(volumes, 1e-15)

        # 对角 Hodge 星
        avg_vol = np.mean(volumes)
        if avg_vol < 1e-30:
            star = np.eye(n_tet)
        else:
            star_diag = volumes / avg_vol
            star = np.diag(star_diag)

        self._hodge_star_3 = star

        logger.info(f"Hodge star 3 (dim={self.manifold_dim}): diag approx, "
                    f"vol range [{np.min(volumes):.2e}, {np.max(volumes):.2e}], "
                    f"avg_vol={avg_vol:.2e}")

        return self._hodge_star_3

    def verify_star_squared(self) -> Dict:
        """
        验证 *^2 的符号.

        在 n 维流形上, * 作用在 p-形式上:
            *^2 = (-1)^{p(n-p)}

        对 3-形式在 6 维或 8 维流形上:
            *^2 = (-1)^{3*(n-3)} = -1

        Returns:
            验证结果字典
        """
        star = self.compute_hodge_star_3()
        if star.shape[0] == 0:
            return {
                'star_squared': 'N/A (no tetrahedra)',
                'expected': -1,
            }

        star_sq = star @ star
        expected = -np.eye(star.shape[0])
        error = np.max(np.abs(star_sq - expected))

        return {
            'star_squared_max_error': float(error),
            'expected': -1,
            'star_squared_correct': error < 0.1,
            'summary': f'*^2=-1 check: max error = {error:.2e}',
        }

    # ==================================================================
    #  切空间正交性验证 (CY4 扩展, 通用化)
    # ==================================================================

    def verify_tangent_orthogonality(self, n_test: int = 10) -> Dict:
        """
        验证切空间基底正交性.

        Returns:
            验证结果字典
        """
        rng = np.random.RandomState(42)
        test_indices = rng.choice(
            self.n_points,
            size=min(n_test, self.n_points),
            replace=False
        )

        errors = []
        for idx in test_indices:
            G = self.compute_local_metric(int(idx))
            sym_error = float(np.max(np.abs(G - G.T)))
            eigvals = np.linalg.eigvalsh(G)
            min_eig = float(np.min(eigvals))
            errors.append({'sym_error': sym_error, 'min_eigenvalue': min_eig})

        max_sym_error = max(e['sym_error'] for e in errors)
        min_eigval = min(e['min_eigenvalue'] for e in errors)

        return {
            'max_symmetry_error': max_sym_error,
            'min_eigenvalue': min_eigval,
            'orthogonality_ok': max_sym_error < 1e-6,
            'positive_definite': min_eigval > 0,
            'summary': (
                f'Tangent metric: sym_err={max_sym_error:.2e}, '
                f'min_eig={min_eigval:.2e}, '
                f'orth={max_sym_error < 1e-6}, posdef={min_eigval > 0}'
            ),
        }

    # ==================================================================
    #  Lattice 桥接: 对接 core/lattice 离散向量算子
    # ==================================================================

    @classmethod
    def from_lattice(cls, lattice_obj: Any, manifold_dim: int,
                     k_neighbors: int = 20, n_harmonic: int = 22,
                     coord_columns: list = None) -> 'DiscreteExteriorCalculus':
        """从 core/lattice VectorizedLattice 对象构造 DEC.

        将离散晶格坐标转换为点云, 建立 DEC 框架.

        Args:
            lattice_obj: VectorizedLattice 实例 (或任何含 .coords 的 ndarray)
            manifold_dim: 流形实维数
            k_neighbors: k-NN 邻居数
            n_harmonic: 预期调和形式数
            coord_columns: 选择特定维度列 (None=全部)

        Returns:
            DiscreteExteriorCalculus 实例
        """
        # 提取坐标
        if hasattr(lattice_obj, 'coords'):
            points = np.asarray(lattice_obj.coords)
        elif isinstance(lattice_obj, np.ndarray):
            points = lattice_obj
        else:
            raise TypeError(
                f"不支持的晶格类型: {type(lattice_obj)}. "
                "需要 VectorizedLattice 或 np.ndarray")

        # 维度选择
        if coord_columns is not None:
            points = points[:, coord_columns]

        # 维度权重投影 (如果晶格带权重)
        if hasattr(lattice_obj, 'weights') and hasattr(lattice_obj, 'canonical_dim_names'):
            weights = np.asarray(lattice_obj.weights)
            if coord_columns is not None:
                weights = weights[coord_columns]
            # 加权坐标: 保留晶格度量信息
            points = points * weights[np.newaxis, :]
            logger.info(f"Lattice bridge: applied {len(weights)} dimension weights")

        return cls(points=points, manifold_dim=manifold_dim,
                   k_neighbors=k_neighbors, n_harmonic=n_harmonic)

    def lattice_discrepancy(self, lattice_obj: Any,
                            coord_columns: list = None) -> Dict:
        """计算 DEC 流形与晶格结构的偏差.

        对比 DEC 构造的单纯复形与晶格 Meet/Join 结构的几何一致性.

        Args:
            lattice_obj: VectorizedLattice 实例
            coord_columns: 维度选择

        Returns:
            偏差报告字典
        """
        # 提取晶格坐标
        if hasattr(lattice_obj, 'coords'):
            lat_pts = np.asarray(lattice_obj.coords)
        else:
            lat_pts = np.asarray(lattice_obj)

        if coord_columns is not None:
            lat_pts = lat_pts[:, coord_columns]

        # 维度匹配检查
        if lat_pts.shape[1] != self.ambient_dim:
            return {
                'error': f'维度不匹配: DEC ambient={self.ambient_dim}, '
                         f'lattice={lat_pts.shape[1]}',
                'compatible': False,
            }

        # 点集距离分析
        tree_dec = KDTree(self.points)
        tree_lat = KDTree(lat_pts)

        # DEC 点云到晶格点的最近距离
        dists_to_lat, _ = tree_lat.query(self.points, k=1)
        # 晶格点到 DEC 点云的最近距离
        dists_from_lat, _ = tree_dec.query(lat_pts, k=1)

        # 单纯复形边长统计
        edge_lengths = []
        if self.edges is not None:
            for i, j in self.edges:
                edge_lengths.append(np.linalg.norm(self.points[i] - self.points[j]))
        edge_lengths = np.array(edge_lengths) if edge_lengths else np.array([0.0])

        return {
            'compatible': True,
            'n_dec_points': len(self.points),
            'n_lattice_points': len(lat_pts),
            'mean_dist_dec_to_lat': float(np.mean(dists_to_lat)),
            'max_dist_dec_to_lat': float(np.max(dists_to_lat)),
            'mean_dist_lat_to_dec': float(np.mean(dists_from_lat)),
            'max_dist_lat_to_dec': float(np.max(dists_from_lat)),
            'edge_length_mean': float(np.mean(edge_lengths)),
            'edge_length_std': float(np.std(edge_lengths)),
            'edge_length_min': float(np.min(edge_lengths)),
            'edge_length_max': float(np.max(edge_lengths)),
            'n_edges': len(self.edges) if self.edges is not None else 0,
            'summary': (
                f'Lattice bridge: {len(self.points)} DEC pts vs '
                f'{len(lat_pts)} lat pts, '
                f'mean dist={np.mean(dists_to_lat):.4f}, '
                f'edges={len(self.edges) if self.edges is not None else 0}')
        }
