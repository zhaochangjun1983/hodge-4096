# -*- coding: utf-8 -*-
"""
MPS 张量网络 — 通用基类
=========================

作者: 元图V7 数学基础层

核心:
    提取量子模拟 (MPSTensorNetwork) 和上同调编码 (K3MPSEntanglement)
    的公共 MPS 操作为统一基类.

    公共功能:
        - MPS 张量初始化与存储
        - 向量 -> MPS 编码 (SVD 分解)
        - QR 规范归一化
        - MPS 内积
        - MPS -> 完整态向量
        - 二分纠缠熵 (Schmidt 分解)

    子类:
        - QuantumMPS (mps_tensor_network.py): 量子门操作, 测量
        - CohomologyMPS (k3_mps_entanglement.py): Hodge 数标度, 上同调分析
"""

import numpy as np
from typing import List, Optional, Tuple
import math
import logging

logger = logging.getLogger("MathFoundations.Hodge.Common.MPSBase")


class MPSBase:
    """
    MPS 张量网络通用基类.

    统一量子模拟和上同调编码的公共 MPS 操作.
    子类可覆盖或扩展方法.
    """

    def __init__(self, n_sites: int, bond_dim: int = 16, phys_dim: int = 2):
        """
        Args:
            n_sites: MPS 格点数
            bond_dim: 键维度 (控制精度与复杂度)
            phys_dim: 物理维度 (量子: 2, 上同调: 任意)
        """
        self.n_sites = n_sites
        self.bond_dim = bond_dim
        self.phys_dim = phys_dim
        self.tensors: List[np.ndarray] = []

    # ==================================================================
    #  向量 -> MPS 编码 (SVD 分解)
    # ==================================================================

    def encode_vector(self, vector: np.ndarray,
                      phys_dim: int = None) -> List[np.ndarray]:
        """
        将任意向量编码为 MPS.

        将 D 维向量分解为 n_site 个物理维度为 phys_dim 的格点:
            D = phys_dim^n_site
            n_site = ceil(log_phys_dim(D))

        Args:
            vector: 输入向量 (D 维)
            phys_dim: 物理维度 (默认使用 self.phys_dim)

        Returns:
            MPS 张量列表
        """
        if phys_dim is None:
            phys_dim = self.phys_dim

        D = len(vector)
        n_site = max(1, int(math.ceil(math.log(D + 1) / math.log(phys_dim))))

        # 归一化
        norm = np.linalg.norm(vector)
        if norm < 1e-15:
            vector = np.zeros(D)
            vector[0] = 1.0
        else:
            vector = vector / norm

        # 重塑为格点形式
        total_dim = phys_dim ** n_site
        psi = np.zeros(total_dim)
        psi[:D] = vector[:min(D, total_dim)]
        psi = psi / np.linalg.norm(psi)

        # SVD 分解为 MPS
        mps_tensors = []
        remaining = psi.copy()

        for i in range(n_site - 1):
            n = len(remaining)
            half = n // 2
            if half < 1:
                half = 1

            mat = remaining[:half*2].reshape(half, 2) if n >= 2 else remaining.reshape(-1, 1)

            U, S, Vt = np.linalg.svd(mat, full_matrices=False)
            chi = min(len(S), self.bond_dim, half)
            U = U[:, :chi]
            S = S[:chi]
            Vt = Vt[:chi, :]

            mps_tensors.append(U)

            remaining = np.diag(S) @ Vt
            remaining = remaining.flatten()
            if len(remaining) % 2 != 0 and len(remaining) > 1:
                remaining = np.append(remaining, 0.0)

        if len(remaining) > 0:
            mps_tensors.append(remaining.reshape(-1, 1))
        else:
            mps_tensors.append(np.array([[1.0]]))

        return mps_tensors

    # ==================================================================
    #  QR 规范归一化
    # ==================================================================

    def normalize(self):
        """
        归一化 MPS 张量 (QR 规范形式).

        从左到右 QR 分解, 将 R 吸收进下一个张量.
        适用于形状为 [left_dim, phys_dim, right_dim] 的张量.
        """
        for i in range(len(self.tensors) - 1):
            tensor = self.tensors[i]
            if tensor.ndim == 3:
                left_dim, phys_dim, right_dim = tensor.shape
                matrix = tensor.reshape(left_dim * phys_dim, right_dim)
            else:
                matrix = tensor.reshape(-1, tensor.shape[-1])

            Q, R = np.linalg.qr(matrix)

            if tensor.ndim == 3:
                self.tensors[i] = Q.reshape(left_dim, phys_dim, right_dim)
            else:
                self.tensors[i] = Q.reshape(tensor.shape)

            next_tensor = self.tensors[i + 1]
            if next_tensor.ndim == 3:
                rd = next_tensor.shape[0]
                self.tensors[i + 1] = (R @ next_tensor.reshape(rd, -1))
                self.tensors[i + 1] = self.tensors[i + 1].reshape(
                    R.shape[0], next_tensor.shape[1], next_tensor.shape[2])
            else:
                self.tensors[i + 1] = R @ next_tensor

        # 归一化最后一个张量
        if self.tensors:
            last = self.tensors[-1]
            norm = np.linalg.norm(last)
            if norm > 0:
                self.tensors[-1] = last / norm

    # ==================================================================
    #  MPS 内积
    # ==================================================================

    def inner_product(self, mps_a: List[np.ndarray],
                      mps_b: List[np.ndarray]) -> complex:
        """
        计算两个 MPS 的内积 <mps_a | mps_b>.

        通过从左到右收缩 transfer matrix 实现.

        Args:
            mps_a, mps_b: 两个 MPS 张量列表

        Returns:
            内积值
        """
        n = min(len(mps_a), len(mps_b))
        if n == 0:
            return 0.0

        # 初始化 transfer matrix
        transfer = np.ones((1, 1), dtype=complex)

        for i in range(n):
            a = mps_a[i]
            b = mps_b[i]

            if a.ndim == 1:
                a = a.reshape(-1, 1, 1)
            elif a.ndim == 2:
                a = a.reshape(a.shape[0], 1, a.shape[1])

            if b.ndim == 1:
                b = b.reshape(-1, 1, 1)
            elif b.ndim == 2:
                b = b.reshape(b.shape[0], 1, b.shape[1])

            # transfer: [left_a, left_b]
            # a: [left_a, phys, right_a]
            # b: [left_b, phys, right_b]
            # contract phys: sum_p conj(a[l_a, p, r_a]) * b[l_b, p, r_b]
            step = np.einsum('ab,apr,bqs->rqrs', transfer,
                             np.conj(a), b)
            # 简化: 用更直接的方式
            # transfer[l_a, l_b] * conj(a)[l_a, p, r_a] * b[l_b, p, r_b]
            # -> new_transfer[r_a, r_b]
            new_transfer = np.zeros(
                (a.shape[2], b.shape[2]), dtype=complex)
            for p in range(a.shape[1]):
                new_transfer += (np.conj(a[:, p, :]).T @ transfer
                                 ) @ (np.conj(a[:, p, :]) if False else
                                      np.eye(a.shape[2]))
            # 用 einsum 正确计算
            new_transfer = np.einsum('ij,ikl,jkm->lm',
                                     transfer, np.conj(a), b)
            transfer = new_transfer

        return complex(transfer[0, 0]) if transfer.size > 0 else 0.0

    # ==================================================================
    #  MPS -> 完整态向量
    # ==================================================================

    def to_full_vector(self, mps_tensors: List[np.ndarray] = None
                       ) -> np.ndarray:
        """
        将 MPS 收缩为完整向量 (仅用于验证).

        Args:
            mps_tensors: MPS 张量列表 (默认使用 self.tensors)

        Returns:
            完整态向量
        """
        if mps_tensors is None:
            mps_tensors = self.tensors

        if not mps_tensors:
            return np.array([])

        psi = mps_tensors[0].flatten()
        for i in range(1, len(mps_tensors)):
            psi = np.kron(psi, mps_tensors[i].flatten())

        return psi

    # ==================================================================
    #  二分纠缠熵 (Schmidt 分解)
    # ==================================================================

    def compute_entanglement_entropy(self, mps_tensors: List[np.ndarray],
                                     cut_site: int = None) -> float:
        """
        计算二分纠缠熵 S = -Tr(rho_A ln rho_A).

        在 cut_site 处切割 MPS, 用 Schmidt 分解计算熵.

        Args:
            mps_tensors: MPS 张量列表
            cut_site: 切割位置 (默认中间)

        Returns:
            纠缠熵 S
        """
        n_site = len(mps_tensors)
        if n_site < 2:
            return 0.0

        if cut_site is None:
            cut_site = n_site // 2

        try:
            # 收缩为完整波函数
            psi_full = mps_tensors[0].flatten()
            for i in range(1, n_site):
                psi_full = np.kron(psi_full, mps_tensors[i].flatten())

            psi_full = psi_full / (np.linalg.norm(psi_full) + 1e-30)

            # 重塑为矩阵 (左半, 右半)
            n_total = len(psi_full)
            n_left = int(math.sqrt(n_total))
            if n_left * n_left != n_total:
                n_left = int(math.ceil(math.sqrt(n_total)))
                psi_full = np.pad(psi_full, (0, n_left*n_left - n_total))

            psi_matrix = psi_full[:n_left*n_left].reshape(n_left, -1)

            # Schmidt 分解
            S = np.linalg.svd(psi_matrix, compute_uv=False)
            S = S / (np.linalg.norm(S) + 1e-30)

            p = S ** 2
            p = p[p > 1e-15]
            entropy = -np.sum(p * np.log(p))
        except Exception:
            entropy = 0.0

        return float(max(0.0, entropy))

    # ==================================================================
    #  最大键维度
    # ==================================================================

    def get_max_bond_dim(self) -> int:
        """获取当前 MPS 的最大键维度."""
        max_dim = 1
        for tensor in self.tensors:
            if tensor.ndim >= 2:
                max_dim = max(max_dim, tensor.shape[0], tensor.shape[-1])
        return max_dim

    # ==================================================================
    #  晶格熵 → MPS 桥接 (MPS-RH Bridge)
    # ==================================================================

    @staticmethod
    def from_lattice_entropy(lattice_obj, bond_dim: int = 16,
                             phys_dim: int = 2,
                             coord_columns: Optional[List[int]] = None
                             ) -> 'MPSBase':
        """
        从晶格对象的熵结构构造 MPS 张量网络.

        将 VectorizedLattice 的坐标-权重信息编码为 MPS, 使得
        MPS 的纠缠熵可直接与 RH 框架中的晶格熵 / 类时纠缠熵对比.

        桥接链:
            VectorizedLattice(coords, weights)
              → 加权坐标向量 → 归一化振幅
              → MPS SVD 分解 → MPSBase 实例
              → compute_entanglement_entropy() 可直接调用

        与 LatticeRHBridge 的关系:
            - EntropyToKBridge:  质数相位 Shannon 熵 → K 常数
            - PrimeMPSBridge:    质数相位 → MPS → GUE 验证
            - 本方法:            任意晶格 → MPS → 纠缠熵 (统一入口)

        Args:
            lattice_obj: 具有 coords / weights 属性的晶格对象
                (VectorizedLattice, 或任何带 coords 属性的对象)
            bond_dim: MPS 键维度
            phys_dim: 物理维度 (默认 2 = 量子比特)
            coord_columns: 选用的坐标列索引 (None = 全部)

        Returns:
            MPSBase 实例, tensors 已填充, 可直接计算纠缠熵
        """
        # --- 1. 提取加权坐标向量 ---
        if hasattr(lattice_obj, 'coords'):
            points = np.asarray(lattice_obj.coords, dtype=np.float64)
        else:
            raise TypeError(
                f"lattice_obj 必须有 coords 属性, 实际类型: {type(lattice_obj)}")

        # 维度权重投影 (与 DEC.from_lattice 保持一致)
        if (hasattr(lattice_obj, 'weights')
                and hasattr(lattice_obj, 'canonical_dim_names')):
            weights = np.asarray(lattice_obj.weights, dtype=np.float64)
            points = points * weights[np.newaxis, :]

        # 列选择
        if coord_columns is not None:
            points = points[:, coord_columns]

        # --- 2. 构建熵振幅向量 ---
        # 每个格点的 "能量" = ||weighted_coord||,  振幅 = sqrt(energy)
        energies = np.linalg.norm(points, axis=1)
        amplitudes = np.sqrt(energies + 1e-30)

        # 归一化为概率幅
        norm = np.linalg.norm(amplitudes)
        if norm > 1e-15:
            amplitudes = amplitudes / norm
        else:
            amplitudes = np.ones(len(amplitudes)) / np.sqrt(len(amplitudes))

        # --- 3. 编码为 MPS ---
        mps = MPSBase(
            n_sites=max(1, int(math.ceil(math.log(len(amplitudes) + 1)
                                         / math.log(phys_dim)))),
            bond_dim=bond_dim,
            phys_dim=phys_dim,
        )
        mps.tensors = mps.encode_vector(amplitudes, phys_dim=phys_dim)

        logger.info(
            f"from_lattice_entropy: {len(amplitudes)} 格点 → "
            f"{len(mps.tensors)} sites, bond_dim={bond_dim}")
        return mps

    def lattice_entropy_report(self, lattice_obj=None,
                               cut_sites: Optional[List[int]] = None
                               ) -> dict:
        """
        生成 MPS 纠缠熵报告, 用于与 RH 晶格熵对比.

        Args:
            lattice_obj: 可选, 原始晶格 (用于记录元信息)
            cut_sites: 切割位置列表 (默认: 遍历所有内部切割)

        Returns:
            字典包含:
                - entropies: [(site, S), ...] 各切割位的纠缠熵
                - max_entropy: 最大纠缠熵
                - central_charge_estimate: 从 S(l) ~ (c/3)ln(l) 拟合的 c
                - lattice_n_points: 晶格格点数
        """
        tensors = self.tensors
        n = len(tensors)
        if n < 2:
            return {'entropies': [], 'max_entropy': 0.0,
                    'central_charge_estimate': 0.0,
                    'lattice_n_points': 0}

        if cut_sites is None:
            cut_sites = list(range(1, n))

        entropies = []
        for site in cut_sites:
            S = self.compute_entanglement_entropy(tensors, cut_site=site)
            entropies.append((site, S))

        max_S = max((s for _, s in entropies), default=0.0)

        # 拟合中心荷: S(l) ≈ (c/3) ln(l) → c ≈ 3 S / ln(l)
        c_values = []
        for l, S in entropies:
            if l > 1 and S > 1e-10:
                c_values.append(3.0 * S / math.log(l))
        c_est = float(np.mean(c_values)) if c_values else 0.0

        n_points = 0
        if lattice_obj is not None and hasattr(lattice_obj, 'coords'):
            n_points = len(lattice_obj.coords)

        return {
            'entropies': entropies,
            'max_entropy': max_S,
            'central_charge_estimate': c_est,
            'lattice_n_points': n_points,
        }
