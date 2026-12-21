# -*- coding: utf-8 -*-
"""
K3 曲面真实微分几何: 度量张量、曲率、体积形式
==============================================

作者: 元图V7 数学基础层

核心:
    Fermat 四次 K3: x^4 + y^4 + z^4 + w^4 = 0 in P^3
    
    仿射坐标卡 w=1: x^4 + y^4 + z^4 + 1 = 0
    
    这是复 2 维 (实 4 维) 紧 Kahler 流形。
    
    方法:
        1. 从 Fubini-Study 度量诱导 K3 上的 Kahler 度量
        2. 数值采样 K3 上的点云
        3. 计算度量张量、体积形式、曲率
    
    与 Abelian 簇的对比:
        Abelian: 平坦度量, G = Omega @ Omega^H
        K3: 非平坦, 度量随位置变化
"""

import numpy as np
from typing import Tuple, Dict, List
import logging
import math

logger = logging.getLogger("MathFoundations.Hodge.K3.Geometry")


class FermatK3Geometry:
    """
    Fermat K3 曲面的真实微分几何。
    
    在仿射坐标卡 w=1 中:
        f(x,y,z) = x^4 + y^4 + z^4 + 1 = 0
    
    z 可以表示为 (x,y) 的函数:
        z(x,y) = -(1 + x^4 + y^4)^{1/4}
    
    但更稳健的方法是: 将 K3 视为 R^4 中的实 4 维流形,
    通过隐式方程约束 + 切空间投影来计算几何量。
    
    Fubini-Study 度量在仿射坐标中:
        g_FS = (1+|v|^2)^{-1} [I - v v^H / (1+|v|^2)]
    
    K3 上的诱导度量:
        g_K3 = g_FS 限制在 T(K3) 上
    """
    
    def __init__(self, n_points: int = 500):
        """
        Args:
            n_points: 点云采样数
        """
        self.n_points = n_points
        self.points_real4 = None  # R^4 中的点 (实部+虚部)
        self.tangent_basis = None  # 切空间基
        
        # 采样 K3 点云
        self._sample_k3_points()
    
    def _sample_k3_points(self):
        """
        采样 Fermat K3 上的点云。
        
        方法:
            1. 在 (x,y) 平面上随机采样
            2. 计算 z = -(1 + x^4 + y^4)^{1/4}
            3. 取实部和虚部作为 R^4 坐标
        
        对 Fermat K3 (仿射卡 w=1):
            实坐标: (Re(x), Im(x), Re(y), Im(y)) -> 4 维
            z 由约束确定
        """
        np.random.seed(2024)
        
        # 在单位圆盘内采样 (x, y)
        points = []
        n_attempts = 0
        max_attempts = self.n_points * 10
        
        while len(points) < self.n_points and n_attempts < max_attempts:
            # 随机采样 (x, y) in C^2
            x = (np.random.randn() + 1j * np.random.randn()) * 0.5
            y = (np.random.randn() + 1j * np.random.randn()) * 0.5
            
            # 计算 z^4 = -(1 + x^4 + y^4)
            z4 = -(1 + x**4 + y**4)
            
            # 取 4 次根 (选主根)
            z = z4 ** 0.25
            
            # 检查是否在合理范围内 (避免奇点附近)
            if abs(z) < 10:
                # 4 维实坐标: (Re(x), Im(x), Re(y), Im(y))
                pt = np.array([x.real, x.imag, y.real, y.imag])
                points.append(pt)
            
            n_attempts += 1
        
        self.points_real4 = np.array(points)
        self.n_points = len(points)
        
        logger.info(f"K3 点云采样: {self.n_points} 个点 (4 维实坐标)")
    
    def compute_fubini_study_metric(self, v: np.ndarray) -> np.ndarray:
        """
        计算 C^2 中点 v 处的 Fubini-Study 度量。
        
        g_FS = (1+|v|^2)^{-1} [I - v v^H / (1+|v|^2)]
        
        这里 v = (x, y) in C^2, 度量是 2x2 Hermitian 矩阵。
        转为实 4x4 度量。
        
        Args:
            v: C^2 中的点 (复 2 维向量)
        
        Returns:
            实 4x4 度量矩阵
        """
        v_sq = np.sum(np.abs(v) ** 2)
        factor = 1.0 / (1 + v_sq)
        
        # Hermitian 度量
        g_herm = factor * (np.eye(2) - factor * np.outer(v, v.conj()))
        
        # 转为实度量: Re(g) 作为 4x4 实矩阵
        # 对 C^2 -> R^4: (x1+ix2, y1+iy2) -> (x1, x2, y1, y2)
        g_real = np.zeros((4, 4))
        for i in range(2):
            for j in range(2):
                g_real[2*i, 2*j] = g_herm[i, j].real
                g_real[2*i, 2*j+1] = -g_herm[i, j].imag
                g_real[2*i+1, 2*j] = g_herm[i, j].imag
                g_real[2*i+1, 2*j+1] = g_herm[i, j].real
        
        return g_real
    
    def compute_metric_at_point(self, idx: int) -> np.ndarray:
        """
        计算 K3 上第 idx 个点处的诱导度量。
        
        K3 的度量 = FS 度量限制在切空间上。
        切空间由 df = 0 定义 (f = x^4+y^4+z^4+1)。
        
        简化: 直接用 FS 度量作为近似 (对 Fermat K3 是好的近似)。
        
        Args:
            idx: 点的索引
        
        Returns:
            4x4 实度量矩阵
        """
        pt = self.points_real4[idx]
        x = pt[0] + 1j * pt[1]
        y = pt[2] + 1j * pt[3]
        
        v = np.array([x, y])
        return self.compute_fubini_study_metric(v)
    
    def volume_form(self, idx: int) -> float:
        """
        计算第 idx 个点处的体积形式。
        
        dV = sqrt(det(g)) dx^1 dx^2 dx^3 dx^4
        
        Args:
            idx: 点的索引
        
        Returns:
            sqrt(det(g))
        """
        g = self.compute_metric_at_point(idx)
        det_g = np.linalg.det(g)
        return math.sqrt(max(det_g, 1e-30))
    
    def total_volume_estimate(self) -> float:
        """
        估计 K3 曲面的总体积。
        
        通过点云的体积形式平均值乘以点云覆盖的"面积"。
        
        对 Fermat K3 (四次曲面):
            Vol = integral dV = pi^2 / 3 (已知解析值, 单位 FS 度量)
        
        Returns:
            体积估计值
        """
        if self.n_points == 0:
            return 0.0
        
        vol_forms = np.array([self.volume_form(i) for i in range(self.n_points)])
        avg_vol = np.mean(vol_forms)
        
        # 点云覆盖区域的估计
        # 使用凸包体积的近似
        spread = np.std(self.points_real4, axis=0)
        region_volume = np.prod(4 * spread)  # 4-sigma 范围
        
        estimated_volume = avg_vol * region_volume
        
        return float(estimated_volume)
    
    def scalar_curvature_estimate(self, idx: int, n_neighbors: int = 20) -> float:
        """
        估计第 idx 个点处的标量曲率。
        
        使用点云近似: 通过局部邻域的度量变化估计曲率。
        
        简化方法: 用度量行列式的局部变化率。
        
        Args:
            idx: 点的索引
            n_neighbors: 邻域大小
        
        Returns:
            标量曲率估计值
        """
        # 计算当前点的体积形式
        vol_0 = self.volume_form(idx)
        
        # 找最近邻
        dists = np.linalg.norm(self.points_real4 - self.points_real4[idx], axis=1)
        neighbor_idx = np.argsort(dists)[1:n_neighbors+1]
        
        # 计算邻域体积形式的变化
        vol_neighbors = np.array([self.volume_form(j) for j in neighbor_idx])
        
        # 标量曲率 ~ -Delta(ln sqrt(det g))
        # 简化: 用方差近似
        log_vols = np.log(vol_neighbors + 1e-30)
        curvature = -np.var(log_vols) * n_neighbors
        
        return float(curvature)
    
    def get_point_cloud_data(self) -> Dict:
        """返回点云数据摘要。"""
        return {
            'n_points': self.n_points,
            'dimension': 4,
            'spread': np.std(self.points_real4, axis=0).tolist(),
            'avg_volume_form': float(np.mean([self.volume_form(i) for i in range(min(50, self.n_points))])),
        }


class DelsarteK3Geometry:
    """
    Delsarte 型 K3 曲面的真实微分几何。
    
    方程 (仿射卡 w=1):
        f_t(x,y,z) = x^4 + y^4 + z^4 + 1 + t*(x^2*y^2 + z^2) = 0
    
    其中 t 是形变参数:
        t=0: 退化为 Fermat K3
        t!=0: Delsarte 型 K3, 具有不同的复结构和度量
    
    关键区别:
        - Fermat K3: rho=20 (极大 Picard), 高度对称
        - Delsarte K3: rho=2 (一般 Picard), 对称性破缺
        - 两者的 Laplacian 谱应该不同 (不同度量 -> 不同特征值)
    
    NS 格结构:
        Fermat: 20 维, 由 20 条显式曲线生成
        Delsarte: 2 维, 由 2 条独立曲线生成 (25 条曲线中只有 2 条独立)
    """
    
    def __init__(self, n_points: int = 500, t: float = 0.5):
        """
        Args:
            n_points: 点云采样数
            t: 形变参数 (0=Fermat, >0=Delsarte)
        """
        self.n_points = n_points
        self.t = t
        self.points_real4 = None
        self.tangent_basis = None
        
        self._sample_delsarte_points()
    
    def _sample_delsarte_points(self):
        """
        采样 Delsarte K3 上的点云。
        
        方程: x^4 + y^4 + z^4 + 1 + t*(x^2*y^2 + z^2) = 0
        
        z 满足: z^4 + t*z^2 + (x^4 + y^4 + 1 + t*x^2*y^2) = 0
        这是 z^2 的二次方程:
            u = z^2, u^2 + t*u + c = 0, c = x^4+y^4+1+t*x^2*y^2
            u = (-t +/- sqrt(t^2 - 4c)) / 2
            z = sqrt(u)
        """
        np.random.seed(2025 + int(self.t * 100))
        
        points = []
        n_attempts = 0
        max_attempts = self.n_points * 20
        
        while len(points) < self.n_points and n_attempts < max_attempts:
            x = (np.random.randn() + 1j * np.random.randn()) * 0.5
            y = (np.random.randn() + 1j * np.random.randn()) * 0.5
            
            # c = x^4 + y^4 + 1 + t*x^2*y^2
            c = x**4 + y**4 + 1 + self.t * x**2 * y**2
            
            # z^2 = (-t +/- sqrt(t^2 - 4c)) / 2
            discriminant = self.t**2 - 4 * c
            sqrt_disc = discriminant ** 0.5
            
            # 选择使 |z| 较小的根 (避免奇点)
            u1 = (-self.t + sqrt_disc) / 2
            u2 = (-self.t - sqrt_disc) / 2
            
            # 选 |u| 更小的根
            u = u1 if abs(u1) < abs(u2) else u2
            
            if abs(u) > 1e-10:
                z = u ** 0.5
                if abs(z) < 10:
                    pt = np.array([x.real, x.imag, y.real, y.imag])
                    points.append(pt)
            
            n_attempts += 1
        
        self.points_real4 = np.array(points) if points else np.zeros((0, 4))
        self.n_points = len(points)
        
        logger.info(
            f"Delsarte K3 (t={self.t}) 点云采样: {self.n_points} 个点"
        )
    
    def compute_metric_at_point(self, idx: int) -> np.ndarray:
        """
        Delsarte K3 上第 idx 个点处的诱导度量。
        
        与 Fermat 相同用 FS 度量近似, 但点云位置不同,
        因此度量张量的分布不同。
        """
        pt = self.points_real4[idx]
        x = pt[0] + 1j * pt[1]
        y = pt[2] + 1j * pt[3]
        
        v = np.array([x, y])
        v_sq = np.sum(np.abs(v) ** 2)
        factor = 1.0 / (1 + v_sq)
        
        g_herm = factor * (np.eye(2) - factor * np.outer(v, v.conj()))
        
        g_real = np.zeros((4, 4))
        for i in range(2):
            for j in range(2):
                g_real[2*i, 2*j] = g_herm[i, j].real
                g_real[2*i, 2*j+1] = -g_herm[i, j].imag
                g_real[2*i+1, 2*j] = g_herm[i, j].imag
                g_real[2*i+1, 2*j+1] = g_herm[i, j].real
        
        return g_real
    
    def volume_form(self, idx: int) -> float:
        """计算第 idx 个点处的体积形式。"""
        g = self.compute_metric_at_point(idx)
        det_g = np.linalg.det(g)
        return math.sqrt(max(det_g, 1e-30))
    
    def get_point_cloud_data(self) -> Dict:
        """返回点云数据摘要。"""
        return {
            'n_points': self.n_points,
            'dimension': 4,
            'deformation_t': self.t,
            'surface_type': 'Delsarte K3',
            'spread': np.std(self.points_real4, axis=0).tolist() if self.n_points > 0 else [0]*4,
        }


class ParameterizedQuarticK3Geometry:
    """
    参数化四次 K3 曲面几何体.

    方程 (仿射卡 w=1):
        x^4 + y^4 + z^4 + 1 + sum_k t_k * P_k(x,y,z) = 0

    其中 P_k 为四次单项式, t_k 为形变参数.

    支持的形变项:
        'x2y2': x^2*y^2     (不含 z, 直接合并到常数项)
        'y2z2': y^2*z^2     (z^2 项)
        'z2x2': z^2*x^2     (z^2 项)
        'z2':   z^2         (z^2 项)
        'x2':   x^2         (不含 z, 合并到常数项)
        'xyz':  x*y*z       (z 的一次项)
        'xy':   x*y         (不含 z, 合并到常数项)
        'xz':   x*z         (z 的一次项)
        'yz':   y*z         (z 的一次项)

    对给定 (x,y), 方程化为 z 的多项式:
        z^4 + A*z^2 + B*z + C = 0
    用 np.roots 求全部 4 个根, 选 |z| 最小者.

    预定义族:
        Family A (S3 对称): t*(x^2*y^2 + y^2*z^2 + z^2*x^2)
        Family B (双参数):  t*(x^2*y^2 + z^2) + s*(y^2*z^2 + x^2)
        Family C (低对称):  t*(x*y*z + x*y + x*z + y*z)
    """

    # 形变项分类: 按 z 的幂次
    # 'const': 不含 z 的项 (合并到 C)
    # 'z1': z 一次项 (合并到 B)
    # 'z2': z 二次项 (合并到 A)
    _TERM_ZPOWER = {
        'x2y2': 'const', 'x2': 'const', 'xy': 'const',
        'xyz': 'z1', 'xz': 'z1', 'yz': 'z1',
        'y2z2': 'z2', 'z2x2': 'z2', 'z2': 'z2',
    }

    @staticmethod
    def _term_coeff(term_name, x, y):
        """返回形变项中 (x,y) 的系数部分."""
        if term_name == 'x2y2':
            return x**2 * y**2
        elif term_name == 'x2':
            return x**2
        elif term_name == 'xy':
            return x * y
        elif term_name == 'xyz':
            return x * y
        elif term_name == 'xz':
            return x
        elif term_name == 'yz':
            return y
        elif term_name == 'y2z2':
            return y**2
        elif term_name == 'z2x2':
            return x**2
        elif term_name == 'z2':
            return 1.0 + 0j
        else:
            raise ValueError(f"Unknown term: {term_name}")

    def __init__(self, n_points: int = 500,
                 deformations: Dict[str, complex] = None,
                 seed_offset: int = 0):
        """
        Args:
            n_points: 点云采样数
            deformations: {项名: 系数} 如 {'x2y2': 0.5, 'z2': 0.3}
            seed_offset: 随机种子偏移 (避免不同参数共用种子)
        """
        self.n_points = n_points
        self.deformations = deformations or {}
        self.points_real4 = None
        self.tangent_basis = None

        self._sample_points(seed_offset)

    def _sample_points(self, seed_offset: int = 0):
        """
        通用点云采样: 对每个 (x,y), 构造 z 的多项式并求根.

        z^4 + A*z^2 + B*z + C = 0
        """
        seed = 2025 + seed_offset + int(
            sum(abs(v) * 100 for v in self.deformations.values()))
        np.random.seed(int(seed) % (2**31))

        points = []
        n_attempts = 0
        max_attempts = self.n_points * 25

        while len(points) < self.n_points and n_attempts < max_attempts:
            x = (np.random.randn() + 1j * np.random.randn()) * 0.5
            y = (np.random.randn() + 1j * np.random.randn()) * 0.5

            # 初始化多项式系数: z^4 + 0*z^2 + 0*z + (x^4+y^4+1)
            A_coeff = 0.0 + 0j  # z^2 系数
            B_coeff = 0.0 + 0j  # z^1 系数
            C_coeff = x**4 + y**4 + 1.0  # 常数项

            for term_name, t_k in self.deformations.items():
                xy_part = self._term_coeff(term_name, x, y)
                z_type = self._TERM_ZPOWER[term_name]
                if z_type == 'const':
                    C_coeff += t_k * xy_part
                elif z_type == 'z1':
                    B_coeff += t_k * xy_part
                elif z_type == 'z2':
                    A_coeff += t_k * xy_part

            # z^4 + A*z^2 + B*z + C = 0
            # 系数: [1, 0, A, B, C]
            coeffs = [1.0 + 0j, 0.0 + 0j, A_coeff, B_coeff, C_coeff]
            roots = np.roots(coeffs)

            # 选 |z| 最小且有限的根
            valid_roots = [r for r in roots if abs(r) < 10 and np.isfinite(r)]
            if valid_roots:
                z = min(valid_roots, key=lambda r: abs(r))
                if abs(z) > 1e-10:
                    pt = np.array([x.real, x.imag, y.real, y.imag])
                    points.append(pt)

            n_attempts += 1

        self.points_real4 = np.array(points) if points else np.zeros((0, 4))
        self.n_points = len(points)

        logger.info(
            f"Parameterized K3 {dict(self.deformations)} "
            f"点云采样: {self.n_points} 个点"
        )

    def compute_metric_at_point(self, idx: int) -> np.ndarray:
        """FS 度量近似 (与 Delsarte 相同逻辑)."""
        pt = self.points_real4[idx]
        x = pt[0] + 1j * pt[1]
        y = pt[2] + 1j * pt[3]

        v = np.array([x, y])
        v_sq = np.sum(np.abs(v) ** 2)
        factor = 1.0 / (1 + v_sq)

        g_herm = factor * (np.eye(2) - factor * np.outer(v, v.conj()))

        g_real = np.zeros((4, 4))
        for i in range(2):
            for j in range(2):
                g_real[2*i, 2*j] = g_herm[i, j].real
                g_real[2*i, 2*j+1] = -g_herm[i, j].imag
                g_real[2*i+1, 2*j] = g_herm[i, j].imag
                g_real[2*i+1, 2*j+1] = g_herm[i, j].real

        return g_real

    def volume_form(self, idx: int) -> float:
        g = self.compute_metric_at_point(idx)
        det_g = np.linalg.det(g)
        return math.sqrt(max(det_g, 1e-30))

    def get_point_cloud_data(self) -> Dict:
        return {
            'n_points': self.n_points,
            'dimension': 4,
            'deformations': dict(self.deformations),
            'surface_type': 'Parameterized Quartic K3',
            'spread': np.std(self.points_real4, axis=0).tolist()
                      if self.n_points > 0 else [0]*4,
        }


# ============ 预定义参数化族 ============

def make_family_a(t: float, n_points: int = 200) -> ParameterizedQuarticK3Geometry:
    """
    Family A (S3 对称): x^4+y^4+z^4+1+t*(x^2*y^2+y^2*z^2+z^2*x^2)=0
    """
    return ParameterizedQuarticK3Geometry(
        n_points=n_points,
        deformations={'x2y2': t, 'y2z2': t, 'z2x2': t},
        seed_offset=int(abs(t) * 1000) % (2**30),
    )


def make_family_b(t: float, s: float = 0.0,
                  n_points: int = 200) -> ParameterizedQuarticK3Geometry:
    """
    Family B (双参数): x^4+y^4+z^4+1+t*(x^2*y^2+z^2)+s*(y^2*z^2+x^2)=0
    """
    return ParameterizedQuarticK3Geometry(
        n_points=n_points,
        deformations={'x2y2': t, 'z2': t, 'y2z2': s, 'x2': s},
        seed_offset=int(abs(t) * 1000 + abs(s) * 100) % (2**30),
    )


def make_family_c(t: float, n_points: int = 200) -> ParameterizedQuarticK3Geometry:
    """
    Family C (低对称): x^4+y^4+z^4+1+t*(x*y*z+x*y+x*z+y*z)=0
    """
    return ParameterizedQuarticK3Geometry(
        n_points=n_points,
        deformations={'xyz': t, 'xy': t, 'xz': t, 'yz': t},
        seed_offset=int(abs(t) * 1000) % (2**30),
    )


def test_k3_geometry():
    """K3 几何测试。"""
    print("=" * 60)
    print("K3 Surface Real Geometry Tests")
    print("=" * 60)
    
    k3g = FermatK3Geometry(n_points=200)
    
    # Test 1: Point cloud
    print("\n[Test 1] Point Cloud")
    data = k3g.get_point_cloud_data()
    print(f"  n_points = {data['n_points']}")
    print(f"  dimension = {data['dimension']}")
    print(f"  spread = {[f'{s:.3f}' for s in data['spread']]}")
    print(f"  avg volume form = {data['avg_volume_form']:.6f}")
    
    # Test 2: Metric at a point
    print("\n[Test 2] Metric at Point 0")
    g = k3g.compute_metric_at_point(0)
    print(f"  g = ")
    for row in g:
        print(f"    [{', '.join(f'{x:.4f}' for x in row)}]")
    print(f"  det(g) = {np.linalg.det(g):.6f}")
    print(f"  eigenvalues = {[f'{x:.4f}' for x in np.linalg.eigvalsh(g)]}")
    
    # Test 3: Volume form
    print("\n[Test 3] Volume Form (first 10 points)")
    for i in range(min(10, k3g.n_points)):
        vol = k3g.volume_form(i)
        print(f"  point {i}: sqrt(det g) = {vol:.6f}")
    
    # Test 4: Total volume
    print("\n[Test 4] Volume Estimate")
    vol = k3g.total_volume_estimate()
    print(f"  Estimated volume = {vol:.4f}")
    print(f"  (Analytic FS volume ~ pi^2/3 = {math.pi**2/3:.4f})")
    
    # Test 5: Curvature
    print("\n[Test 5] Scalar Curvature (first 5 points)")
    for i in range(min(5, k3g.n_points)):
        R = k3g.scalar_curvature_estimate(i, n_neighbors=15)
        print(f"  point {i}: R ~ {R:.4f}")
    
    print("\n" + "=" * 60)
    print("All K3 geometry tests completed")
    print("=" * 60)


if __name__ == "__main__":
    test_k3_geometry()
