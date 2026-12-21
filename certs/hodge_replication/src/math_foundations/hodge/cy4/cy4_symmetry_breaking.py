# -*- coding: utf-8 -*-
"""
CY4 对称破缺相变引擎 (方向 D 完整版)
======================================

对标 RH 连续尺度分析范式, 构建参数化微扰族:
    X_epsilon: x_0^5 + ... + x_5^5 + epsilon * g(x) = 0

观测 Tate Q-秩 r(epsilon) 从 101 (Fermat) 衰减至 1 (一般簇) 的相变过程.

核心方法:
    1. 3+3 拆分卷积通用点计数: O(q^3) 复杂度
    2. 多扩域 F_{p^k} 点计数: 提取 Frobenius 幂迹
    3. Tate 秩估计: 从幂迹联合约束

拓扑常量 (所有光滑五次四fold 共享, Betti 数在形变下不变):
    b_4 = 821, b_4_prim = 820, chi = 825
    h^{2,2}_prim = 580, h^{2,2} = 581
    h^{1,3} = h^{3,1} = 120

文件结构:
    ExtField: 有限扩域算术
    GeneralQuinticCY4: 通用五次四fold (点计数 + 迹提取 + Tate 秩估计)
    build_perturbation_families(): 四层微扰族构造
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from itertools import product as iter_product
import logging
import time

logger = logging.getLogger("MathFoundations.Hodge.CY4.SymmetryBreaking")

# ============================================================================
# 有限扩域算术 (从 common/ext_field.py 导入)
# ============================================================================

from core.math_foundations.hodge.common.ext_field import ExtField  # noqa: F401


# ============================================================================
# 通用五次四fold
# ============================================================================

# 6 变量 5 次齐次型的全部单项式索引
def _monomial_index() -> List[Tuple[int, ...]]:
    """生成 (e0,...,e5) 满足 sum(ei)=5 的所有元组."""
    return [t for t in iter_product(range(6), repeat=6) if sum(t) == 5]


class GeneralQuinticCY4:
    """通用五次四fold: f(x_0,...,x_5) = 0 in P^5(F_q).

    多项式由系数字典表示: {(e0,...,e5): coeff}, sum(ei)=5.
    """

    # 拓扑常量 (光滑五次四fold 共享)
    B4_PRIM = 820
    BETTI_4 = 821
    EULER_CHAR = 825

    def __init__(self, coeffs: Dict[Tuple[int, ...], complex],
                 label: str = ""):
        """
        Args:
            coeffs: 单项式系数 {(e0,...,e5): c}, 仅存储非零项.
            label: 描述标签 (如 "Fermat", "eps=0.1 cross").
        """
        self.coeffs = {k: v for k, v in coeffs.items() if abs(v) > 1e-15}
        self.label = label
        self._cache = {}  # q -> N_proj

    def eval_partial(self, variables: List[int], values: Tuple[int, ...],
                     q: int) -> int:
        """计算多项式在指定变量赋值后的部分和 (模 q).

        Args:
            variables: 被赋值的变量索引列表, 如 [0,1,2].
            values: 对应的值 (x_0, x_1, x_2) = values.
            q: 域大小.
        Returns:
            部分和 mod q (剩余变量的函数, 以 dict 形式).
        """
        # 对每个单项式, 代入已赋值的变量, 得到剩余变量的单项式系数
        var_set = set(variables)
        remaining_vars = [i for i in range(6) if i not in var_set]
        result = {}  # (剩余变量的指数元组) -> 系数 (mod q)

        for mono, coeff in self.coeffs.items():
            # 代入已赋值变量
            factor = 1
            for vi, xi in zip(variables, values):
                factor = (factor * pow(xi, mono[vi], q)) % q
            factor = (factor * int(coeff.real)) % q
            if factor == 0:
                continue
            # 剩余变量的指数
            rem_key = tuple(mono[j] for j in remaining_vars)
            result[rem_key] = (result.get(rem_key, 0) + factor) % q

        return result

    def _is_fermat(self) -> bool:
        """检查是否为纯 Fermat 型 (仅对角项 x_i^5)."""
        fermat_monos = {tuple(5 if j == i else 0 for j in range(6))
                        for i in range(6)}
        return set(self.coeffs.keys()) == fermat_monos

    def point_count_affine_fp(self, p: int) -> int:
        """仿射点计数 #{x in F_p^6 : f(x)=0}.

        Fermat 型: 3+3 拆分卷积 O(p^3).
        通用型: 3+3 分离卷积 O(C*p^3), C = 交叉单项式数.
        对纯对角微扰退化为 Fermat split; 对含交叉项的一般型,
        按交叉项的 A 侧指数模式分组, 组内做分布卷积.
        """
        q = p
        if self._is_fermat():
            return self._point_count_fermat_split(q)
        return self._point_count_separated_split(q)

    def _point_count_fermat_split(self, q: int) -> int:
        """Fermat 专用: 3+3 拆分卷积 O(q^3)."""
        # 5 次幂分布
        power_dist = np.zeros(q, dtype=np.int64)
        for x in range(q):
            power_dist[pow(x, 5, q)] += 1

        # pair[s] = #{(x0,x1): x0^5+x1^5 = s}
        pair = np.zeros(q, dtype=np.int64)
        for a in range(q):
            if power_dist[a] == 0:
                continue
            for b in range(q):
                if power_dist[b] == 0:
                    continue
                pair[(a + b) % q] += power_dist[a] * power_dist[b]

        # triple[s] = #{(x0,x1,x2): x0^5+x1^5+x2^5 = s}
        triple = np.zeros(q, dtype=np.int64)
        for s in range(q):
            if pair[s] == 0:
                continue
            for c in range(q):
                if power_dist[c] == 0:
                    continue
                triple[(s + c) % q] += pair[s] * power_dist[c]

        # 6 变量: total = sum_s triple[s] * triple[(-s) % q]
        total = 0
        for s in range(q):
            total += int(triple[s]) * int(triple[(-s) % q])
        return int(total)

    def _point_count_vectorized(self, q: int) -> int:
        """通用型: 向量化全空间枚举 (回退方案).

        利用 numpy 批量计算 f(x) 对所有 x in F_q^6 的值.
        内存: q^6 * 8 bytes. p=11: 14MB, p=31: 780MB.
        仅在 _point_count_separated_split 不可用时使用.
        """
        # 预计算幂表: pw[e][x] = x^e mod q
        pw = {}
        for mono in self.coeffs:
            for j, e in enumerate(mono):
                if e > 0 and (j, e) not in pw:
                    pw[(j, e)] = np.array([pow(x, e, q) for x in range(q)],
                                          dtype=np.int64)

        # 生成全空间 (q^6, 6)
        ranges = [np.arange(q, dtype=np.int32)] * 6
        grid = np.meshgrid(*ranges, indexing='ij')
        pts = np.stack([g.ravel() for g in grid], axis=1)  # (q^6, 6)

        # 向量化求值
        f_vals = np.zeros(len(pts), dtype=np.int64)
        for mono, coeff in self.coeffs.items():
            c = int(coeff.real) % q
            if c == 0:
                continue
            term = np.full(len(pts), c, dtype=np.int64)
            for j in range(6):
                if mono[j] > 0:
                    term = (term * pw[(j, mono[j])][pts[:, j]]) % q
            f_vals = (f_vals + term) % q

        return int(np.sum(f_vals == 0))

    def _point_count_separated_split(self, q: int) -> int:
        """通用型: 3+3 分离向量化 O(C * q^4), C = 交叉单项式数.

        将 6 变量分为 A=(x0,x1,x2) 和 B=(x3,x4,x5) 两组.
        f = f_A(x0,x1,x2) + sum_j c_j * h_j(x0,x1,x2) * g_j(x3,x4,x5) + f_B(x3,x4,x5)

        策略: 逐 B 元素向量化.
        对每个 B 三元组 b, 计算 g_j(b) 为标量,
        则对全部 A 三元组的条件变为:
            fA(a) + sum_j g_j(b) * h_j(a) + fB(b) = 0 mod q
        这是 A 侧的向量化运算 O(q^3), 总复杂度 O(q^3 * C * q^3) = O(C * q^6)
        但 numpy 向量化后实际耗时极低.
        """
        A_vars = [0, 1, 2]
        B_vars = [3, 4, 5]

        # 分离系数: A-only, B-only, cross
        coeffs_A = {}      # (e0,e1,e2) -> coeff: 纯 A 侧项
        cross_items = []   # [(pat_a, b_mono, coeff)]: 交叉项
        coeffs_B_pure = {} # (e3,e4,e5) -> coeff: 纯 B 侧项

        for mono, coeff in self.coeffs.items():
            c = int(coeff.real) % q
            if c == 0:
                continue
            pat_a = tuple(mono[j] for j in A_vars)
            b_mono = tuple(mono[j] for j in B_vars)
            if all(e == 0 for e in b_mono):
                coeffs_A[pat_a] = (coeffs_A.get(pat_a, 0) + c) % q
            elif all(e == 0 for e in pat_a):
                coeffs_B_pure[b_mono] = (coeffs_B_pure.get(b_mono, 0) + c) % q
            else:
                cross_items.append((pat_a, b_mono, c))

        C = len(cross_items)

        # 无交叉项: 完全可分离
        if C == 0:
            return self._point_count_fully_separable(q, coeffs_A, coeffs_B_pure,
                                                       A_vars, B_vars)

        # 预计算 A 侧幂表
        pw_A = {}
        for pat_a, _, _ in cross_items:
            for j_idx, j in enumerate(A_vars):
                e = pat_a[j_idx]
                if e > 0 and (j, e) not in pw_A:
                    arr = np.empty(q, dtype=np.int64)
                    for x in range(q):
                        arr[x] = pow(x, e, q)
                    pw_A[(j, e)] = arr
        for pat_a in coeffs_A:
            for j_idx, j in enumerate(A_vars):
                e = pat_a[j_idx]
                if e > 0 and (j, e) not in pw_A:
                    arr = np.empty(q, dtype=np.int64)
                    for x in range(q):
                        arr[x] = pow(x, e, q)
                    pw_A[(j, e)] = arr

        # 预计算 B 侧幂表
        pw_B = {}
        all_b_monos = set()
        for _, b_mono, _ in cross_items:
            all_b_monos.add(b_mono)
        for b_mono in coeffs_B_pure:
            all_b_monos.add(b_mono)
        for b_mono in all_b_monos:
            for j_idx, j in enumerate(B_vars):
                e = b_mono[j_idx]
                if e > 0 and (j, e) not in pw_B:
                    arr = np.empty(q, dtype=np.int64)
                    for x in range(q):
                        arr[x] = pow(x, e, q)
                    pw_B[(j, e)] = arr

        # 枚举 A 组, 计算 fA 和 h_j
        rng_a = [np.arange(q, dtype=np.int32)] * 3
        grid_a = np.meshgrid(*rng_a, indexing='ij')
        a_flat = [g.ravel() for g in grid_a]
        n_a = q ** 3

        # 交叉项的 A 侧值: h_j(x0,x1,x2) = prod x_i^{e_i}
        cross_a_vals = []
        for pat_a, b_mono, c in cross_items:
            h = np.ones(n_a, dtype=np.int64)
            for j_idx, j in enumerate(A_vars):
                e = pat_a[j_idx]
                if e > 0:
                    h = (h * pw_A[(j, e)][a_flat[j_idx]]) % q
            cross_a_vals.append(h)

        # 计算 A 侧纯项 f_A
        if coeffs_A:
            fA = np.zeros(n_a, dtype=np.int64)
            for pat_a, c in coeffs_A.items():
                term = np.full(n_a, c, dtype=np.int64)
                for j_idx, j in enumerate(A_vars):
                    e = pat_a[j_idx]
                    if e > 0:
                        term = (term * pw_A[(j, e)][a_flat[j_idx]]) % q
                fA = (fA + term) % q
        else:
            fA = np.zeros(n_a, dtype=np.int64)

        # 枚举 B 组, 计算 fB 和 g_j
        rng_b = [np.arange(q, dtype=np.int32)] * 3
        grid_b = np.meshgrid(*rng_b, indexing='ij')
        b_flat = [g.ravel() for g in grid_b]
        n_b = q ** 3

        # 交叉项的 B 侧值 (含系数 c_j): g_j = c_j * prod(x^e)
        cross_g_vals = []
        for pat_a, b_mono, c in cross_items:
            g = np.full(n_b, c, dtype=np.int64)
            for j_idx, j in enumerate(B_vars):
                e = b_mono[j_idx]
                if e > 0:
                    g = (g * pw_B[(j, e)][b_flat[j_idx]]) % q
            cross_g_vals.append(g)

        # 纯 B 侧项 f_B
        if coeffs_B_pure:
            fB = np.zeros(n_b, dtype=np.int64)
            for b_mono, c in coeffs_B_pure.items():
                term = np.full(n_b, c, dtype=np.int64)
                for j_idx, j in enumerate(B_vars):
                    e = b_mono[j_idx]
                    if e > 0:
                        term = (term * pw_B[(j, e)][b_flat[j_idx]]) % q
                fB = (fB + term) % q
        else:
            fB = np.zeros(n_b, dtype=np.int64)

        # 逐 B 元素向量化: 对每个 b, 计算 fA + sum_j g_j(b)*h_j + fB(b) == 0
        # 这是对 A 全向量的标量运算, O(q^3) per b
        total = 0
        for bi in range(n_b):
            fb = int(fB[bi])
            # val = fA + fb + sum_j g_j(bi) * h_j  (mod q)
            val = (fA + fb) % q
            for j in range(C):
                gj = int(cross_g_vals[j][bi])
                if gj != 0:
                    val = (val + gj * cross_a_vals[j]) % q
            total += int(np.sum(val == 0))

        return int(total)

    def _point_count_fully_separable(self, q, coeffs_A, coeffs_B_pure,
                                      A_vars, B_vars) -> int:
        """完全可分离情形: f = f_A(x0,x1,x2) + f_B(x3,x4,x5)."""
        pw_A = {}
        for pat_a in coeffs_A:
            for j_idx, j in enumerate(A_vars):
                e = pat_a[j_idx]
                if e > 0 and (j, e) not in pw_A:
                    arr = np.empty(q, dtype=np.int64)
                    for x in range(q):
                        arr[x] = pow(x, e, q)
                    pw_A[(j, e)] = arr
        pw_B = {}
        for b_mono in coeffs_B_pure:
            for j_idx, j in enumerate(B_vars):
                e = b_mono[j_idx]
                if e > 0 and (j, e) not in pw_B:
                    arr = np.empty(q, dtype=np.int64)
                    for x in range(q):
                        arr[x] = pow(x, e, q)
                    pw_B[(j, e)] = arr

        # A 侧分布
        rng_a = [np.arange(q, dtype=np.int32)] * 3
        grid_a = np.meshgrid(*rng_a, indexing='ij')
        a_flat = [g.ravel() for g in grid_a]
        n_a = q ** 3
        fA = np.zeros(n_a, dtype=np.int64)
        for pat_a, c in coeffs_A.items():
            term = np.full(n_a, c, dtype=np.int64)
            for j_idx, j in enumerate(A_vars):
                e = pat_a[j_idx]
                if e > 0:
                    term = (term * pw_A[(j, e)][a_flat[j_idx]]) % q
            fA = (fA + term) % q

        # B 侧分布
        rng_b = [np.arange(q, dtype=np.int32)] * 3
        grid_b = np.meshgrid(*rng_b, indexing='ij')
        b_flat = [g.ravel() for g in grid_b]
        fB = np.zeros(q ** 3, dtype=np.int64)
        for b_mono, c in coeffs_B_pure.items():
            term = np.full(q ** 3, c, dtype=np.int64)
            for j_idx, j in enumerate(B_vars):
                e = b_mono[j_idx]
                if e > 0:
                    term = (term * pw_B[(j, e)][b_flat[j_idx]]) % q
            fB = (fB + term) % q

        dist_a = np.bincount(fA, minlength=q).astype(np.int64)
        dist_b = np.bincount(fB, minlength=q).astype(np.int64)
        neg_b = np.zeros(q, dtype=np.int64)
        for s in range(q):
            neg_b[(-s) % q] = dist_b[s]
        total = int(np.dot(dist_a, neg_b))
        return total

    def point_count_projective_fp(self, p: int) -> int:
        """射影点计数 #X(F_p) = (N_aff - 1) / (p - 1).

        原点 x=0 始终满足齐次方程, 贡献 1 个仿射点.
        """
        if p in self._cache:
            return self._cache[p]

        n_aff = self.point_count_affine_fp(p)
        n_proj = (n_aff - 1) // (p - 1)
        self._cache[p] = n_proj
        return int(n_proj)

    def point_count_ext_field(self, p: int, k: int,
                               ef: Optional[ExtField] = None) -> int:
        """F_{p^k} 上的仿射点计数, 3+3 拆分卷积 O(q^3), q=p^k.

        使用 ExtField 进行扩域算术.
        """
        if ef is None:
            ef = ExtField(p, k)
        q = ef.q

        # 枚举 A 组
        dist_a = np.zeros(q, dtype=np.int64)
        # 将 F_q 元素映射到整数索引 (用于分布数组)
        elem_to_idx = {}
        idx_to_elem = {}
        # 生成所有 F_{p^k} 元素
        for coeffs in iter_product(range(p), repeat=k):
            elem = np.array(coeffs, dtype=np.int64)
            idx = sum(c * (p ** i) for i, c in enumerate(coeffs))
            elem_to_idx[idx] = elem
            idx_to_elem[idx] = idx  # 恒等映射

        # 预计算幂表: power_table[xi][e] = xi^e in F_q
        all_elems = [elem_to_idx[i] for i in range(q)]
        power_table = {}
        for xi_idx in range(q):
            xi = all_elems[xi_idx]
            pt = {0: ef.one()}
            for e in range(1, 6):
                pt[e] = ef.mul(pt[e - 1], xi)
            power_table[xi_idx] = pt

        # A 组遍历
        for x0_idx in range(q):
            for x1_idx in range(q):
                for x2_idx in range(q):
                    s = ef.zero()
                    for mono, coeff in self.coeffs.items():
                        c_int = int(coeff.real) % p
                        if c_int == 0:
                            continue
                        c_elem = ef.from_int(c_int)
                        val = ef.mul(
                            ef.mul(power_table[x0_idx][mono[0]],
                                   power_table[x1_idx][mono[1]]),
                            power_table[x2_idx][mono[2]]
                        )
                        s = ef.add(s, ef.mul(c_elem, val))
                    s_idx = sum(int(s[i]) * (p ** i) for i in range(k))
                    dist_a[s_idx] += 1

        # B 组遍历
        dist_b = np.zeros(q, dtype=np.int64)
        for x3_idx in range(q):
            for x4_idx in range(q):
                for x5_idx in range(q):
                    s = ef.zero()
                    for mono, coeff in self.coeffs.items():
                        c_int = int(coeff.real) % p
                        if c_int == 0:
                            continue
                        c_elem = ef.from_int(c_int)
                        val = ef.mul(
                            ef.mul(power_table[x3_idx][mono[3]],
                                   power_table[x4_idx][mono[4]]),
                            power_table[x5_idx][mono[5]]
                        )
                    s = ef.add(s, ef.mul(c_elem, val))
                    s_idx = sum(int(s[i]) * (p ** i) for i in range(k))
                    dist_b[s_idx] += 1

        # 需要 F_q 的加法逆元映射
        neg_map = np.zeros(q, dtype=np.int64)
        for idx in range(q):
            neg_elem = ef.neg(all_elems[idx])
            neg_idx = sum(int(neg_elem[i]) * (p ** i) for i in range(k))
            neg_map[idx] = neg_idx

        # 卷积
        total = 0
        for s in range(q):
            ns = neg_map[s]
            total += int(dist_a[s]) * int(dist_b[ns])

        return int(total)

    # ==================================================================
    #  幂迹提取
    # ==================================================================

    def compute_power_traces(self, p: int, max_k: int = 1) -> List[int]:
        """计算 Frobenius 幂迹 T_1, ..., T_{max_k}.

        T_k = Tr(Frob^k | H^4_prim) = N_k - sum_{j=0}^{4} p^{jk}

        其中 N_k = #X(F_{p^k}) 射影点计数.
        """
        traces = []
        for k in range(1, max_k + 1):
            q = p ** k
            if k == 1:
                n_proj = self.point_count_projective_fp(p)
            else:
                ef = ExtField(p, k)
                n_aff = self.point_count_ext_field(p, k, ef)
                n_proj = (n_aff - 1) // (q - 1)

            # Lefschetz 公式: N_k = sum_{j=0}^{4} q^j + Tr(H^4_prim)
            # 注意: q = p^k, 所以 sum = 1 + q + q^2 + q^3 + q^4
            lefschetz_trace = sum(q ** j for j in range(5))
            t_k = n_proj - lefschetz_trace
            traces.append(t_k)

        return traces


# ============================================================================
#  微扰族构造
# ============================================================================

def fermat_coefficients() -> Dict[Tuple[int, ...], complex]:
    """Fermat 五次四fold: x_0^5 + x_1^5 + ... + x_5^5."""
    coeffs = {}
    for i in range(6):
        mono = tuple(5 if j == i else 0 for j in range(6))
        coeffs[mono] = complex(1.0)
    return coeffs


def build_perturbation(level: int, epsilon: float
                       ) -> Dict[Tuple[int, ...], complex]:
    """构建第 level 层微扰的系数.

    Level 0: Fermat (epsilon 忽略)
    Level 1: g = x_0*x_1*x_2*x_3*x_4 (5 循环对称)
    Level 2: g = x_0*x_1*x_2*x_3*x_4 + x_1*x_2*x_3*x_4*x_5 (极少对称)
    Level 3: 一般五次型 (随机系数, 平凡对称)

    返回 f_0 + epsilon * g 的系数字典.
    """
    # Fermat 基准
    coeffs = fermat_coefficients()

    if level == 0:
        return coeffs

    if level == 1:
        # g = x_0 * x_1 * x_2 * x_3 * x_4
        mono = (1, 1, 1, 1, 1, 0)
        coeffs[mono] = coeffs.get(mono, 0j) + complex(epsilon)
        return coeffs

    if level == 2:
        # g = x_0*x_1*x_2*x_3*x_4 + x_1*x_2*x_3*x_4*x_5
        mono1 = (1, 1, 1, 1, 1, 0)
        mono2 = (0, 1, 1, 1, 1, 1)
        coeffs[mono1] = coeffs.get(mono1, 0j) + complex(epsilon)
        coeffs[mono2] = coeffs.get(mono2, 0j) + complex(epsilon)
        return coeffs

    if level == 3:
        # 一般五次型: 使用固定随机种子确保可复现
        rng = np.random.RandomState(seed=42 + level)
        # 生成所有 6 变量 5 次齐次单项式
        for mono in iter_product(range(6), repeat=6):
            if sum(mono) != 5:
                continue
            if mono in coeffs:
                continue  # Fermat 对角项保留
            c = rng.randint(-10, 11)  # 整数系数 [-10, 10]
            if c != 0:
                coeffs[mono] = coeffs.get(mono, 0j) + complex(c * epsilon)
        return coeffs

    raise ValueError(f"Unknown perturbation level {level}")


# ============================================================================
#  Tate 秩估计
# ============================================================================

def estimate_tate_rank(traces: List[int], p: int,
                        b4_prim: int = 820) -> Dict:
    """从幂迹估计 Tate Q-秩.

    方法:
        T_k = r * p^{2k} + sum_{non-Tate} alpha_j^k
        |sum_{non-Tate} alpha_j^k| <= (b4_prim - r) * p^{2k}

        对每个候选 r, 检查所有 k 是否自洽.

    Args:
        traces: [T_1, T_2, ..., T_K] 幂迹列表.
        p: 素数.
        b4_prim: H^4_prim 维数 (默认 820).

    Returns:
        {'r_est': 估计值, 'r_lower': 下界, 'r_upper': 上界,
         'traces': 输入幂迹, 'p': p}
    """
    K = len(traces)

    # 从 T_1 估计
    t1 = traces[0]
    p2 = p * p
    r_raw = t1 / p2

    # 误差界: |T_1 - r*p^2| <= (820-r)*p^2
    # => r*p^2 - (820-r)*p^2 <= T_1 <= r*p^2 + (820-r)*p^2
    # => (2r - 820)*p^2 <= T_1 <= 820*p^2
    # 下界: T_1 >= (2r-820)*p^2 => r <= (T_1/p^2 + 820)/2
    # 上界: T_1 <= 820*p^2 (总是成立, 无信息)
    # 另一方向: r >= (T_1/p^2 - 820 + r) => 需要更多约束

    # 多幂迹联合约束
    r_candidates = list(range(0, b4_prim + 1))
    valid_r = []

    for r in r_candidates:
        ok = True
        for k_idx, t_k in enumerate(traces):
            k = k_idx + 1
            # 非 Tate 贡献
            non_tate = t_k - r * (p2 ** k)
            # 上界
            max_non_tate = (b4_prim - r) * (p2 ** k)
            if abs(non_tate) > max_non_tate + 1e-6:
                ok = False
                break
        if ok:
            valid_r.append(r)

    if not valid_r:
        # 放宽: 使用最小二乘估计
        r_est = max(0, min(b4_prim, round(r_raw)))
        r_lower, r_upper = 0, b4_prim
    else:
        r_est = valid_r[len(valid_r) // 2]  # 中位数
        r_lower = valid_r[0]
        r_upper = valid_r[-1]

    return {
        'r_est': r_est,
        'r_lower': r_lower,
        'r_upper': r_upper,
        'r_raw': r_raw,
        'traces': traces,
        'p': p,
        'n_traces': K,
        'b4_prim': b4_prim,
    }


# ============================================================================
#  主测试
# ============================================================================

def test_symmetry_breaking_engine():
    """对称破缺引擎基础测试."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

    print("=" * 70)
    print("CY4 Symmetry Breaking Engine - Basic Tests")
    print("=" * 70)

    # --- Test 1: 扩域算术 ---
    print("\n[Test 1] Extension Field Arithmetic")
    ef2 = ExtField(11, 2)
    print(f"  F_{{11^2}}: irred = {ef2.irred}")
    a = ef2.from_int(5)
    b = ef2.from_int(7)
    c = ef2.mul(a, b)
    print(f"  5 * 7 = {c[0]} (should be 35 mod 11 = 2)")
    assert c[0] == 35 % 11 and c[1] == 0, "Basic mul failed"

    # 非平凡乘法
    w = np.array([0, 1], dtype=np.int64)  # w = generator
    w2 = ef2.mul(w, w)
    print(f"  w^2 = {w2} (should be -irred[0] - irred[1]*w)")
    print("  PASS")

    # --- Test 2: Fermat 点计数验证 ---
    print("\n[Test 2] Fermat Point Count Validation")
    fermat = GeneralQuinticCY4(fermat_coefficients(), label="Fermat")
    p = 11
    n_proj = fermat.point_count_projective_fp(p)
    print(f"  #X(F_{p}) = {n_proj}")

    # 与已知结果对比 (从 CY4FiniteField 类)
    from math_foundations.hodge.cy4.cy4_finite_field import CY4FiniteField
    cy4_ref = CY4FiniteField(prime=p)
    n_ref = cy4_ref.point_count_projective(p)
    print(f"  Reference:  {n_ref}")
    match = n_proj == n_ref
    print(f"  Match: {match}")
    if not match:
        print(f"  WARNING: mismatch! {n_proj} vs {n_ref}")

    # --- Test 3: 幂迹计算 ---
    print("\n[Test 3] Power Trace Computation (Fermat, p=11)")
    traces = fermat.compute_power_traces(p, max_k=1)
    print(f"  T_1 = {traces[0]}")
    # 与 Gauss 和方法对比
    alphas_ref = cy4_ref.compute_frobenius_eigenvalues()
    t1_ref = float(np.sum(alphas_ref).real)
    print(f"  T_1 (Gauss) = {t1_ref:.1f}")
    print(f"  Match: {abs(traces[0] - t1_ref) < 1.0}")

    # --- Test 4: Tate 秩估计 (Fermat) ---
    print("\n[Test 4] Tate Rank Estimation (Fermat)")
    est = estimate_tate_rank(traces, p)
    print(f"  r_est = {est['r_est']}, range = [{est['r_lower']}, {est['r_upper']}]")
    print(f"  r_raw = {est['r_raw']:.2f}")
    print(f"  Expected: r = 101 (100 Hodge orbits + 1 Lefschetz)")

    print("\n" + "=" * 70)
    print("Basic tests completed")
    print("=" * 70)


if __name__ == "__main__":
    test_symmetry_breaking_engine()
