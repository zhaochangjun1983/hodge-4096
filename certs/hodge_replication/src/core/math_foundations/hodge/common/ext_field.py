# -*- coding: utf-8 -*-
"""
有限扩域算术 — ExtField
=========================

从 cy4_symmetry_breaking.py 提取的公共有限扩域模块.

F_{p^k} 算术, 元素表示为 F_p 上系数向量 (长度 k).
乘法模不可约多项式 irred(w), deg(irred) = k.
"""

import numpy as np
from typing import List, Optional
from itertools import product as iter_product


class ExtField:
    """F_{p^k} 算术, 元素表示为 F_p 上系数向量 (长度 k).

    乘法模不可约多项式 irred(w), deg(irred) = k.
    """

    def __init__(self, p: int, k: int, irred: Optional[List[int]] = None):
        self.p = p
        self.k = k
        self.q = p ** k
        if irred is not None:
            self.irred = np.array(irred, dtype=np.int64)
        else:
            self.irred = self._find_irreducible()

    def _find_irreducible(self) -> np.ndarray:
        """找 F_p 上的 k 次首一不可约多项式."""
        p, k = self.p, self.k
        for coeffs in iter_product(range(p), repeat=k):
            poly = list(coeffs) + [1]
            if self._is_irreducible(poly, p):
                return np.array(poly, dtype=np.int64)
        raise ValueError(f"No irreducible deg-{k} poly over F_{p}")

    def _is_irreducible(self, poly: List[int], p: int) -> bool:
        """检查 poly 是否不可约 (试除所有低次因子)."""
        deg = len(poly) - 1
        if deg <= 1:
            return False
        for a in range(p):
            val = sum(c * pow(a, i, p) for i, c in enumerate(poly)) % p
            if val == 0:
                return False
        if deg == 2:
            return True
        if deg == 3:
            return True
        for d in range(2, deg // 2 + 1):
            for fac_coeffs in iter_product(range(p), repeat=d + 1):
                if fac_coeffs[-1] == 0:
                    continue
                fac = list(fac_coeffs)
                fac[-1] = 1
                if self._divides(fac, poly, p):
                    return False
        return True

    @staticmethod
    def _divides(fac: List[int], poly: List[int], p: int) -> bool:
        """检查 fac 是否整除 poly (F_p 上多项式除法)."""
        rem = list(poly)
        deg_f = len(fac) - 1
        lc_inv = pow(fac[-1], p - 2, p)
        for i in range(len(rem) - 1, deg_f - 1, -1):
            if rem[i] == 0:
                continue
            coeff = (rem[i] * lc_inv) % p
            for j in range(len(fac)):
                rem[i - deg_f + j] = (rem[i - deg_f + j] - coeff * fac[j]) % p
        return all(c % p == 0 for c in rem)

    # --- 算术运算 ---

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a + b) % self.p

    def sub(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a - b) % self.p

    def neg(self, a: np.ndarray) -> np.ndarray:
        return (-a) % self.p

    def mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """乘法模不可约多项式."""
        p = self.p
        raw = np.zeros(2 * self.k - 1, dtype=np.int64)
        for i in range(self.k):
            if a[i] == 0:
                continue
            for j in range(self.k):
                raw[i + j] = (raw[i + j] + a[i] * b[j]) % p
        for i in range(2 * self.k - 2, self.k - 1, -1):
            if raw[i] == 0:
                continue
            c = int(raw[i])
            for j in range(self.k):
                raw[i - self.k + j] = (raw[i - self.k + j] - c * int(self.irred[j])) % p
        return raw[:self.k].copy()

    def zero(self) -> np.ndarray:
        return np.zeros(self.k, dtype=np.int64)

    def one(self) -> np.ndarray:
        r = np.zeros(self.k, dtype=np.int64)
        r[0] = 1
        return r

    def from_int(self, x: int) -> np.ndarray:
        r = np.zeros(self.k, dtype=np.int64)
        r[0] = x % self.p
        return r

    def is_zero(self, a: np.ndarray) -> bool:
        return all(c % self.p == 0 for c in a)

    def pow(self, a: np.ndarray, n: int) -> np.ndarray:
        """快速幂."""
        if n == 0:
            return self.one()
        result = self.one()
        base = a.copy()
        while n > 0:
            if n & 1:
                result = self.mul(result, base)
            base = self.mul(base, base)
            n >>= 1
        return result
