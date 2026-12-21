# -*- coding: utf-8 -*-
"""
A线交叉验证: Fermat 四fold 度33例外块 Jacobi 和 (p=67)
====================================================
独立复算 arXiv:2608.18134 的 exact Jacobi-sum certificate:
    a = (7,10,13,19,22,28), p=67 ≡ 1 (mod 33)
    j(a) = ∏ G(χ^{a_i}) / p^3  (Gauss 和积, 与论文 30dps 数值交叉检验同一口径)
断言 (论文):
    (C1) 对全部 20 个 Galois 共轭 t: (j(t·a)/p²)^6 = 1   [j = S/(p-1)]
    (C2) j(t·a)/p² ≠ 1 (非平凡 6 次单位根)
    (C3) t=1 时闭式: j/p² = 1 + ζ_33^11 = 1 + ζ_3 = ζ_6

我们的工具: core/math_foundations/hodge/common/finite_field_base.py 的 Gauss 和引擎
 (复数值, 与论文精确整数 DP 结果互证).
校准: m=3, p=7 点数恒等式 #X^4_3(F_7) = 1+p+p^2+p^3+p^4 + Σ_a j(a) (brute force).
"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
import numpy as np

from math_foundations.hodge.common.finite_field_base import FiniteFieldVariety


def gauss_sums(prime: int, degree: int) -> dict:
    """用基类引擎取 G(χ^a), a=0..degree-1 (p ≡ 1 mod degree 时精确复数)."""
    ff = FiniteFieldVariety.from_spec(degree=degree, n_coords=6,
                                      betti_middle=820, prime=prime)
    return ff._compute_gauss_sums()


def jacobi_from_gauss(alpha, G, p):
    """Jacobi 和 j(α) = S(α)/(p-1) 的 Gauss 和表达: 论文 cross-check 确立
    j/p² = ∏G(χ^{a_i})/p³ (数值互证), 即 j = ∏G(a_i)/p. 返回 ∏ G(a_i) / p."""
    prod = 1 + 0j
    for a in alpha:
        prod *= G[a % len(G)]
    return prod / p


def unit_roots_ok(z, tol=1e-9):
    """z 是单位根且阶恰为 6 且 ≠ 1: z^6=1, z^3=-1, z≠1."""
    z6 = z ** 6
    z3 = z ** 3
    return (abs(z6 - 1) < tol) and (abs(z3 + 1) < tol) and (abs(z - 1) > tol)


def calibration_m3_p7():
    """校准: m=3, p=7 点数恒等式 (论文 §main, 精确整数 DP 对照)."""
    p, m = 7, 3
    # brute force 点数 #X^4_3(F_7): {x_0^3+..+x_5^3=0} ⊂ P^5
    import itertools
    cubes = [pow(x, m, p) for x in range(p)]
    aff = sum(1 for v in itertools.product(range(p), repeat=6)
              if any(v) and sum(cubes[x] for x in v) % p == 0)
    N = aff // (p - 1)
    G = gauss_sums(p, m)
    # Σ_a j(a): a_i ∈ {1,2}, Σa_i≡0 mod 3, a 有 6 个分量
    tot = 0 + 0j
    from itertools import product as iprod
    for a in iprod([1, 2], repeat=6):
        if sum(a) % m == 0:
            tot += jacobi_from_gauss(a, G, p)
    # j(a) 复数值求和 → 实数部分应为整数 (Σ_a j(a) ∈ ℤ[ζ3] 有理部分)
    int_part = round(tot.real)
    lhs = 1 + p + p**2 + p**3 + p**4 + int_part
    ok = (lhs == N) and (abs(tot.imag) < 1e-9)
    return ok, N, lhs, int_part, tot


def main():
    out = []
    def log(s=""):
        out.append(str(s))
        print(s)

    log("=" * 78)
    log("A线交叉验证: Fermat 四fold 度33例外块 Jacobi 和 (p=67)")
    log("独立复算 arXiv:2608.18134 exact Jacobi-sum certificate")
    log("工具: finite_field_base Gauss 和引擎 (复数值, 与论文精确整数DP互证)")
    log("=" * 78)

    # ---- 校准 1: m=3, p=7 点数恒等式 ----
    log("\n[校准1] m=3, p=7 点数恒等式 #X^4_3(F_7) = 1+p+p^2+p^3+p^4 + Σ_a j(a)")
    ok_cal, N, lhs, intp, tot = calibration_m3_p7()
    log(f"  brute force #X^4_3(F_7) = {N}")
    log(f"  1+p+p^2+p^3+p^4 + Σj(a)  = {lhs}  (Σj(a) 有理部 = {intp}, 虚部 = {tot.imag:.2e})")
    log(f"  => 点数恒等式成立: {ok_cal}")
    assert ok_cal, "校准失败: 点数恒等式不成立!"

    # ---- 主验证: a=(7,10,13,19,22,28), p=67 ----
    P, M = 67, 33
    A = (7, 10, 13, 19, 22, 28)
    log(f"\n[主验证] a={A}, p={P}, m={M}  (p ≡ 1 mod 33 ✓)")
    G = gauss_sums(P, M)
    log(f"  Gauss 和表: G(χ^a), a=0..32, {len(G)} 项 (p % d == 1 精确路径)")
    p3 = P ** 3

    # t=1 闭式
    j1 = jacobi_from_gauss(A, G, P) / (P * P)   # j/p² = ∏G(a_i)/p³
    zeta6 = np.exp(2j * np.pi / 6)
    log(f"  t=1: j/p^2 = ∏G(a_i)/p^3 = {j1.real:.12f}{j1.imag:+.12f}i")
    log(f"        ζ_6                  = {zeta6.real:.12f}{zeta6.imag:+.12f}i")
    d1 = abs(j1 - zeta6)
    log(f"        |j/p^2 - ζ_6| = {d1:.2e}  (论文 30dps 断言 zeta_6)")
    c1_ok = unit_roots_ok(j1)
    log(f"        (j/p^2)^6=1: {abs(j1**6-1)<1e-9} | (j/p^2)^3=-1: {abs(j1**3+1)<1e-9} | 阶恰6且≠1: {c1_ok}")

    # 20 个 Galois 共轭
    from math import gcd
    units = [t for t in range(1, M) if gcd(t, M) == 1]
    log(f"\n[Galois 共轭] {len(units)} 个单位 t (x→x^t): 全部验证 (j(t·a)/p²)^6=1 且阶恰6")
    all_ok = True
    bad = []
    for t in units:
        At = tuple((ai * t) % M for ai in A)
        jt = jacobi_from_gauss(At, G, P) / (P * P)
        ok = unit_roots_ok(jt)
        if not ok:
            all_ok = False
            bad.append((t, jt))
    log(f"  ALL {len(units)} conjugates 阶恰6且≠1: {all_ok}")
    if bad:
        for t, jt in bad[:5]:
            log(f"    FAIL t={t}: j={jt}")
    log(f"  => Frobenius 标量是 {('非平凡6次单位根' if all_ok else '异常')} "
        f"⇒ V(t·a)(2) 分量上任何 Q(ζ33)-有理闭链类消失 ⇒ 度33例外块无 Q(ζ33) 非平凡投影 [与论文一致]")

    log("\n[交叉验证结论]")
    log(f"  校准1 (m=3,p=7 点数恒等式): {ok_cal}")
    log(f"  主断言 (a, p=67, 阶6): {c1_ok} (t=1 闭式误差 {d1:.1e})")
    log(f"  全共轭 (20/20 阶6): {all_ok}")
    log(f"  综合: {('交叉验证通过 — 我们的 Gauss 和引擎独立复现论文精确证书' if ok_cal and c1_ok and all_ok else '未通过 — 需检查')}")

    return out


if __name__ == "__main__":
    out = main()
