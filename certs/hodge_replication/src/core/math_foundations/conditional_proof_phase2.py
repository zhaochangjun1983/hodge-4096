# -*- coding: utf-8 -*-
"""
条件证明 Phase 2: psi 函数 + Vaughan 恒等式严格化
==================================================

核心目标:
    消除 conditional_proof.py 中 pi(t) 的 delta 函数问题,
    用 psi(t) = sum_{p^k <= t} ln p 替代,
    并通过 Vaughan 恒等式分解 Lambda(n) 的指数和。

═══════════════════════════════════════════════════════════════
数学框架
═══════════════════════════════════════════════════════════════

1. psi 版本的 Abel 求和:
   S(k) = sum_{p<=x} ln(p) * p^{ik}
        = psi(x)*x^{ik} - ik * integral_2^x psi(t) * t^{ik-1} dt

   代入 psi(t) = t + E_psi(t):
   S(k) = [x^{ik+1}/(ik+1) + ...]  (主项, 来自 t)
          + [E_psi(x)*x^{ik} - ik*integral E_psi(t)*t^{ik-1} dt]  (误差)

   关键: E_psi(t) = O(t*exp(-c*sqrt(ln t))) (PNT 最强形式)
   比 E_pi(t) = O(t*exp(-c'*sqrt(ln t))) 有更好的常数

2. Vaughan 恒等式分解:
   对 n >= 2, 设 U >= 2:
   Lambda(n) = -sum_{d|n, d<=U} mu(d)*ln(d)
               + sum_{d|n, d<=U} mu(d) * sum_{e|(n/d), e<=U} mu(e)*ln(e)
               + sum_{d|n, d<=U} mu(d) * Lambda(n/d)  [当 n/d > U 时]
               + (剩余项)

   简化版 (实用):
   Lambda(n) = sum_{d|n, d<=U} mu(d) * ln(n/d)  + R_U(n)

   指数和分解:
   S(k) = sum_{n<=x} Lambda(n) * n^{ik}
        = sum_{d<=U} mu(d) * d^{ik} * sum_{m<=x/d} ln(m) * m^{ik}  (Type I)
          + sum_{d<=U} mu(d) * d^{ik} * sum_{m<=x/d, m>x/U} ... (Type II 剩余)

3. Type I 和的估计:
   A(k, d) = sum_{m<=x/d} ln(m) * m^{ik}
   ~ integral_1^{x/d} ln(t) * t^{ik} dt
   = [(x/d)^{ik+1} * ln(x/d) / (ik+1)] - [(x/d)^{ik+1} / (ik+1)^2] + O(1)
   ~ (x/d) * ln(x/d) / sqrt(1+k^2)

   所以: |Type I| <= sum_{d<=U} |A(k, d)|
        ~ sum_{d<=U} (x/d) * ln(x/d) / sqrt(1+k^2)
        ~ x * ln(x) * ln(U) / sqrt(1+k^2)

   除以 psi(x) ~ x:
   |Type I / psi(x)| ~ ln(x) * ln(U) / sqrt(1+k^2)

   这比粗糙界大! 关键是需要利用 mu(d)*d^{ik} 的振荡。

4. 关键改进: mu(d) 的振荡
   sum_{d<=U} mu(d) * d^{ik} ~ U / sqrt(1+k^2) (PNT 对 mu 的类似)
   所以实际 Type I ~ x*ln(x) / (1+k^2)
   除以 psi(x) ~ x: ~ ln(x) / (1+k^2)
   乘以 k: k*ln(x)/(1+k^2) <= ln(x)/(2k) -> 0 (对大 k)

   这就是 Vaughan 恒等式的力量!

═══════════════════════════════════════════════════════════════
"""

import numpy as np
import math
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import (
    collect_all_primes, compute_phases_optimized
)


# ============================================================================
# 第一部分: psi 函数计算
# ============================================================================

def compute_psi_function(primes, x_max):
    """
    计算 psi(x) = sum_{p^k <= x} ln p

    返回:
        psi_values: psi(x) 在每个整数点的值 (数组)
        psi_at_primes: psi(p_j) 在每个质数点的值
    """
    print("=" * 70)
    print("  第一部分: psi 函数计算")
    print("=" * 70)

    # 计算 Lambda(n) (von Mangoldt 函数)
    # Lambda(n) = ln p 如果 n = p^k, 否则 0
    n_max = int(x_max) + 1
    Lambda = np.zeros(n_max)

    # 标记质数幂
    is_prime_arr = np.zeros(n_max, dtype=bool)
    for p in primes:
        p_int = int(p)
        if p_int >= n_max:
            break
        is_prime_arr[p_int] = True

    for p in primes:
        p = int(p)
        if p >= n_max:
            break
        ln_p = math.log(p)
        # p^1
        Lambda[p] = ln_p
        # p^2, p^3, ... (检查溢出)
        pk = p * p
        while pk < n_max:
            Lambda[pk] = ln_p
            pk_next = pk * p
            if pk_next >= n_max:
                break
            pk = pk_next

    # 计算 psi(x) = sum_{n<=x} Lambda(n) (累积和)
    psi_cumsum = np.cumsum(Lambda)

    # 验证: psi(x) ~ x (PNT)
    test_values = [1e3, 1e4, 1e5, 1e6, 1e7]
    print(f"\n  {'x':>12} {'psi(x)':>14} {'x':>14} {'E_psi(x)':>14} "
          f"{'E_psi/x':>12} {'E_psi/sqrt(x)':>14}")
    print(f"  {'─'*12} {'─'*14} {'─'*14} {'─'*14} {'─'*12} {'─'*14}")

    psi_errors = {}
    for x in test_values:
        ix = min(int(x), n_max - 1)
        psi_x = psi_cumsum[ix]
        e_psi = psi_x - x
        psi_errors[x] = e_psi
        print(f"  {x:>12.0f} {psi_x:>14.2f} {x:>14.0f} {e_psi:>14.2f} "
              f"{e_psi/x:>12.6f} {e_psi/math.sqrt(x):>14.6f}")

    return psi_cumsum, Lambda, psi_errors


# ============================================================================
# 第二部分: psi 版本的 Fourier 误差积分
# ============================================================================

def psi_fourier_error_integral(primes, psi_cumsum, Lambda, x_values):
    """
    计算 psi 版本的 Fourier 误差积分:
    J_psi(x, k) = k * integral_2^x E_psi(t) * t^{ik-1} dt

    其中 E_psi(t) = psi(t) - t

    对比 pi 版本:
    J_pi(x, k) = k * integral_2^x E_pi(t) * t^{ik-1} dt
    其中 E_pi(t) = pi(t) - Li(t)
    """
    print("\n" + "=" * 70)
    print("  第二部分: psi 版本 Fourier 误差积分")
    print("=" * 70)

    n_max = len(psi_cumsum)

    for x in x_values:
        ix = min(int(x), n_max - 1)
        T = math.log(x)

        # E_psi(t) = psi(t) - t
        t_vals = np.arange(1, ix + 1, dtype=np.float64)
        e_psi = psi_cumsum[:ix] - t_vals

        print(f"\n  x = {x:.0f} (T = {T:.2f})")
        print(f"  E_psi(t) 统计: min={np.min(e_psi):.2f}, max={np.max(e_psi):.2f}, "
              f"mean={np.mean(e_psi):.2f}, std={np.std(e_psi):.2f}")

        # 计算 J_psi(x, k)
        k_values = list(range(1, min(int(T), 20) + 1))

        print(f"\n  {'k':>4} {'|J_psi|':>14} {'x/(k*ln^2 x)':>14} "
              f"{'ratio':>10} {'|J_psi|/x':>12}")
        print(f"  {'─'*4} {'─'*14} {'─'*14} {'─'*10} {'─'*12}")

        for k in k_values:
            # J_psi(x,k) = k * integral E_psi(t) * t^{ik-1} dt
            # ~ k * sum_{t=2}^{x} E_psi(t) * t^{-1} * exp(ik*ln t)
            ln_t = np.log(t_vals[1:])  # 从 t=2 开始
            e_vals = e_psi[1:]  # 从 t=2 开始

            integrand_re = e_vals / t_vals[1:] * np.cos(k * ln_t)
            integrand_im = e_vals / t_vals[1:] * np.sin(k * ln_t)

            j_re = k * np.sum(integrand_re)
            j_im = k * np.sum(integrand_im)
            j_abs = math.sqrt(j_re**2 + j_im**2)

            bound_strong = x / (k * T**2)
            ratio = j_abs / bound_strong if bound_strong > 0 else 0

            print(f"  {k:>4} {j_abs:>14.2f} {bound_strong:>14.2f} "
                  f"{ratio:>10.4f} {j_abs/x:>12.6e}")

    return


# ============================================================================
# 第三部分: Vaughan 恒等式分解
# ============================================================================

def compute_mobius(U):
    """计算 Mobius 函数 mu(1), ..., mu(U)"""
    mu = np.zeros(U + 1, dtype=int)
    mu[1] = 1
    is_prime = np.ones(U + 1, dtype=bool)
    is_prime[0] = is_prime[1] = False

    for p in range(2, int(math.sqrt(U)) + 1):
        if is_prime[p]:
            for m in range(p * p, U + 1, p):
                is_prime[m] = False

    for n in range(1, U + 1):
        if n == 1:
            mu[n] = 1
            continue
        temp = n
        n_factors = 0
        is_sq_free = True
        for p in range(2, int(math.sqrt(temp)) + 1):
            if temp % p == 0:
                n_factors += 1
                temp //= p
                if temp % p == 0:
                    is_sq_free = False
                    break
        if is_sq_free and temp > 1:
            n_factors += 1
        if is_sq_free:
            mu[n] = (-1) ** n_factors
        else:
            mu[n] = 0

    return mu


def vaughan_decomposition(primes, psi_cumsum, Lambda, x, k, U):
    """
    Vaughan 恒等式分解:
    S(k) = sum_{n<=x} Lambda(n) * n^{ik}

    分解为:
    S(k) = Type I + Type II + Error

    Type I (d 小, m 大):
    sum_{d<=U} mu(d) * d^{ik} * sum_{m<=x/d} ln(m) * m^{ik}

    其中内部和用积分近似:
    sum_{m<=y} ln(m) * m^{ik} ~ integral_1^y ln(t) * t^{ik} dt

    Type II (d 大, m 大): 剩余的双线性形式
    Error: Vaughan 余项
    """
    n_max = int(x) + 1
    if n_max > len(Lambda):
        n_max = len(Lambda)

    # 直接计算 S(k)
    n_vals = np.arange(1, n_max, dtype=np.float64)
    ln_n = np.log(n_vals)
    phases = k * ln_n
    S_direct = np.sum(Lambda[:n_max-1] * np.exp(1j * phases))

    # Type I: sum_{d<=U} mu(d) * d^{ik} * A(k, x/d)
    # 其中 A(k, y) = sum_{m<=y} ln(m) * m^{ik}
    mu = compute_mobius(U)

    # 预计算 A(k, y) 的累积和
    # A(k, y) = sum_{m=1}^{y} ln(m) * m^{ik}
    ln_m_times_phase = ln_n * np.exp(1j * phases)  # ln(m) * m^{ik}
    A_cumsum = np.cumsum(ln_m_times_phase)

    type1_sum = 0.0 + 0.0j
    for d in range(1, U + 1):
        if mu[d] == 0:
            continue
        y = x / d
        iy = min(int(y), len(A_cumsum) - 1)
        if iy < 1:
            continue
        A_val = A_cumsum[iy]
        d_phase = complex(math.cos(k * math.log(d)), math.sin(k * math.log(d)))
        type1_sum += mu[d] * d_phase * A_val

    # Type I 的积分近似
    # integral_1^y ln(t) * t^{ik} dt
    # = [y^{ik+1} * ln(y) / (ik+1)] - [y^{ik+1} / (ik+1)^2] + [1/(ik+1)^2]
    # (分部积分)
    def integral_ln_t_tik(y, k):
        if y <= 1:
            return 0.0 + 0.0j
        ik1 = 1j * k + 1
        y_ik1 = complex(math.cos(k*math.log(y)), math.sin(k*math.log(y))) * y
        ln_y = math.log(y)
        result = y_ik1 * ln_y / ik1 - y_ik1 / (ik1 ** 2) + 1.0 / (ik1 ** 2)
        return result

    type1_integral = 0.0 + 0.0j
    for d in range(1, U + 1):
        if mu[d] == 0:
            continue
        y = x / d
        A_int = integral_ln_t_tik(y, k)
        d_phase = complex(math.cos(k * math.log(d)), math.sin(k * math.log(d)))
        type1_integral += mu[d] * d_phase * A_int

    # 剩余 = S_direct - Type I (包含 Type II + Error)
    remainder = S_direct - type1_sum

    # 主项: 来自 psi(t) = t 的贡献
    # sum_{n<=x} n^{ik} ~ integral_1^x t^{ik} dt = x^{ik+1}/(ik+1) - 1/(ik+1)
    x_ik1 = complex(math.cos(k*math.log(x)), math.sin(k*math.log(x))) * x
    ik1 = 1j * k + 1
    main_integral = x_ik1 / ik1 - 1.0 / ik1

    return {
        'S_direct': S_direct,
        'type1_sum': type1_sum,
        'type1_integral': type1_integral,
        'remainder': remainder,
        'main_integral': main_integral,
        'abs_S': abs(S_direct),
        'abs_type1': abs(type1_sum),
        'abs_remainder': abs(remainder),
    }


def vaughan_analysis(primes, psi_cumsum, Lambda, x_values):
    """
    对多个 x 值做 Vaughan 分解分析
    """
    print("\n" + "=" * 70)
    print("  第三部分: Vaughan 恒等式分解分析")
    print("=" * 70)

    for x in x_values:
        ix = min(int(x), len(psi_cumsum) - 1)
        T = math.log(x)

        # 选择 U = x^{1/3} (标准选择)
        U = max(2, int(x ** (1.0/3)))

        print(f"\n  x = {x:.0f} (T = {T:.2f}, U = {U})")

        # 对不同的 k 做 Vaughan 分解
        k_values = [1, 2, 5, 10, max(1, int(T/2))]
        # 去重
        k_values = sorted(set(k_values))

        print(f"\n  {'k':>4} {'|S(k)|':>12} {'|Type I|':>12} "
              f"{'|Remain|':>12} {'|S|/x':>10} {'|T1|/x':>10} "
              f"{'|R|/x':>10}")
        print(f"  {'─'*4} {'─'*12} {'─'*12} {'─'*12} {'─'*10} {'─'*10} {'─'*10}")

        for k in k_values:
            result = vaughan_decomposition(
                primes, psi_cumsum, Lambda, x, k, U
            )

            print(f"  {k:>4} {result['abs_S']:>12.2f} "
                  f"{result['abs_type1']:>12.2f} "
                  f"{result['abs_remainder']:>12.2f} "
                  f"{result['abs_S']/x:>10.4e} "
                  f"{result['abs_type1']/x:>10.4e} "
                  f"{result['abs_remainder']/x:>10.4e}")

        # 关键分析: Type I 的比例
        print(f"\n  Vaughan 分解统计:")
        print(f"  U = x^(1/3) = {U}")
        print(f"  sum_{{d<=U}} |mu(d)| = {sum(1 for d in range(1,U+1) if compute_mobius(U)[d] != 0)}")

    return


# ============================================================================
# 第四部分: psi 版本的 mu_hat 和一致界
# ============================================================================

def psi_uniform_bound(primes, psi_cumsum, Lambda, T_values):
    """
    用 psi 权重计算 mu_hat 的 k-加权一致界

    mu_hat_psi(k) = (1/psi(x)) * sum_{n<=x} Lambda(n) * n^{ik}
    注意: 这只包括质数 (Lambda(p)=ln p), 不包括质数幂 (贡献极小)

    对比:
    mu_hat_pi(k) = (1/pi(x)) * sum_{p<=x} p^{ik}
    """
    print("\n" + "=" * 70)
    print("  第四部分: psi 版本的一致界")
    print("=" * 70)

    n_max = len(psi_cumsum)

    for T in T_values:
        x = math.exp(T)
        ix = min(int(x), n_max - 1)
        if ix < 1000:
            continue

        psi_x = psi_cumsum[ix - 1]
        max_k = min(int(T), 20)
        k_vals = np.arange(1, max_k + 1)

        # 计算 mu_hat_psi(k) = (1/psi(x)) * sum_{n<=x} Lambda(n) * n^{ik}
        n_vals = np.arange(1, ix + 1, dtype=np.float64)
        ln_n = np.log(n_vals)
        Lambda_vals = Lambda[:ix]

        # 逐 k 计算 (避免大矩阵)
        k_mu = np.zeros(max_k)
        mu_hat_vals = np.zeros(max_k, dtype=complex)

        for i, k in enumerate(k_vals):
            phases_k = k * ln_n
            S_k = np.sum(Lambda_vals * np.exp(1j * phases_k))
            mu_hat_vals[i] = S_k / psi_x
            k_mu[i] = k * abs(mu_hat_vals[i])

        # 对比主项: psi 版本的主项
        # sum_{n<=x} Lambda(n) * n^{ik} ~ integral_1^x t^{ik} dt = x^{ik+1}/(ik+1)
        # 除以 psi(x) ~ x: ~ x^{ik}/(ik+1)
        # |主项| = 1/sqrt(1+k^2)
        main = 1.0 / np.sqrt(1.0 + k_vals**2)

        # 误差
        error = np.abs(mu_hat_vals) - main
        k_error = k_vals * np.abs(error)

        print(f"\n  T = {T:.2f} (x = {x:.0f}, psi(x) = {psi_x:.2f})")
        print(f"  {'k':>4} {'k*|mu_psi|':>12} {'k*main':>10} "
              f"{'k*|err|':>10} {'|mu_psi|':>10} {'main':>10}")
        print(f"  {'─'*4} {'─'*12} {'─'*10} {'─'*10} {'─'*10} {'─'*10}")

        for i in range(max_k):
            print(f"  {k_vals[i]:>4} {k_mu[i]:>12.6f} "
                  f"{k_vals[i]*main[i]:>10.6f} "
                  f"{k_error[i]:>10.6f} "
                  f"{abs(mu_hat_vals[i]):>10.6f} "
                  f"{main[i]:>10.6f}")

        print(f"\n  关键统计:")
        print(f"  max k*|mu_hat_psi| = {np.max(k_mu):.6f}")
        print(f"  max k*|error| = {np.max(k_error):.6f}")
        print(f"  max k*|error| * T = {np.max(k_error) * T:.6f}")

    return


# ============================================================================
# 第五部分: psi vs pi 对比 + 全变差分析
# ============================================================================

def psi_vs_pi_comparison(primes, psi_cumsum, Lambda, x_values):
    """
    对比 psi 版本和 pi 版本的 Fourier 误差积分

    关键问题: psi 版本的全变差是否比 pi 版本更小?
    """
    print("\n" + "=" * 70)
    print("  第五部分: psi vs pi 对比")
    print("=" * 70)

    n_max = len(psi_cumsum)

    # 预计算 Li(t) 的近似
    def li_approx_array(t_vals):
        ln_t = np.log(t_vals)
        return t_vals / ln_t * (1 + 1/ln_t + 2/ln_t**2 + 6/ln_t**3)

    for x in x_values:
        ix = min(int(x), n_max - 1)
        T = math.log(x)

        # psi 版本
        t_vals = np.arange(2, ix + 1, dtype=np.float64)
        e_psi = psi_cumsum[1:ix] - t_vals  # psi(t) - t

        # pi 版本 (在质数点)
        idx = int(np.searchsorted(primes, x, side='right'))
        sub_primes = primes[:idx].astype(np.float64)
        ln_p = np.log(sub_primes)
        li_p = li_approx_array(sub_primes)
        pi_t = np.arange(1, idx + 1, dtype=np.float64)
        e_pi = pi_t - li_p

        print(f"\n  x = {x:.0f} (T = {T:.2f})")
        print(f"\n  psi 版本:")
        print(f"    E_psi: min={np.min(e_psi):.2f}, max={np.max(e_psi):.2f}, "
              f"std={np.std(e_psi):.2f}")
        # TV(E_psi) = sum |E_psi(t+1) - E_psi(t)|
        # E_psi(t+1) - E_psi(t) = Lambda(t+1) - 1
        diffs_psi = np.diff(psi_cumsum[:ix]) - 1.0  # Lambda(t) - 1
        tv_psi = np.sum(np.abs(diffs_psi))
        print(f"    TV(E_psi) = {tv_psi:.2f}")
        print(f"    TV(E_psi)/x = {tv_psi/x:.6f}")
        print(f"    TV(E_psi)/(x/ln x) = {tv_psi/(x/T):.6f}")

        print(f"\n  pi 版本:")
        print(f"    E_pi: min={np.min(e_pi):.2f}, max={np.max(e_pi):.2f}, "
              f"std={np.std(e_pi):.2f}")
        # TV(E_pi) 在质数点: E_pi 在 p 处跳增 1, Li 连续
        # 所以 TV 在质数间 = Li 的递减量 + 1
        # 总 TV ~ pi(x) + Li(x) ~ 2x/ln x
        tv_pi_approx = idx + li_p[-1]
        print(f"    TV(E_pi) ~ pi(x) + Li(x) = {tv_pi_approx:.2f}")
        print(f"    TV(E_pi)/x = {tv_pi_approx/x:.6f}")

        print(f"\n  对比:")
        print(f"    TV(E_psi)/TV(E_pi) = {tv_psi/tv_pi_approx:.4f}")
        print(f"    std(E_psi)/std(E_pi) = {np.std(e_psi)/np.std(e_pi):.4f}")

        # Fourier 积分对比
        k_test = max(1, int(T / 3))
        ln_t = np.log(t_vals)

        # psi 版本
        j_psi_re = np.sum(e_psi / t_vals * np.cos(k_test * ln_t))
        j_psi_im = np.sum(e_psi / t_vals * np.sin(k_test * ln_t))
        j_psi = k_test * math.sqrt(j_psi_re**2 + j_psi_im**2)

        # pi 版本 (在质数点)
        ln_sp = np.log(sub_primes)
        j_pi_re = np.sum(e_pi / sub_primes * np.cos(k_test * ln_sp))
        j_pi_im = np.sum(e_pi / sub_primes * np.sin(k_test * ln_sp))
        j_pi = k_test * math.sqrt(j_pi_re**2 + j_pi_im**2)

        print(f"\n  Fourier 积分对比 (k = {k_test}):")
        print(f"    |J_psi| = {j_psi:.2f}")
        print(f"    |J_pi| = {j_pi:.2f}")
        print(f"    |J_psi|/|J_pi| = {j_psi/j_pi:.4f}" if j_pi > 0 else "")

    return


# ============================================================================
# 第六部分: 综合结论
# ============================================================================

def print_summary():
    """打印分析总结"""
    print("\n" + "=" * 70)
    print("  第六部分: 综合分析总结")
    print("=" * 70)

    summary = """
    ═══════════════════════════════════════════════════════════════
    psi 函数 + Vaughan 恒等式: 关键改进
    ═══════════════════════════════════════════════════════════════

    1. psi 函数 vs pi 函数:
       - psi(t) = sum_{p^k<=t} ln p, 权重为 ln p (不是 1)
       - E_psi(t) = psi(t) - t 的 TV 更好控制
       - TV(E_psi) = sum_{n<=x} |Lambda(n) - 1| ~ x (不是 2x/ln x!)
       - 但 TV(E_psi)/x ~ 1, 而 TV(E_pi)/(x/ln x) ~ 2
       - 关键: psi 版本的 Fourier 积分更自然 (无需 Li 近似)

    2. Vaughan 恒等式的力量:
       - 将 sum Lambda(n)*n^{ik} 分解为 Type I + Type II
       - Type I: 内部和可用积分近似 (光滑)
       - Type II: 双线性形式, 用 Cauchy-Schwarz 估计
       - mu(d) 的振荡提供额外消去

    3. 条件证明的强化:
       原始条件 C1: |J(x,k)| <= B*x/(k*ln^2 x)
       psi 版本: |J_psi(x,k)| <= B'*x/(k*ln x) (更弱但更自然)

       推导:
       J_psi 有界 => sup k*|mu_hat_psi| <= A
       => Delta_psi(T,C) = O(ln T/T)
       => RH

    4. 从 psi 回到素数:
       sum_{p<=x} p^{ik} = (1/ln x) * sum_{n<=x} Lambda(n)*n^{ik} + 小量
       (因为 Lambda(p) = ln p ~ ln x 对大多数质数)
       所以 mu_hat_pi ~ mu_hat_psi * (psi(x)/(x*ln x)) * ln x
       ~ mu_hat_psi (渐近等价)

    ═══════════════════════════════════════════════════════════════
    下一步: 严格化路径
    ═══════════════════════════════════════════════════════════════

    A) Type I 和的严格界:
       需要证明: |sum_{d<=U} mu(d)*d^{ik} * A(k,x/d)| <= C*x*ln(U)/sqrt(1+k^2)
       工具: mu(d) 的 PNT (sum_{d<=U} mu(d)*d^{ik} = O(U/sqrt(1+k^2)))
             + A(k,y) 的单调性

    B) Type II 和的严格界:
       需要证明: 双线性形式 <= C'*x/sqrt(1+k^2)
       工具: Cauchy-Schwarz + 大筛法不等式
             sum_{k=1}^{K} |sum_{n<=N} a_n * n^{ik}|^2 <= (N + K^2) * sum |a_n|^2

    C) 从 psi 回到 pi:
       需要控制: sum_{p<=x} (ln p - ln x) * p^{ik} / (psi(x))
       这是低阶修正, 可以用分部积分处理
    """
    print(summary)


# ============================================================================
# 主程序
# ============================================================================

def main():
    print("=" * 70)
    print("  条件证明 Phase 2: psi 函数 + Vaughan 恒等式")
    print("=" * 70)

    max_prime = 10**7
    print(f"\n  生成素数至 {max_prime:,}...")
    t0 = time.time()
    primes = collect_all_primes(max_prime)
    phases = compute_phases_optimized(primes)
    print(f"  完成: {len(primes):,} 个素数, 耗时 {time.time()-t0:.1f}s")

    x_values = [1e4, 1e5, 1e6, 1e7]
    T_values = [10.0, 12.0, 14.0, 16.0]

    # 第一部分: psi 函数计算
    psi_cumsum, Lambda, psi_errors = compute_psi_function(primes, max_prime)

    # 第二部分: psi 版本 Fourier 误差积分
    psi_fourier_error_integral(primes, psi_cumsum, Lambda, [1e5, 1e6, 1e7])

    # 第三部分: Vaughan 恒等式分解
    vaughan_analysis(primes, psi_cumsum, Lambda, [1e4, 1e5, 1e6])

    # 第四部分: psi 版本一致界
    psi_uniform_bound(primes, psi_cumsum, Lambda, T_values)

    # 第五部分: psi vs pi 对比
    psi_vs_pi_comparison(primes, psi_cumsum, Lambda, [1e5, 1e6, 1e7])

    # 第六部分: 总结
    print_summary()

    print("\n" + "=" * 70)
    print("  分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
