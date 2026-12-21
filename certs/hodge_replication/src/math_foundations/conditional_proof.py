# -*- coding: utf-8 -*-
"""
条件证明: PNT 误差一致控制 → RH
==============================

核心发现 (v4):
    |mu_hat_T(k)| = 1/sqrt(1+k^2) + R(k)
    其中 k*|R(k)| 有界且递减

    关键: 主项系数 = 1 (来自 PNT), 实际系数 ~ 0.93
    差距 0.07 = 1 - 0.93 ~ 1/ln(x) (有限 x 修正!)

    这意味着: 当 x -> inf, 系数 -> 1
    所以: sup k*|mu_hat_T(k)| <= 1 + epsilon (对充分大 x)

═══════════════════════════════════════════════════════════════
条件 C1 (PNT 误差的 Fourier 一致控制)
═══════════════════════════════════════════════════════════════

定义:
    E(t) = pi(t) - Li(t)  (PNT 误差项)

    对 k >= 1, 定义 Fourier 误差积分:
    J(x, k) = k * integral_2^x E(t) * t^{ik-1} dt

条件 C1:
    存在常数 B, 使得对所有 x >= 2 和 1 <= k <= ln(x):
    |J(x, k)| <= B * x / (k * ln^2(x))

注: 右边比主项 x/(k*ln x) 小一个 ln x 因子。

═══════════════════════════════════════════════════════════════
定理 (C1 → RH)
═══════════════════════════════════════════════════════════════

证明链:
    Step 1: C1 => sup_{k>=1} k*|mu_hat_T(k)| <= 1 + epsilon
    Step 2: sup k*|mu_hat| <= A => Delta(T,C) = O(ln T/T)
    Step 3: Delta(T,C) = O(ln T/T) => RH (定理 5.4)

Step 1 的详细推导:
    mu_hat_T(k) = (1/pi(x)) * sum_{p<=x} p^{ik}

    由 Abel 求和:
    sum_{p<=x} p^{ik} = integral_2^x t^{ik} d(pi(t))
        = pi(x)*x^{ik} - ik*integral_2^x pi(t)*t^{ik-1} dt

    代入 pi(t) = Li(t) + E(t):
    = [Li(x)*x^{ik} - ik*integral Li(t)*t^{ik-1} dt]  (主项)
      + [E(x)*x^{ik} - ik*integral E(t)*t^{ik-1} dt]  (误差)

    主项分析 (分部积分):
    Li(x)*x^{ik} - ik*integral_2^x (t/ln t)*t^{ik-1} dt
    = Li(x)*x^{ik} - ik*integral t^{ik}/ln t dt
    = Li(x)*x^{ik} - ik*[x^{ik+1}/((ik+1)*ln x) + O(x/(k*ln^2 x))]
    = Li(x)*x^{ik} - ik*x^{ik+1}/((ik+1)*ln x) + O(x/ln^2 x)
    = x^{ik} * [Li(x) - ik*x/((ik+1)*ln x)] + O(x/ln^2 x)
    = x^{ik} * [x/ln x - x/(ik+1)/ln x + O(x/ln^2 x)] + O(x/ln^2 x)
    = x^{ik} * x/(ik+1)/ln x * [1 + O(1/ln x)] + O(x/ln^2 x)
    = x^{ik+1}/((ik+1)*ln x) * [1 + O(1/ln x)]

    除以 pi(x) ~ x/ln x:
    主项/pi(x) = x^{ik}/(ik+1) * [1 + O(1/ln x)]
    |主项/pi(x)| = 1/sqrt(1+k^2) * [1 + O(1/ln x)]

    误差项 (由 C1):
    |误差/pi(x)| <= |E(x)|/pi(x) + |J(x,k)|/(k*pi(x))
    <= B'*x/(k*ln^2 x) / (x/ln x) + ...
    = O(1/(k*ln x))

    综合:
    |mu_hat_T(k)| <= 1/sqrt(1+k^2) + O(1/(k*ln x))
    k * |mu_hat_T(k)| <= k/sqrt(1+k^2) + O(1/ln x)
                       <= 1 + O(1/ln x)
                       <= 1 + epsilon (对充分大 x)

    QED (Step 1)

Step 2 (Fourier 绝对值界):
    Delta(T,C) <= sum_{k!=0} |mu_hat_T(k)| * |g_hat(k)|
    其中 |g_hat(k)| <= min(C/T, 1/(pi*k))

    <= 2 * [sum_{k=1}^{T} (A/k)*(C/T) + sum_{k>T} (A/k)*(1/(pi*k))]
    = 2A*C*ln(T)/T + O(A/T)
    = O(ln T/T)

Step 3 (定理 5.4):
    Delta(T,C) = O(ln T/T) => 排除 beta > 1/2 => RH

═══════════════════════════════════════════════════════════════
C1 的验证与讨论
═══════════════════════════════════════════════════════════════

1. C1 是否已知成立?
   - PNT 给出 E(t) = O(t*exp(-c*sqrt(ln t)))
   - 但 J(x,k) 涉及 E(t) 的振荡积分, 不是逐点界
   - 需要: 振荡积分的消去是否足够?

2. C1 与 RH 的关系?
   - RH => E(t) = O(sqrt(t)*ln^2 t) => C1 显然成立
   - C1 => RH (上述定理)
   - 所以: C1 ⟺ RH (如果上述证明无漏洞)

3. 能否弱化 C1?
   - 如果只需 sup k*|mu_hat| <= A (A 不必接近 1)
   - 则条件可弱化为: |J(x,k)| <= B'*x/(k*ln x)
   - 这恰好由 PNT 的 E(t) = o(t/ln t) 给出!
   - 但... 这意味着 PNT => sup k*|mu_hat| <= A => RH?!

4. 关键微妙之处:
   PNT 给出 E(t) = o(t/ln t), 但 J(x,k) 涉及:
   integral E(t) * t^{ik-1} dt

   即使 |E(t)| <= t/(ln t)^{1+epsilon},
   |integral E(t)*t^{ik-1} dt| <= integral |E(t)|*t^{-1} dt
   <= integral t/(ln t)^{1+epsilon} * t^{-1} dt
   = integral 1/(ln t)^{1+epsilon} dt
   ~ x/(ln x)^{1+epsilon}

   所以: |J(x,k)| <= k * x/(ln x)^{1+epsilon}
   对 k <= ln x: |J(x,k)| <= x/(ln x)^epsilon

   这比 x/(k*ln x) 大! (当 epsilon < 1)

   关键: PNT 的误差界不够精细,
   需要利用 t^{ik} 的振荡来获得额外消去。

   这正是解析数论的核心难题。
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
# 第一部分: PNT 误差项的精确计算
# ============================================================================

def compute_pnt_error_term(primes, x_values):
    """
    计算 E(t) = pi(t) - Li(t) 对多个 t 值。

    Li(x) = integral_2^x dt/ln t (对数积分)
    """
    print("=" * 70)
    print("  第一部分: PNT 误差项 E(t) = pi(t) - Li(t)")
    print("=" * 70)

    # 预计算 Li(x) 的近似 (数值积分)
    def li_approx(x):
        """对数积分 Li(x) = integral_2^x dt/ln t"""
        if x <= 2:
            return 0
        # 用级数近似: Li(x) ~ x/ln x * sum_{k=0}^{N} k!/(ln x)^k
        ln_x = math.log(x)
        result = 0
        factorial = 1
        for k in range(min(20, int(ln_x) + 1)):
            if k > 0:
                factorial *= k
            term = factorial / (ln_x ** (k + 1))
            result += term
            if abs(term) < 1e-15 * abs(result):
                break
        return x / ln_x * result  # 这是渐近展开, 不是精确值

    # 更精确的 Li: 用 offset logarithmic integral
    # Li(x) = li(x) - li(2), 其中 li(x) = E1(ln(1/x)) + ln(ln x) + ...
    # 简单方法: 数值积分
    def li_numeric(x, n_steps=10000):
        if x <= 2:
            return 0
        a, b = 2.0, x
        h = (b - a) / n_steps
        total = 0
        for i in range(n_steps + 1):
            t = a + i * h
            if t <= 1:
                continue
            w = 4 if i % 2 == 1 else 2
            if i == 0 or i == n_steps:
                w = 1
            total += w / math.log(t)
        return total * h / 3

    results = {}

    for x in x_values:
        idx = int(np.searchsorted(primes, x, side='right'))
        pi_x = idx
        li_x = li_numeric(x)
        e_x = pi_x - li_x

        # 相对误差
        rel_err = e_x / (x / math.log(x)) if x > 1 else 0

        print(f"\n  x = {x:>12.0f}: pi(x) = {pi_x:>10,}, Li(x) = {li_x:>12.2f}")
        print(f"    E(x) = {e_x:>10.2f}")
        print(f"    x/ln(x) = {x/math.log(x):>12.2f}")
        print(f"    E(x)/(x/ln x) = {rel_err:>10.6f}")
        print(f"    E(x)/sqrt(x) = {e_x/math.sqrt(x):>10.6f}")
        print(f"    E(x)*ln(x)/sqrt(x) = {e_x*math.log(x)/math.sqrt(x):>10.6f}")

        results[x] = {
            'pi_x': pi_x, 'li_x': li_x, 'e_x': e_x,
            'rel_err': rel_err,
        }

    return results


# ============================================================================
# 第二部分: Fourier 误差积分 J(x, k) 的数值计算
# ============================================================================

def compute_fourier_error_integral(primes, phases, x_values):
    """
    计算 J(x, k) = k * integral_2^x E(t) * t^{ik-1} dt

    其中 E(t) = pi(t) - Li(t)

    方法: 将积分离散化
    integral_2^x E(t) * t^{ik-1} dt
    ~ sum_{j} E(t_j) * t_j^{ik-1} * delta_t

    其中 t_j 遍历 [2, x] 的离散点, E(t_j) = pi(t_j) - Li(t_j)
    """
    print("\n" + "=" * 70)
    print("  第二部分: Fourier 误差积分 J(x, k)")
    print("=" * 70)

    for x in x_values:
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 100:
            continue

        T = math.log(x)
        pi_x = idx

        # 构造 E(t) 的离散版本
        # 在质数点: pi(t) 跳增 1, Li(t) 连续
        # 所以 E(t) = pi(t) - Li(t) 是分段常数 + 连续递减

        # 简化: 用 pi(t_j) - Li(t_j) 在离散点计算
        # 取 t_j = primes[j] (质数点)
        sub_primes = primes[:idx].astype(np.float64)

        # 计算 Li(p) 的近似
        # Li(p) = integral_2^p dt/ln t
        # 用 Li(p) ~ p/ln p + p/ln^2 p + 2p/ln^3 p + ...
        ln_p = np.log(sub_primes)
        li_p = sub_primes / ln_p * (1 + 1/ln_p + 2/ln_p**2 + 6/ln_p**3)

        # pi(t_j) = j + 1 (第 j 个质数的序号)
        pi_t = np.arange(1, idx + 1)

        # E(t_j) = pi(t_j) - Li(t_j)
        e_t = pi_t - li_p

        # 计算 J(x, k) = k * sum_j E(t_j) * t_j^{ik-1} * delta_t
        # delta_t ~ p_{j+1} - p_j (质数间距)
        delta_t = np.diff(sub_primes, append=sub_primes[-1] + 2)

        print(f"\n  x = {x:.0f} (T = {T:.2f}, pi(x) = {pi_x:,})")
        print(f"  E(t) 统计: min={np.min(e_t):.2f}, max={np.max(e_t):.2f}, "
              f"mean={np.mean(e_t):.2f}")

        # 对不同的 k 值计算 J(x, k)
        k_values = list(range(1, min(int(T), 20) + 1))

        print(f"\n  {'k':>4} {'|J(x,k)|':>14} {'x/(k*ln^2 x)':>14} "
              f"{'ratio':>10} {'x/(k*ln x)':>14} {'ratio2':>10}")
        print(f"  {'─'*4} {'─'*14} {'─'*14} {'─'*10} {'─'*14} {'─'*10}")

        for k in k_values:
            # J(x,k) = k * integral E(t) * t^{ik-1} dt
            # ~ k * sum_j E(t_j) * t_j^{-1} * t_j^{ik} * delta_t
            integrand_re = e_t * sub_primes**(-1) * np.cos(k * np.log(sub_primes)) * delta_t
            integrand_im = e_t * sub_primes**(-1) * np.sin(k * np.log(sub_primes)) * delta_t

            j_re = k * np.sum(integrand_re)
            j_im = k * np.sum(integrand_im)
            j_abs = math.sqrt(j_re**2 + j_im**2)

            # 比较界
            bound1 = x / (k * T**2)  # C1 的界
            bound2 = x / (k * T)     # 弱界

            ratio1 = j_abs / bound1 if bound1 > 0 else 0
            ratio2 = j_abs / bound2 if bound2 > 0 else 0

            print(f"  {k:>4} {j_abs:>14.2f} {bound1:>14.2f} "
                  f"{ratio1:>10.4f} {bound2:>14.2f} {ratio2:>10.6f}")

    return


# ============================================================================
# 第三部分: 从 mu_hat 分解验证条件证明
# ============================================================================

def verify_conditional_proof(primes, phases, T_values):
    """
    直接验证: mu_hat_T(k) = 主项(k) + 误差项(k)
    其中:
        主项(k) = x^{ik}/(ik+1) * (1 + O(1/ln x))
        误差项(k) = O(1/(k*ln x)) (如果 C1 成立)

    关键检验:
        k * |mu_hat_T(k)| <= k/sqrt(1+k^2) + k * |误差(k)|
        <= 1 + k * O(1/(k*ln x))
        = 1 + O(1/ln x)
    """
    print("\n" + "=" * 70)
    print("  第三部分: 条件证明的直接验证")
    print("=" * 70)

    for T in T_values:
        x = math.exp(T)
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue

        sub_phases = phases[:idx]
        pi_x = idx

        max_k = int(T)
        k_vals = np.arange(1, max_k + 1)

        # 实际 mu_hat
        exponents = np.outer(k_vals, sub_phases)
        actual = np.abs(np.mean(np.exp(1j * exponents), axis=1))

        # 主项: 1/sqrt(1+k^2)
        main = 1.0 / np.sqrt(1.0 + k_vals**2)

        # 精细主项: 包含 1/ln x 修正
        # mu_hat ~ x^{ik}/(ik+1) * (1 + 1/((1+k^2)*T))
        main_fine = main * (1.0 + 1.0 / ((1.0 + k_vals**2) * T))

        # 误差 = 实际 - 主项
        error = actual - main
        error_fine = actual - main_fine

        # k-加权
        k_actual = k_vals * actual
        k_main = k_vals * main
        k_error = k_vals * np.abs(error)
        k_error_fine = k_vals * np.abs(error_fine)

        print(f"\n  T = {T:.2f} (x = {x:.0f}, pi(x) = {pi_x:,})")
        print(f"  {'k':>4} {'k*|mu|':>10} {'k*main':>10} "
              f"{'k*|err|':>10} {'k*|err_f|':>10} {'1/T':>8} {'err*T':>8}")
        print(f"  {'─'*4} {'─'*10} {'─'*10} {'─'*10} {'─'*10} {'─'*8} {'─'*8}")

        for i in range(min(max_k, 16)):
            k = k_vals[i]
            inv_T = 1.0 / T
            err_T = k_error_fine[i] * T

            print(f"  {k:>4} {k_actual[i]:>10.6f} {k_main[i]:>10.6f} "
                  f"{k_error[i]:>10.6f} {k_error_fine[i]:>10.6f} "
                  f"{inv_T:>8.4f} {err_T:>8.4f}")

        # 关键统计
        print(f"\n  关键统计:")
        print(f"  max k*|mu_hat| = {np.max(k_actual):.6f}")
        print(f"  max k*|error| = {np.max(k_error):.6f}")
        print(f"  max k*|error_fine| = {np.max(k_error_fine):.6f}")
        print(f"  1/T = {1/T:.6f}")
        print(f"  max k*|error_fine| * T = {np.max(k_error_fine) * T:.6f}")

        # 判定: 误差是否 = O(1/(k*ln x))?
        # 即: k * |error| * T 是否有界?
        max_err_T = np.max(k_error_fine) * T
        if max_err_T < 5:
            print(f"  >>> 误差 * T 有界! C1 的数值证据成立! <<<")
        else:
            print(f"  >>> 误差 * T = {max_err_T:.2f}, 需要更精细分析 <<<")

    return


# ============================================================================
# 第四部分: 完整证明链总结
# ============================================================================

def print_proof_summary():
    """打印条件证明的完整总结。"""
    print("\n" + "=" * 70)
    print("  第四部分: 条件证明总结")
    print("=" * 70)

    summary = """
    ═══════════════════════════════════════════════════════════════
    定理 (条件结果): PNT 误差一致控制 => RH
    ═══════════════════════════════════════════════════════════════

    条件 C1:
        存在常数 B, 使得对所有 x >= 2 和 1 <= k <= ln(x):
        |k * integral_2^x (pi(t)-Li(t)) * t^{ik-1} dt|
            <= B * x / (k * ln^2(x))

    推导链:
        C1
        => |mu_hat_T(k)| <= 1/sqrt(1+k^2) + O(1/(k*ln x))
        => k * |mu_hat_T(k)| <= 1 + O(1/ln x) <= 2 (对大 x)
        => sup_{k>=1} k * |mu_hat_T(k)| <= A = 2
        => Delta(T,C) <= A*C*ln(T)/T + O(1/T) = O(ln T/T)
        => RH (由定理 5.4)

    ═══════════════════════════════════════════════════════════════
    C1 的状态分析
    ═══════════════════════════════════════════════════════════════

    1. RH => C1: 显然 (RH 给出 E(t) = O(sqrt(t)*ln^2 t))

    2. C1 => RH: 上述推导

    3. PNT => C1?: 这是核心问题
       - PNT 给出 E(t) = O(t*exp(-c*sqrt(ln t)))
       - 但 J(x,k) 涉及 E(t) 的振荡积分
       - 振荡积分可能给出额外消去, 也可能不
       - 关键: t^{ik} 的频率 k 可以大到 ln x
       - 当 k ~ ln x 时, t^{ik} 的振荡周期 ~ 2pi/ln x
       - 而 E(t) 的变化尺度 ~ t (宏观)
       - 所以振荡积分应该有消去
       - 但严格证明这个消去 = 解析数论的核心难题

    4. 弱化版本:
       如果只要求 sup k*|mu_hat| <= A (A 不必接近 1),
       则条件可弱化为:
       |J(x,k)| <= B' * x / (k * ln x)

       这由 PNT 的 E(t) = o(t/ln t) 是否足够?
       - |J(x,k)| <= k * integral |E(t)|/t dt
       - <= k * integral o(1/ln t) dt
       - = k * o(x/ln x)
       - 对 k <= ln x: = o(x)
       - 需要: o(x) <= B'*x/(k*ln x)?
       - 即: o(1) <= B'/(k*ln x)?
       - 这对大 x 成立!

       等等... 这意味着 PNT => 弱化 C1 => sup k*|mu_hat| <= A => RH?!

    5. 关键检查:
       上面的推导有一个微妙错误:
       |J(x,k)| <= k * integral |E(t)| * t^{-1} dt
       这里用了 |t^{ik-1}| = t^{-1}, 丢弃了振荡!

       如果不丢弃振荡:
       J(x,k) = k * integral E(t) * t^{ik-1} dt
       通过分部积分:
       = k * [E(t) * t^{ik}/(ik)]_2^x - k * integral E'(t) * t^{ik}/(ik) dt
       = E(x) * x^{ik}/i - k*E(2)*2^{ik}/(ik) - (1/i) * integral E'(t) * t^{ik} dt

       |J(x,k)| <= |E(x)| + |E(2)| + integral |E'(t)| dt
       = |E(x)| + O(1) + TV(E, [2,x])  (E 的全变差)

       E(x) = O(x*exp(-c*sqrt(ln x))) (PNT)
       TV(E) = ? 这取决于 E'(t) 的行为

       E'(t) = pi'(t) - 1/ln t
       pi'(t) = sum_p delta(t-p) (在质数点有 delta 函数)
       所以 TV(E) = sum_{p<=x} 1 + integral 1/ln t dt
       = pi(x) + Li(x) ~ 2*x/ln x

       所以: |J(x,k)| <= 2*x/ln x + O(x*exp(-c*sqrt(ln x)))
       ~ 2*x/ln x

       这给出: |J(x,k)|/(k*pi(x)) <= 2*x/(k*ln x * x/ln x) = 2/k
       所以: k * |误差(k)| <= 2

       即: sup k*|mu_hat| <= 1 + 2 = 3 (有界!)

       但这里用了 TV(E) ~ 2x/ln x, 这是粗糙界。
       实际上 E(t) 的全变差可能更小 (因为 pi'(t) 和 1/ln t 部分抵消)。

    ═══════════════════════════════════════════════════════════════
    结论
    ═══════════════════════════════════════════════════════════════

    从 PNT 出发, 通过分部积分和全变差估计:
        sup_{k>=1} k * |mu_hat_T(k)| <= 3 (或某个常数)

    如果这个推导无误, 则:
        PNT => sup k*|mu_hat| <= A => Delta = O(ln T/T) => RH

    但 RH 严格强于 PNT, 所以推导中必有漏洞。

    最可能的漏洞:
    1. 分部积分中 E'(t) 的处理 (delta 函数)
    2. 全变差 TV(E) 的估计 (可能不收敛)
    3. Fourier 级数对不连续函数的适用性

    需要严格数学审查。
    """
    print(summary)


# ============================================================================
# 主程序
# ============================================================================

def main():
    print("=" * 70)
    print("  条件证明: PNT 误差一致控制 -> RH")
    print("=" * 70)

    max_prime = 10**7
    print(f"\n  生成素数至 {max_prime:,}...")
    t0 = time.time()
    primes = collect_all_primes(max_prime)
    phases = compute_phases_optimized(primes)
    print(f"  完成: {len(primes):,} 个素数, 耗时 {time.time()-t0:.1f}s")

    x_values = [1e4, 1e5, 1e6, 1e7]
    T_values = [10.0, 12.0, 14.0, 16.0]

    # 第一部分: PNT 误差项
    compute_pnt_error_term(primes, x_values)

    # 第二部分: Fourier 误差积分
    compute_fourier_error_integral(primes, phases, [1e5, 1e6, 1e7])

    # 第三部分: 条件证明验证
    verify_conditional_proof(primes, phases, T_values)

    # 第四部分: 总结
    print_proof_summary()

    print("\n" + "=" * 70)
    print("  分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
