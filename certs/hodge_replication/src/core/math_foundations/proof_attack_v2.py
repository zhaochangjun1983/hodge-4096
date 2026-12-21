# -*- coding: utf-8 -*-
"""
证明攻击计划 v2: 修正后的精确策略
=================================

v1 的错误: 假设 |mu_hat_T(k)| = O(1/k^2), 实际是 O(1/k)
v2 的修正: 目标是证明 |mu_hat_T(k)| = O(1/k) 对 k 直到 T 一致成立

═══════════════════════════════════════════════════════════════
修正后的证明逻辑链
═══════════════════════════════════════════════════════════════

已知 (素数定理):
    |mu_hat_T(k)| ~ 1/k  对固定 k, 当 x -> inf

需要证明:
    |mu_hat_T(k)| <= A/k  对所有 k <= T, 一致成立

如果成立:
    Delta(T,C) = sum_k |mu_hat_T(k)| * |g_hat_{I_T}(k)|
              <= sum_{k<=T} (A/k) * (C/T) + sum_{k>T} (A/k) * (1/k)
              = A*C*ln(T)/T + A/T
              = O(ln T / T)
    
    由定理 5.1: Delta(T,C) = O(ln T/T) => RH

═══════════════════════════════════════════════════════════════
为什么这不容易?
═══════════════════════════════════════════════════════════════

素数定理给出: mu_hat_T(k) -> 0 对每个固定 k
但 "对每个固定 k" != "对所有 k <= T 一致"

类比: f_n(x) = x/n -> 0 对每个固定 x
但 sup_{x<=n} f_n(x) = 1, 不趋于 0

所以 "逐点收敛" 不等于 "一致收敛"。
我们需要: sup_{1<=k<=T} k * |mu_hat_T(k)| <= A

这等价于: sup_{1<=k<=T} |sum_{p<=x} p^{ik}| / pi(x) * k <= A

即: |sum_{p<=x} p^{ik}| <= A * pi(x) / k  对所有 1<=k<=T

这恰好是解析数论中的 "指数和一致估计" 问题!

═══════════════════════════════════════════════════════════════
与经典结果的对比
═══════════════════════════════════════════════════════════════

经典结果 (Vinogradov):
    |sum_{p<=x} e^{i*k*ln p}| = O(x / (ln x)^{3/2})  对 k <= x
    
    这给出: |mu_hat_T(k)| = O(1/(ln x)^{1/2})  对 k <= x
    太粗糙! 需要 O(1/k), 不是 O(1/sqrt(ln x))

RH 下的结果:
    |sum_{p<=x} p^{ik}| = O(x^{1/2} * ln^2 x)  对所有 k
    
    这给出: |mu_hat_T(k)| = O(ln^2(x) / x^{1/2})
    对 k <= T = ln x, 这比 1/k 小得多!
    但这是以 RH 为前提的...

我们需要的 (等价于 RH):
    |sum_{p<=x} p^{ik}| = O(x / (k * ln x))  对 1 <= k <= T
    
    即: |mu_hat_T(k)| = O(1/(k * ln x) * ln x) = O(1/k)
    
    注意: 这里 O 常数必须与 x 无关!

═══════════════════════════════════════════════════════════════
分阶段攻击计划 (v2)
═══════════════════════════════════════════════════════════════

Phase 1: 数值验证一致估计
    计算 sup_{1<=k<=T} k * |mu_hat_T(k)| 对多个 T 值
    验证这个上确界是否有界

Phase 2: 利用 Vaughan 恒等式分解
    将 sum_{p<=x} p^{ik} 分解为:
    - Type I 和: sum_{m<=M} sum_{n<=N} a_m b_n (mn)^{ik}
    - Type II 和: 双线性形式
    
    对 Type I/II 和应用 van der Corput / Weyl 方法

Phase 3: 建立一致界
    利用大筛法 + Vaughan 恒等式:
    sum_{k=1}^K |sum_{p<=x} p^{ik}|^2 <= (x + K^2) * pi(x)
    
    这给出 L^2 平均意义下的界:
    平均 |mu_hat_T(k)|^2 <= (x + k^2) / pi(x)
    
    需要改进为逐点界: 从 L^2 到 L^infty

Phase 4: 从一致估计到 RH
    如果 sup_{k<=T} k * |mu_hat_T(k)| <= A:
    -> Delta(T,C) = O(ln T / T)
    -> 由定理 5.1, RH 成立
"""

import numpy as np
import math
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import (
    collect_all_primes, compute_phases_optimized
)


def phase1_uniform_bound(primes, phases, T_values):
    """
    Phase 1: 数值验证 sup_{1<=k<=T} k * |mu_hat_T(k)| 是否有界。
    """
    print("=" * 70)
    print("  Phase 1: 一致界验证")
    print("  计算 sup_{1<=k<=T} k * |mu_hat_T(k)|")
    print("=" * 70)
    
    results = {}
    
    for T in T_values:
        x = math.exp(T)
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
        
        sub_phases = phases[:idx]
        pi_x = idx
        
        # 计算 k = 1 到 T 的傅里叶系数
        max_k = int(T)
        k_vals = np.arange(1, max_k + 1)
        exponents = np.outer(k_vals, sub_phases)
        magnitudes = np.abs(np.mean(np.exp(1j * exponents), axis=1))
        
        # k * |mu_hat(k)|
        k_times_mag = k_vals * magnitudes
        
        # 统计
        sup_val = np.max(k_times_mag)
        mean_val = np.mean(k_times_mag)
        median_val = np.median(k_times_mag)
        
        # 分段统计
        n_segments = 5
        seg_size = max_k // n_segments
        
        print(f"\n  T = {T:.2f} (x = {x:.0f}, pi(x) = {pi_x:,}, max_k = {max_k})")
        print(f"  sup k*|mu_hat(k)| = {sup_val:.6f}")
        print(f"  mean = {mean_val:.6f}, median = {median_val:.6f}")
        
        print(f"\n  {'k 范围':>12} {'sup':>10} {'mean':>10} {'max':>10}")
        print(f"  {'─'*12} {'─'*10} {'─'*10} {'─'*10}")
        
        for s in range(n_segments):
            start = s * seg_size
            end = min((s + 1) * seg_size, max_k)
            segment = k_times_mag[start:end]
            print(f"  {start+1:>5}-{end:<5} {np.max(segment):>10.4f} "
                  f"{np.mean(segment):>10.4f} {np.max(segment):>10.4f}")
        
        results[T] = {
            'sup': sup_val,
            'mean': mean_val,
            'max_k': max_k,
        }
    
    # 检查 sup 是否随 T 增长
    print(f"\n  {'T':>6} {'sup k*|mu_hat|':>14} {'max_k':>8} {'sup/ln(T)':>12}")
    print(f"  {'─'*6} {'─'*14} {'─'*8} {'─'*12}")
    
    for T, r in results.items():
        sup_ln = r['sup'] / math.log(T) if T > 1 else 0
        print(f"  {T:>6.1f} {r['sup']:>14.6f} {r['max_k']:>8} {sup_ln:>12.4f}")
    
    return results


def phase2_shrinking_arc_from_fourier(primes, phases, T_values):
    """
    Phase 2: 直接从傅里叶系数计算收缩弧偏差。
    
    Delta(T,C) = sup_{I_T} |sum_k mu_hat_T(k) * g_hat_{I_T}(k)|
    
    对中心在 theta_0, 长度 L = C/T 的弧:
    g_hat(k) = (1/(2*pi)) * integral_{theta_0}^{theta_0+L} e^{-ik*theta} dtheta
             = (e^{-ik*theta_0} - e^{-ik*(theta_0+L)}) / (2*pi*i*k)
             = e^{-ik*(theta_0+L/2)} * sin(kL/2) / (pi*k)
    
    |g_hat(k)| = |sin(kL/2)| / (pi*|k|)
               <= min(L/(2*pi), 1/(pi*|k|))
    
    所以:
    Delta(T,C) <= sum_{k!=0} |mu_hat_T(k)| * |g_hat(k)|
                = sum_{k!=0} |mu_hat_T(k)| * |sin(kL/2)| / (pi*|k|)
    """
    print("\n" + "=" * 70)
    print("  Phase 2: 从傅里叶系数直接计算收缩弧偏差")
    print("=" * 70)
    
    for T in T_values:
        x = math.exp(T)
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
        
        sub_phases = phases[:idx]
        pi_x = idx
        
        # 计算傅里叶系数 (k 到足够大)
        max_k = min(int(T * 10), 500)  # k 到 10T
        k_vals = np.arange(1, max_k + 1)
        exponents = np.outer(k_vals, sub_phases)
        mu_hat = np.mean(np.exp(1j * exponents), axis=1)
        mu_hat_abs = np.abs(mu_hat)
        
        print(f"\n  T = {T:.2f} (x = {x:.0f}, max_k = {max_k})")
        print(f"  {'C':>4} {'弧长 L':>10} {'Fourier 偏差':>14} "
              f"{'直接偏差':>12} {'ln(T)/T':>10} {'ratio':>8}")
        print(f"  {'─'*4} {'─'*10} {'─'*14} {'─'*12} {'─'*10} {'─'*8}")
        
        for C in [0.5, 1.0, 2.0, 5.0]:
            L = C / T
            
            # Fourier 估计: sum |mu_hat(k)| * |sin(kL/2)| / (pi*k)
            fourier_dev = 0.0
            for k in range(1, max_k + 1):
                g_hat = abs(math.sin(k * L / 2)) / (math.pi * k)
                fourier_dev += mu_hat_abs[k-1] * g_hat
            
            # 乘以 2 (正负 k)
            fourier_dev *= 2
            
            # 直接偏差 (从之前的计算)
            ln_T_over_T = math.log(T) / T
            ratio = fourier_dev / ln_T_over_T if ln_T_over_T > 0 else 0
            
            print(f"  {C:>4.1f} {L:>10.6f} {fourier_dev:>14.8f} "
                  f"{'--':>12} {ln_T_over_T:>10.6f} {ratio:>8.2f}")
    
    return


def phase3_uniform_estimate(primes, phases, T_values):
    """
    Phase 3: 直接验证 |sum_{p<=x} p^{ik}| <= A * pi(x) / k
    即: k * |sum_{p<=x} p^{ik}| / pi(x) <= A
    """
    print("\n" + "=" * 70)
    print("  Phase 3: 指数和一致估计")
    print("  验证: |sum_{p<=x} p^{ik}| <= A * pi(x) / k")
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
        exponents = np.outer(k_vals, sub_phases)
        
        # sum_{p<=x} p^{ik} = pi(x) * mu_hat_T(k)
        sums = pi_x * np.mean(np.exp(1j * exponents), axis=1)
        sums_abs = np.abs(sums)
        
        # 检查: |sum| * k / pi(x) <= A ?
        # 即: k * |mu_hat(k)| <= A
        k_times_mu = k_vals * sums_abs / pi_x
        
        # 也检查: |sum| * k <= A * pi(x) / k ?
        # 即: |sum| * k^2 / pi(x) <= A ?
        k2_times_mu = k_vals**2 * sums_abs / pi_x
        
        print(f"\n  T = {T:.2f} (x = {x:.0f}, pi(x) = {pi_x:,})")
        print(f"  {'k':>5} {'|sum p^ik|':>14} {'k*|sum|/pi':>14} "
              f"{'k^2*|sum|/pi':>14} {'pi/k':>12}")
        print(f"  {'─'*5} {'─'*14} {'─'*14} {'─'*14} {'─'*12}")
        
        for i in range(min(20, max_k)):
            k = k_vals[i]
            print(f"  {k:>5} {sums_abs[i]:>14.2f} {k_times_mu[i]:>14.6f} "
                  f"{k2_times_mu[i]:>14.4f} {pi_x/k:>12.1f}")
        
        # 关键统计
        print(f"\n  sup k*|mu_hat(k)| = {np.max(k_times_mu):.6f}")
        print(f"  sup k^2*|mu_hat(k)| = {np.max(k2_times_mu):.6f}")
        print(f"  (如果 sup k*|mu_hat| 有界, 则一致估计成立)")


def main():
    print("=" * 70)
    print("  证明攻击计划 v2: 修正后的精确策略")
    print("=" * 70)
    
    max_prime = 10**7
    print(f"\n  生成素数至 {max_prime:,}...")
    t0 = time.time()
    primes = collect_all_primes(max_prime)
    phases = compute_phases_optimized(primes)
    print(f"  完成: {len(primes):,} 个素数, 耗时 {time.time()-t0:.1f}s")
    
    T_values = [8.0, 10.0, 12.0, 14.0, 16.0]
    
    phase1_uniform_bound(primes, phases, T_values)
    phase2_shrinking_arc_from_fourier(primes, phases, T_values)
    phase3_uniform_estimate(primes, phases, T_values)
    
    print("\n" + "=" * 70)
    print("  分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
