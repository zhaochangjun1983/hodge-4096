# -*- coding: utf-8 -*-
"""对比 x=10^6 vs x=10^7 的 J_psi(k) 峰值位置，验证截断效应"""
import numpy as np
import math, sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import collect_all_primes

max_prime = 10**7
print(f"生成素数至 {max_prime:,}...")
t0 = time.time()
primes = collect_all_primes(max_prime)
print(f"  {len(primes):,} 个素数, 耗时 {time.time()-t0:.1f}s")

n_max = max_prime + 1
Lambda_arr = np.zeros(n_max)
for p in primes:
    p_int = int(p)
    if p_int >= n_max: break
    ln_p = math.log(p_int)
    Lambda_arr[p_int] = ln_p
    pk = p_int * p_int
    while pk < n_max:
        Lambda_arr[pk] = ln_p
        pk_next = pk * p_int
        if pk_next >= n_max: break
        pk = pk_next
psi_cumsum = np.cumsum(Lambda_arr)

gamma_1 = 14.134725

for ix in [10**5, 10**6, 10**7]:
    print(f"\n{'='*70}")
    print(f"  x = {ix:,}")
    print(f"{'='*70}")
    
    n_vals = np.arange(1, ix + 1, dtype=np.float64)
    ln_n = np.log(n_vals)
    E_psi = psi_cumsum[:ix] - n_vals
    
    # 粗扫描 step=0.01
    k_vals = np.arange(13.0, 15.001, 0.01)
    J_vals = np.zeros(len(k_vals))
    
    for i, k in enumerate(k_vals):
        phases = k * ln_n
        integrand_re = E_psi / n_vals * np.cos(phases)
        integrand_im = E_psi / n_vals * np.sin(phases)
        re = np.trapz(integrand_re, n_vals)
        im = np.trapz(integrand_im, n_vals)
        J_vals[i] = math.sqrt(re**2 + im**2)
    
    max_idx = np.argmax(J_vals)
    max_k_coarse = k_vals[max_idx]
    max_J_coarse = J_vals[max_idx]
    
    # 精细扫描 step=0.001
    k_fine_min = max(13.0, max_k_coarse - 0.5)
    k_fine_max = min(15.0, max_k_coarse + 0.5)
    k_fine = np.arange(k_fine_min, k_fine_max + 0.0001, 0.001)
    J_fine = np.zeros(len(k_fine))
    
    for i, k in enumerate(k_fine):
        phases = k * ln_n
        integrand_re = E_psi / n_vals * np.cos(phases)
        integrand_im = E_psi / n_vals * np.sin(phases)
        re = np.trapz(integrand_re, n_vals)
        im = np.trapz(integrand_im, n_vals)
        J_fine[i] = math.sqrt(re**2 + im**2)
    
    max_idx_fine = np.argmax(J_fine)
    k_peak = k_fine[max_idx_fine]
    J_peak = J_fine[max_idx_fine]
    
    print(f"  粗扫描峰值: k={max_k_coarse:.2f}, |J|={max_J_coarse:.2f}")
    print(f"  精细峰值:   k={k_peak:.4f}, |J|={J_peak:.4f}")
    print(f"  gamma_1:    k=14.1347")
    print(f"  偏差:       {abs(k_peak - gamma_1):.4f}")
    
    # 打印峰值附近
    print(f"\n  峰值附近:")
    for i, k in enumerate(k_fine):
        if abs(k - k_peak) < 0.05:
            if abs(k - round(k * 100) / 100) < 0.0005:
                print(f"    k={k:.4f}  |J|={J_fine[i]:.4f}")

print(f"\n{'='*70}")
print(f"  收敛序列汇总")
print(f"{'='*70}")
print(f"  {'x':>10} {'k_peak':>10} {'|J|_peak':>10} {'偏差':>10}")
print(f"  {'─'*10} {'─'*10} {'─'*10} {'─'*10}")

# 重新计算汇总（避免存储）
results = []
for ix in [10**5, 10**6, 10**7]:
    n_vals = np.arange(1, ix + 1, dtype=np.float64)
    ln_n = np.log(n_vals)
    E_psi = psi_cumsum[:ix] - n_vals
    
    k_vals = np.arange(13.0, 15.001, 0.01)
    J_vals = np.zeros(len(k_vals))
    for i, k in enumerate(k_vals):
        phases = k * ln_n
        re = np.trapz(E_psi / n_vals * np.cos(phases), n_vals)
        im = np.trapz(E_psi / n_vals * np.sin(phases), n_vals)
        J_vals[i] = math.sqrt(re**2 + im**2)
    
    max_idx = np.argmax(J_vals)
    max_k = k_vals[max_idx]
    
    k_fine = np.arange(max(13.0, max_k-0.5), min(15.0, max_k+0.5)+0.0001, 0.001)
    J_fine = np.zeros(len(k_fine))
    for i, k in enumerate(k_fine):
        phases = k * ln_n
        re = np.trapz(E_psi / n_vals * np.cos(phases), n_vals)
        im = np.trapz(E_psi / n_vals * np.sin(phases), n_vals)
        J_fine[i] = math.sqrt(re**2 + im**2)
    
    max_idx_f = np.argmax(J_fine)
    results.append((ix, k_fine[max_idx_f], J_fine[max_idx_f], abs(k_fine[max_idx_f] - gamma_1)))
    print(f"  {ix:>10,} {k_fine[max_idx_f]:>10.4f} {J_fine[max_idx_f]:>10.2f} {abs(k_fine[max_idx_f] - gamma_1):>10.4f}")

print(f"\n  预期: x 增大 → k_peak 单调趋近 gamma_1=14.1347")
