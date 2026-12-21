# -*- coding: utf-8 -*-
"""高分辨率扫描 k in [13, 15]，精确定位 |J_psi(k)| 尖峰，对比 gamma_1 = 14.1347"""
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

ix = 10**7
psi_x = psi_cumsum[ix - 1]
n_vals = np.arange(1, ix + 1, dtype=np.float64)
ln_n = np.log(n_vals)
L = Lambda_arr[:ix]
E_psi = psi_cumsum[:ix] - n_vals  # E_psi(t) = psi(t) - t, psi_cumsum[t-1]=psi(t)

# ============================================================
# 第一部分: 高分辨率扫描 |J_psi(k)|, k in [13, 15], step=0.01
# ============================================================
print("\n" + "="*70)
print("  高分辨率扫描: |J_psi(k)|, k in [13.00, 15.00], step=0.01")
print("  gamma_1 = 14.134725...")
print("="*70)

k_vals = np.arange(13.0, 15.001, 0.01)
J_vals = np.zeros(len(k_vals))

print(f"\n  {'k':>8} {'|J_psi|':>14} {'Re(J)':>14} {'Im(J)':>14}")
print(f"  {'─'*8} {'─'*14} {'─'*14} {'─'*14}")

max_J = 0
max_k = 0
for i, k in enumerate(k_vals):
    # J_psi = integral E_psi(t)/t * e^{ik ln t} dt (trapezoidal)
    phases = k * ln_n
    integrand_re = E_psi / n_vals * np.cos(phases)
    integrand_im = E_psi / n_vals * np.sin(phases)
    re = np.trapz(integrand_re, n_vals)
    im = np.trapz(integrand_im, n_vals)
    J_vals[i] = math.sqrt(re**2 + im**2)
    
    if J_vals[i] > max_J:
        max_J = J_vals[i]
        max_k = k
    
    # 只打印每 0.1 的值和极值附近
    if abs(k - round(k * 10) / 10) < 0.005:
        print(f"  {k:>8.2f} {J_vals[i]:>14.4f} {re:>14.4f} {im:>14.4f}")

print(f"\n  峰值: k_peak = {max_k:.2f}, |J_psi|_max = {max_J:.4f}")

# ============================================================
# 第二部分: 在峰值附近进一步加密扫描, step=0.001
# ============================================================
k_fine_min = max(13.0, max_k - 0.5)
k_fine_max = min(15.0, max_k + 0.5)
k_fine = np.arange(k_fine_min, k_fine_max + 0.0001, 0.001)
J_fine = np.zeros(len(k_fine))

print(f"\n" + "="*70)
print(f"  精细扫描: k in [{k_fine_min:.3f}, {k_fine_max:.3f}], step=0.001")
print("="*70)

max_J_fine = 0
max_k_fine = 0
for i, k in enumerate(k_fine):
    phases = k * ln_n
    integrand_re = E_psi / n_vals * np.cos(phases)
    integrand_im = E_psi / n_vals * np.sin(phases)
    re = np.trapz(integrand_re, n_vals)
    im = np.trapz(integrand_im, n_vals)
    J_fine[i] = math.sqrt(re**2 + im**2)
    
    if J_fine[i] > max_J_fine:
        max_J_fine = J_fine[i]
        max_k_fine = k

print(f"\n  精细峰值: k_peak = {max_k_fine:.4f}, |J_psi|_max = {max_J_fine:.4f}")
print(f"  gamma_1  = 14.1347")
print(f"  偏差     = {abs(max_k_fine - 14.1347):.4f}")

# 打印峰值附近的详细数据
print(f"\n  峰值附近详细数据:")
print(f"  {'k':>10} {'|J_psi|':>14}")
print(f"  {'─'*10} {'─'*14}")
for i, k in enumerate(k_fine):
    if abs(k - max_k_fine) < 0.1:
        if abs(k - round(k * 100) / 100) < 0.0005:  # 每 0.01 打印
            print(f"  {k:>10.4f} {J_fine[i]:>14.4f}")

# ============================================================
# 第三部分: 对比 S(k) 的尖峰 (不除 E_psi, 直接看 sum Lambda(n)*n^{ik})
# ============================================================
print(f"\n" + "="*70)
print(f"  对比: |S(k)| = |sum Lambda(n) n^(ik)| 在 k=13..15")
print("="*70)

print(f"\n  {'k':>8} {'|S(k)|':>14} {'|S(k)|/psi(x)':>14}")
print(f"  {'─'*8} {'─'*14} {'─'*14}")

for k in np.arange(13.0, 15.001, 0.1):
    phases = k * ln_n
    S_re = np.sum(L * np.cos(phases))
    S_im = np.sum(L * np.sin(phases))
    S_abs = math.sqrt(S_re**2 + S_im**2)
    print(f"  {k:>8.1f} {S_abs:>14.2f} {S_abs/psi_x:>14.6f}")

# ============================================================
# 第四部分: 用显式公式验证
# ============================================================
print(f"\n" + "="*70)
print(f"  显式公式验证: J_psi(k) 与 zeta 零点的关系")
print("="*70)

# 前几个 Riemann 零点
gamma_zeros = [14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
               37.586178, 40.918719, 43.327073, 48.005151, 49.773832]

print(f"\n  前10个 Riemann 零点 gamma_n:")
for i, g in enumerate(gamma_zeros):
    print(f"    gamma_{i+1} = {g:.6f}")

# 在 k = gamma_n 处计算 |J_psi|
print(f"\n  在各零点处的 |J_psi|:")
print(f"  {'n':>4} {'gamma_n':>12} {'|J_psi|':>14} {'|J_psi|*n':>12}")
print(f"  {'─'*4} {'─'*12} {'─'*14} {'─'*12}")

for i, g in enumerate(gamma_zeros):
    k = g
    phases = k * ln_n
    integrand_re = E_psi / n_vals * np.cos(phases)
    integrand_im = E_psi / n_vals * np.sin(phases)
    re = np.trapz(integrand_re, n_vals)
    im = np.trapz(integrand_im, n_vals)
    J_abs = math.sqrt(re**2 + im**2)
    print(f"  {i+1:>4} {g:>12.6f} {J_abs:>14.4f} {J_abs*(i+1):>12.4f}")

# 对比: 在非零点处 (零点之间的中点)
print(f"\n  在零点之间中点处的 |J_psi| (对照组):")
print(f"  {'k_mid':>12} {'|J_psi|':>14}")
print(f"  {'─'*12} {'─'*14}")
for i in range(len(gamma_zeros)-1):
    k_mid = (gamma_zeros[i] + gamma_zeros[i+1]) / 2
    phases = k_mid * ln_n
    integrand_re = E_psi / n_vals * np.cos(phases)
    integrand_im = E_psi / n_vals * np.sin(phases)
    re = np.trapz(integrand_re, n_vals)
    im = np.trapz(integrand_im, n_vals)
    J_abs = math.sqrt(re**2 + im**2)
    print(f"  {k_mid:>12.4f} {J_abs:>14.4f}")

print("\n高分辨率扫描完成。")
