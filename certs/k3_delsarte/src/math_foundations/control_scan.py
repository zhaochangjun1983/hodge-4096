# -*- coding: utf-8 -*-
"""非零点对照组: k=14.0 vs 零点处 k=14.1347, 在三个x尺度下的|J_psi|"""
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

# 对照组: k=14.0 (非零点)
# 实验组: k=gamma_1 (零点)
k_control = 14.0
k_zero = gamma_1

print(f"\n{'='*70}")
print(f"  非零点对照组: k={k_control} vs 零点 k={k_zero:.6f}")
print(f"{'='*70}")
print(f"\n  {'x':>12} {'|J(14.0)|':>14} {'|J(gamma_1)|':>14} {'比值':>10}")
print(f"  {'─'*12} {'─'*14} {'─'*14} {'─'*10}")

for ix in [10**5, 10**6, 10**7]:
    n_vals = np.arange(1, ix + 1, dtype=np.float64)
    ln_n = np.log(n_vals)
    E_psi = psi_cumsum[:ix] - n_vals
    
    # 对照组 k=14.0
    phases_c = k_control * ln_n
    re_c = np.trapz(E_psi / n_vals * np.cos(phases_c), n_vals)
    im_c = np.trapz(E_psi / n_vals * np.sin(phases_c), n_vals)
    J_control = math.sqrt(re_c**2 + im_c**2)
    
    # 实验组 k=gamma_1
    phases_z = k_zero * ln_n
    re_z = np.trapz(E_psi / n_vals * np.cos(phases_z), n_vals)
    im_z = np.trapz(E_psi / n_vals * np.sin(phases_z), n_vals)
    J_zero = math.sqrt(re_z**2 + im_z**2)
    
    ratio = J_zero / J_control if J_control > 0 else float('inf')
    print(f"  {ix:>12,} {J_control:>14.4f} {J_zero:>14.4f} {ratio:>10.2f}x")

# 额外: 扫描 k=13.5..14.5 在 x=10^7 下的完整轮廓, 标注零点位置
print(f"\n{'='*70}")
print(f"  k=13.5..14.5 完整轮廓 (x=10^7), 标注 gamma_1=14.1347")
print(f"{'='*70}")

ix = 10**7
n_vals = np.arange(1, ix + 1, dtype=np.float64)
ln_n = np.log(n_vals)
E_psi = psi_cumsum[:ix] - n_vals

k_vals = np.arange(13.5, 14.501, 0.01)
for k in k_vals:
    phases = k * ln_n
    re = np.trapz(E_psi / n_vals * np.cos(phases), n_vals)
    im = np.trapz(E_psi / n_vals * np.sin(phases), n_vals)
    J = math.sqrt(re**2 + im**2)
    marker = " <-- gamma_1" if abs(k - gamma_1) < 0.005 else ""
    marker2 = " <-- k=14.0 (对照)" if abs(k - 14.0) < 0.005 else ""
    if abs(k - round(k * 100) / 100) < 0.005:
        print(f"  k={k:.2f}  |J|={J:.4f}{marker}{marker2}")

print(f"\n{'='*70}")
print(f"  总结: 非零点处 |J| 的增长行为 vs 零点处")
print(f"{'='*70}")
