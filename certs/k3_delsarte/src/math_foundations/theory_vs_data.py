# -*- coding: utf-8 -*-
"""
理论拟合 vs 实测数据: 用前20个Riemann零点预测 |J_psi(k)| 的轮廓
公式: J(k) = sum_rho (x^{rho+ik} - 1) / (rho * (rho + ik))
其中 rho = 1/2 + i*gamma (遍历所有零点, 含共轭)
"""
import numpy as np
import cmath
import math
import sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import collect_all_primes

# ============================================================
# 第一部分: 前20个Riemann零点 (高精度值)
# ============================================================
gamma_list = [
    14.134725141734693790,
    21.022039638771554993,
    25.010857580145688764,
    30.424876125859513210,
    32.935061587739189691,
    37.586178158825671189,
    40.918719012060104820,
    43.327073280914999519,
    48.005150881167159728,
    49.773832477672302182,
    52.970321477714460670,
    56.446247697595688453,
    59.347044003001826611,
    60.831778524620165106,
    65.112544048081612214,
    67.079810740026825527,
    69.546401761168099875,
    72.067157674481739824,
    75.704695748413808290,
    77.144840068876386660,
]

x = 10**7
sqrt_x = math.sqrt(x)
ln_x = math.log(x)

print("=" * 72)
print("  理论拟合: 前20个Riemann零点预测 |J(k)|")
print(f"  x = {x:,}, sqrt(x) = {sqrt_x:.0f}, ln(x) = {ln_x:.4f}")
print("=" * 72)

# ============================================================
# 第二部分: 计算理论预测 J_theory(k)
# ============================================================
k_vals = np.arange(13.5, 14.501, 0.01)
J_theory = np.zeros(len(k_vals))

for idx, k in enumerate(k_vals):
    total = complex(0, 0)
    for gamma in gamma_list:
        # 零点 rho = 1/2 + i*gamma
        rho = complex(0.5, gamma)
        rho_ik = complex(0.5, gamma + k)  # rho + ik
        
        # x^{rho+ik} = x^{0.5} * exp(i*(gamma+k)*ln(x))
        phase = (gamma + k) * ln_x
        x_rho_ik = sqrt_x * complex(math.cos(phase), math.sin(phase))
        
        # 正零点贡献: (x^{rho+ik} - 1) / (rho * (rho + ik))
        num_plus = x_rho_ik - 1.0
        denom_plus = rho * rho_ik
        total += num_plus / denom_plus
        
        # 共轭零点 rho_bar = 1/2 - i*gamma
        rho_bar = complex(0.5, -gamma)
        rho_bar_ik = complex(0.5, -gamma + k)  # rho_bar + ik
        
        phase_bar = (-gamma + k) * ln_x
        x_rho_bar_ik = sqrt_x * complex(math.cos(phase_bar), math.sin(phase_bar))
        
        num_minus = x_rho_bar_ik - 1.0
        denom_minus = rho_bar * rho_bar_ik
        total += num_minus / denom_minus
    
    J_theory[idx] = abs(total)

# ============================================================
# 第三部分: 重新计算实测数据 (x=10^7)
# ============================================================
print("\n重新计算实测数据 (x=10^7)...")
t0 = time.time()
max_prime = 10**7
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

n_vals = np.arange(1, x + 1, dtype=np.float64)
ln_n = np.log(n_vals)
E_psi = psi_cumsum[:x] - n_vals

J_actual = np.zeros(len(k_vals))
for idx, k in enumerate(k_vals):
    phases = k * ln_n
    re = np.trapz(E_psi / n_vals * np.cos(phases), n_vals)
    im = np.trapz(E_psi / n_vals * np.sin(phases), n_vals)
    J_actual[idx] = math.sqrt(re**2 + im**2)

# ============================================================
# 第四部分: 对比输出
# ============================================================
print(f"\n{'='*72}")
print(f"  k       |J_实测|    |J_理论|    差值     相对误差")
print(f"  {'─'*60}")

errors = []
for idx, k in enumerate(k_vals):
    actual = J_actual[idx]
    theory = J_theory[idx]
    diff = actual - theory
    rel_err = abs(diff) / actual * 100 if actual > 0 else 0
    errors.append(rel_err)
    
    marker = ""
    if abs(k - 14.13) < 0.005:
        marker = " <-- gamma_1"
    if abs(k - 14.0) < 0.005:
        marker = " <-- 对照组"
    
    # 每0.05打印一行
    if abs(k - round(k * 20) / 20) < 0.005:
        print(f"  {k:.2f}  {actual:>9.2f}  {theory:>9.2f}  {diff:>+8.2f}  {rel_err:>6.1f}%{marker}")

avg_err = np.mean(errors)
max_err = np.max(errors)
min_err = np.min(errors)

print(f"\n  {'─'*60}")
print(f"  平均相对误差: {avg_err:.1f}%")
print(f"  最大相对误差: {max_err:.1f}%")
print(f"  最小相对误差: {min_err:.1f}%")

# ============================================================
# 第五部分: 峰值位置对比
# ============================================================
peak_idx_actual = np.argmax(J_actual)
peak_idx_theory = np.argmax(J_theory)
k_peak_actual = k_vals[peak_idx_actual]
k_peak_theory = k_vals[peak_idx_theory]
gamma_1 = 14.134725141734693790

print(f"\n{'='*72}")
print(f"  峰值位置对比")
print(f"{'='*72}")
print(f"  实测峰值: k = {k_peak_actual:.4f}, |J| = {J_actual[peak_idx_actual]:.2f}")
print(f"  理论峰值: k = {k_peak_theory:.4f}, |J| = {J_theory[peak_idx_theory]:.2f}")
print(f"  gamma_1:    {gamma_1:.4f}")
print(f"  实测偏差:   {abs(k_peak_actual - gamma_1):.4f}")
print(f"  理论偏差:   {abs(k_peak_theory - gamma_1):.4f}")

# ============================================================
# 第六部分: 仅用第一个零点的贡献 (孤立共振)
# ============================================================
print(f"\n{'='*72}")
print(f"  孤立第一个零点 (gamma_1) 的贡献")
print(f"{'='*72}")

J_single = np.zeros(len(k_vals))
for idx, k in enumerate(k_vals):
    gamma = gamma_list[0]
    rho = complex(0.5, gamma)
    rho_ik = complex(0.5, gamma + k)
    phase = (gamma + k) * ln_x
    x_rho_ik = sqrt_x * complex(math.cos(phase), math.sin(phase))
    num = x_rho_ik - 1.0
    denom = rho * rho_ik
    contrib = num / denom
    
    # 共轭
    rho_bar = complex(0.5, -gamma)
    rho_bar_ik = complex(0.5, -gamma + k)
    phase_bar = (-gamma + k) * ln_x
    x_rho_bar_ik = sqrt_x * complex(math.cos(phase_bar), math.sin(phase_bar))
    num_bar = x_rho_bar_ik - 1.0
    denom_bar = rho_bar * rho_bar_ik
    contrib += num_bar / denom_bar
    
    J_single[idx] = abs(contrib)

peak_single = k_vals[np.argmax(J_single)]
print(f"  仅 gamma_1 的峰值: k = {peak_single:.4f}, |J| = {max(J_single):.2f}")
print(f"  与 gamma_1 偏差: {abs(peak_single - gamma_1):.4f}")

# 各零点贡献占比
print(f"\n  各零点对峰值处 (k={k_peak_actual:.2f}) 的贡献:")
k_at_peak = k_peak_actual
for i, gamma in enumerate(gamma_list):
    rho = complex(0.5, gamma)
    rho_ik = complex(0.5, gamma + k_at_peak)
    phase = (gamma + k_at_peak) * ln_x
    x_rho_ik = sqrt_x * complex(math.cos(phase), math.sin(phase))
    num = x_rho_ik - 1.0
    denom = rho * rho_ik
    contrib = abs(num / denom)
    
    rho_bar = complex(0.5, -gamma)
    rho_bar_ik = complex(0.5, -gamma + k_at_peak)
    phase_bar = (-gamma + k_at_peak) * ln_x
    x_rho_bar_ik = sqrt_x * complex(math.cos(phase_bar), math.sin(phase_bar))
    num_bar = x_rho_bar_ik - 1.0
    denom_bar = rho_bar * rho_bar_ik
    contrib += abs(num_bar / denom_bar)
    
    pct = contrib / J_theory[np.argmax(J_actual)] * 100
    if i < 5 or contrib > 5:
        print(f"    gamma_{i+1:2d} = {gamma:.4f}: 贡献 {contrib:>7.2f} ({pct:>5.1f}%)")

print(f"\n{'='*72}")
print(f"  结论: 理论预测 (前20零点) 与实测数据的吻合度")
print(f"{'='*72}")
