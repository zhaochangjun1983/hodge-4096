# -*- coding: utf-8 -*-
"""诊断: 解决 Stieltjes 公式与 C-S 界的矛盾"""
import numpy as np
import math, sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import collect_all_primes

max_prime = 10**7
primes = collect_all_primes(max_prime)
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

print("="*70)
print("  诊断 1: 直接计算 Cramer 积分 int_1^X |E_psi(t)|^2/t^2 dt")
print("="*70)

# 计算积分 (用采样近似)
for X_val in [10**5, 10**6, 10**7]:
    ix = min(X_val, n_max - 1)
    # 采样计算 int_2^ix E_psi(t)^2/t^2 dt
    # E_psi(t) = psi(t) - t
    t_vals = np.arange(2, ix + 1, dtype=np.float64)
    psi_vals = psi_cumsum[1:ix]  # psi(t) for t=2..ix, psi_cumsum[t-1]
    E_psi = psi_vals - t_vals
    integrand = E_psi**2 / t_vals**2
    # 梯形法则
    integral = np.trapz(integrand, t_vals)
    ln_X = math.log(X_val)
    print(f"  X = {X_val:>10,}: integral = {integral:>12.4f}, ln(X) = {ln_X:.4f}, "
          f"ratio = {integral/ln_X:.6f}")

print("\n" + "="*70)
print("  诊断 2: 直接计算 J_psi = int E_psi(t)*t^{ik-1} dt")
print("="*70)

for X_val in [10**5, 10**6, 10**7]:
    ix = min(X_val, n_max - 1)
    t_vals = np.arange(2, ix + 1, dtype=np.float64)
    E_psi = psi_cumsum[1:ix] - t_vals
    
    for k in [1, 5]:
        # J_psi = int E_psi(t) * t^{ik-1} dt = int E_psi(t)/t * e^{ik ln t} dt
        integrand = E_psi / t_vals * np.exp(1j * k * np.log(t_vals))
        J_psi = np.trapz(integrand, t_vals)
        
        # C-S 界
        cs_int = np.trapz(E_psi**2 / t_vals**2, t_vals)  # int |E_psi|^2/t^2 dt
        cs_bound = math.sqrt(cs_int * (ix - 1))  # sqrt(int * int 1 dt)
        
        print(f"  X={X_val:>10,}, k={k}: |J_psi|={abs(J_psi):>12.2f}, "
              f"CS_bound={cs_bound:>12.2f}, ratio={abs(J_psi)/cs_bound:.6f}")

print("\n" + "="*70)
print("  诊断 3: 验证 Stieltjes 公式 S(k) = psi(x)*x^{ik} - ik*J_psi")
print("="*70)

for X_val in [10**5, 10**6, 10**7]:
    ix = min(X_val, n_max - 1)
    psi_x = psi_cumsum[ix - 1]
    t_vals = np.arange(2, ix + 1, dtype=np.float64)
    E_psi = psi_cumsum[1:ix] - t_vals
    
    for k in [1, 5]:
        # 直接计算 S(k)
        n_vals = np.arange(1, ix + 1, dtype=np.float64)
        S_k = np.sum(Lambda_arr[:ix] * np.exp(1j * k * np.log(n_vals)))
        
        # 用 Stieltjes 公式计算 (完整三项版本)
        J_psi = np.trapz(E_psi / t_vals * np.exp(1j * k * np.log(t_vals)), t_vals)
        # 项 1: 主项积分 int_1^x t^{ik} dt = (x^{1+ik} - 1)/(1+ik)
        x_c = complex(ix, 0)
        int_tik = (x_c**(1+1j*k) - 1) / (1 + 1j*k)
        # 项 2: 边界修正 E_psi(x)*x^{ik} = (psi(x)-x)*x^{ik}
        E_psi_x = psi_x - ix
        boundary = E_psi_x * np.exp(1j * k * math.log(ix))
        # 项 3: 误差 -ik*J_psi
        error_term = -1j * k * J_psi
        # 完整公式
        S_k_full = int_tik + boundary + error_term
        # 旧公式 (漏项版本)
        S_k_old = psi_x * np.exp(1j * k * math.log(ix)) - 1j * k * J_psi
        
        print(f"  X={X_val:>10,}, k={k}:")
        print(f"    |S_direct|      = {abs(S_k):>14.2f}")
        print(f"    |S_full (3项)|   = {abs(S_k_full):>14.2f}  (差异={abs(S_k - S_k_full):.4f})")
        print(f"    |S_old (漏项)|   = {abs(S_k_old):>14.2f}  (差异={abs(S_k - S_k_old):.4f})")
        print(f"    |int t^ik dt|    = {abs(int_tik):>14.2f}  ← 主项积分")
        print(f"    |E_psi*x^ik|     = {abs(boundary):>14.2f}  ← 边界修正")
        print(f"    |ik*J_psi|       = {k * abs(J_psi):>14.2f}  ← 误差项")
        print(f"    |mu_hat|         = {abs(S_k)/psi_x:>14.6f}")
        print(f"    1/sqrt(1+k^2)    = {1/math.sqrt(1+k*k):>14.6f}")

print("\n" + "="*70)
print("  诊断 4: 验证 int t^{ik} dt 与 sum n^{ik} 的关系")
print("="*70)

for X_val in [10**5, 10**6]:
    ix = min(X_val, n_max - 1)
    n_vals = np.arange(1, ix + 1, dtype=np.float64)
    t_vals = np.arange(1.0, ix + 1.0)
    
    for k in [1, 5]:
        sum_nik = np.sum(np.exp(1j * k * np.log(n_vals)))
        int_tik = np.trapz(np.exp(1j * k * np.log(t_vals)), t_vals)
        # 解析: int_1^x t^{ik} dt = (x^{1+ik} - 1)/(1+ik)
        x = float(ix)
        int_exact = (x**(1+1j*k) - 1) / (1 + 1j*k)
        
        print(f"  X={X_val:>10,}, k={k}:")
        print(f"    |sum n^ik|       = {abs(sum_nik):>14.2f}")
        print(f"    |int t^ik dt|    = {abs(int_tik):>14.2f}")
        print(f"    |exact (x^{{1+ik}}-1)/(1+ik)| = {abs(int_exact):>14.2f}")
        print(f"    |sum - int_exact| = {abs(sum_nik - int_exact):>14.2f}")
        print(f"    x/sqrt(1+k^2)    = {x/math.sqrt(1+k*k):>14.2f}")

print("\n诊断完成。")
