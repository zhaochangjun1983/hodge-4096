# -*- coding: utf-8 -*-
"""路线 A: 大规模 sup k|mu_hat_psi| 验证 + C-S 紧致度分析"""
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

# ═══ 路线 A: sup k|mu_hat_psi| 密集扫描 ═══
print("\n" + "="*70)
print("  路线 A: sup k|mu_hat_psi| 密集扫描 (T = 8..16)")
print("="*70)
print(f"\n  {'T':>6} {'x':>10} {'sup k|mu|':>12} {'max k|err|':>12} "
      f"{'k|err|*T':>10} {'err_pred':>10}")
print(f"  {'─'*6} {'─'*10} {'─'*12} {'─'*12} {'─'*10} {'─'*10}")

for T in np.arange(8.0, 16.5, 0.5):
    x = math.exp(T)
    ix = min(int(x), n_max - 1)
    if ix < 1000: continue
    psi_x = psi_cumsum[ix - 1]
    max_k = min(int(T), 20)
    n_vals = np.arange(1, ix + 1, dtype=np.float64)
    ln_n = np.log(n_vals)
    L = Lambda_arr[:ix]
    kmu_max = 0.0; kerr_max = 0.0
    for k in range(1, max_k + 1):
        phases_k = k * ln_n
        S_k = np.sum(L * np.exp(1j * phases_k))
        mu_hat = abs(S_k) / psi_x
        main = 1.0 / math.sqrt(1 + k * k)
        err = abs(mu_hat) - main
        kmu = k * abs(mu_hat)
        kerr = k * abs(err)
        kmu_max = max(kmu_max, kmu)
        kerr_max = max(kerr_max, kerr)
    err_pred = max_k**2 * math.sqrt(T / x)
    print(f"  {T:>6.1f} {x:>10.0f} {kmu_max:>12.6f} {kerr_max:>12.6f} "
          f"{kerr_max*T:>10.6f} {err_pred:>10.2e}")

# ═══ C-S 紧致度: 实际 |J_psi| vs C-S 界 ═══
print("\n" + "="*70)
print("  C-S 紧致度分析: 实际 |J_psi| vs C-S 界")
print("="*70)
print(f"\n  {'x':>10} {'k':>4} {'|J_psi|':>12} {'C-S bound':>12} {'ratio':>8}")
print(f"  {'─'*10} {'─'*4} {'─'*12} {'─'*12} {'─'*8}")

for x_val in [10**5, 10**6, 10**7]:
    ix = min(x_val, n_max - 1)
    psi_x = psi_cumsum[ix - 1]
    n_vals = np.arange(1, ix + 1, dtype=np.float64)
    ln_n = np.log(n_vals)
    L = Lambda_arr[:ix]
    for k in [1, 5, 10]:
        phases_k = k * ln_n
        S_k = np.sum(L * np.exp(1j * phases_k))
        J_psi = abs(S_k)
        cs_bound = k * math.sqrt(ix * math.log(ix))
        ratio = J_psi / cs_bound if cs_bound > 0 else 0
        print(f"  {ix:>10} {k:>4} {J_psi:>12.2f} {cs_bound:>12.2f} {ratio:>8.4f}")

# ═══ 振荡结构分析: E_psi 的符号变化 ═══
print("\n" + "="*70)
print("  E_psi(t) = psi(t) - t 的振荡结构")
print("="*70)

for x_val in [10**5, 10**6, 10**7]:
    ix = min(x_val, n_max - 1)
    # 采样 E_psi 的符号变化
    sign_changes = 0
    prev_sign = 0
    E_values = []
    for t in range(2, ix + 1, max(1, ix // 10000)):
        E_t = psi_cumsum[t - 1] - t
        E_values.append(E_t)
        s = 1 if E_t > 0 else (-1 if E_t < 0 else 0)
        if s != 0 and prev_sign != 0 and s != prev_sign:
            sign_changes += 1
        if s != 0:
            prev_sign = s
    
    E_arr = np.array(E_values)
    E_rms = np.sqrt(np.mean(E_arr**2))
    E_max = np.max(np.abs(E_arr))
    t_avg = ix // 2
    predicted_rms = math.sqrt(t_avg * math.log(t_avg))
    
    print(f"\n  x = {ix:,}:")
    print(f"    符号变化次数: {sign_changes}")
    print(f"    |E_psi|_rms = {E_rms:.2f}")
    print(f"    |E_psi|_max = {E_max:.2f}")
    print(f"    预测 RMS ~ sqrt(x*ln x) = {predicted_rms:.2f}")
    print(f"    实际/预测 = {E_rms/predicted_rms:.4f}")

# ═══ 关键问题: 是否存在比 C-S 更紧的界? ═══
print("\n" + "="*70)
print("  利用 E_psi 振荡结构改进界的可能性分析")
print("="*70)

# 计算 J_psi 的实际值 vs 用随机相位预测的值
print(f"\n  {'x':>10} {'k':>4} {'|J_psi|':>12} {'random':>12} {'ratio':>8}")
print(f"  {'─'*10} {'─'*4} {'─'*12} {'─'*12} {'─'*8}")

for x_val in [10**6, 10**7]:
    ix = min(x_val, n_max - 1)
    n_vals = np.arange(1, ix + 1, dtype=np.float64)
    ln_n = np.log(n_vals)
    L = Lambda_arr[:ix]
    for k in [1, 3, 5, 10]:
        phases_k = k * ln_n
        S_k = np.sum(L * np.exp(1j * phases_k))
        J_actual = abs(S_k)
        # 随机相位预测: |sum a_n e^{i theta_n}| ~ sqrt(sum |a_n|^2)
        J_random = math.sqrt(np.sum(L**2))
        ratio = J_actual / J_random if J_random > 0 else 0
        print(f"  {ix:>10} {k:>4} {J_actual:>12.2f} {J_random:>12.2f} {ratio:>8.4f}")

print("\n路线 A 分析完成。")
