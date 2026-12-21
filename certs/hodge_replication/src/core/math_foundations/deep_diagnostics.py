# -*- coding: utf-8 -*-
"""深层诊断: J_psi 的相位结构、k-扫描、累积消去分析"""
import numpy as np
import math, sys, os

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

# 准备基础数据
ix = 10**7
t_vals = np.arange(2, ix + 1, dtype=np.float64)
E_psi = psi_cumsum[1:ix] - t_vals  # E_psi(t) = psi(t) - t
E_over_t = E_psi / t_vals  # E_psi(t)/t — 这是真正小的量

# ═══════════════════════════════════════════════════════════
# 深层诊断 1: J_psi 的实部/虚部分解 + 累积曲线
# ═══════════════════════════════════════════════════════════
print("="*70)
print("  深层诊断 1: J_psi 的实部/虚部分解")
print("="*70)

for k in [1, 5, 10, 20]:
    # J_psi = int E_psi(t)/t * e^{ik ln t} dt
    # 实部 = int E_psi(t)/t * cos(k ln t) dt
    # 虚部 = int E_psi(t)/t * sin(k ln t) dt
    cos_part = np.trapz(E_over_t * np.cos(k * np.log(t_vals)), t_vals)
    sin_part = np.trapz(E_over_t * np.sin(k * np.log(t_vals)), t_vals)
    J_total = cos_part + 1j * sin_part
    
    # 比较: 如果 E_psi/t 是随机的, |J| 应该 ~ sqrt(int |E/t|^2 dt) ~ sqrt(3.25 * 10^7)
    J_random = math.sqrt(3.25 * ix)
    
    print(f"\n  k = {k}:")
    print(f"    Re(J_psi) = {cos_part:>12.4f}")
    print(f"    Im(J_psi) = {sin_part:>12.4f}")
    print(f"    |J_psi|   = {abs(J_total):>12.4f}")
    print(f"    随机预测   = {J_random:>12.1f}")
    print(f"    消去因子   = {J_random/abs(J_total):>12.1f}x")
    
    # 累积积分曲线: 看实部和虚部如何随 t 演化
    # 采样 1000 个点
    n_sample = 1000
    sample_idx = np.linspace(1, ix-2, n_sample, dtype=int)
    cum_re = np.zeros(n_sample)
    cum_im = np.zeros(n_sample)
    running_re = 0.0
    running_im = 0.0
    for idx_i, si in enumerate(sample_idx):
        # 从 sample_idx[idx_i-1] 到 si 的积分
        if idx_i == 0:
            start = 1
        else:
            start = sample_idx[idx_i-1]
        end = si + 1
        seg_t = t_vals[start:end]
        seg_E = E_over_t[start:end]
        running_re += np.trapz(seg_E * np.cos(k * np.log(seg_t)), seg_t)
        running_im += np.trapz(seg_E * np.sin(k * np.log(seg_t)), seg_t)
        cum_re[idx_i] = running_re
        cum_im[idx_i] = running_im
    
    # 报告累积曲线的特征
    print(f"    累积 Re: max={np.max(cum_re):.2f}, min={np.min(cum_re):.2f}, "
          f"RMS={np.sqrt(np.mean(cum_re**2)):.2f}")
    print(f"    累积 Im: max={np.max(cum_im):.2f}, min={np.min(cum_im):.2f}, "
          f"RMS={np.sqrt(np.mean(cum_im**2)):.2f}")
    # 最终值应该等于 J_psi 的实部/虚部
    print(f"    累积 Re 终值 = {cum_re[-1]:.4f} (应 = {cos_part:.4f})")
    print(f"    累积 Im 终值 = {cum_im[-1]:.4f} (应 = {sin_part:.4f})")

# ═══════════════════════════════════════════════════════════
# 深层诊断 2: E_psi(t)/t 的累积积分 (而非 R(x) = int E_psi dt)
# ═══════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  深层诊断 2: E_psi(t)/t 的累积行为")
print("="*70)

# F(x) = int_2^x E_psi(t)/t dt (这是 Cramer 积分的被积函数的累积)
cum_E2_over_t2 = np.cumsum(E_over_t**2)  # 近似 int |E/t|^2 dt (非精确,但趋势对)
# 更精确: 用 trapz 累积
F_cum = np.zeros(ix - 1)
F_cum[0] = 0
for i in range(1, ix - 1):
    F_cum[i] = F_cum[i-1] + 0.5 * (E_over_t[i-1] + E_over_t[i])

print(f"\n  {'x':>12} {'F(x)=int E/t dt':>16} {'|F(x)|/ln(x)':>14} {'int|E/t|^2 dt':>16}")
print(f"  {'─'*12} {'─'*16} {'─'*14} {'─'*16}")

for X_val in [1000, 10000, 10**5, 10**6, 10**7]:
    ixx = min(X_val, ix) - 2
    if ixx < 1: continue
    F_x = F_cum[ixx]
    ln_x = math.log(X_val)
    # 精确计算 int |E/t|^2 dt
    seg_t = t_vals[:ixx+1]
    seg_E = E_over_t[:ixx+1]
    int_E2 = np.trapz(seg_E**2, seg_t)
    print(f"  {X_val:>12,} {F_x:>16.4f} {abs(F_x)/ln_x:>14.6f} {int_E2:>16.4f}")

# ═══════════════════════════════════════════════════════════
# 深层诊断 3: k-扫描 (k = 1..100) — J_psi 的衰减模型
# ═══════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  深层诊断 3: |J_psi(k)| 随 k 的衰减扫描")
print("="*70)

print(f"\n  {'k':>5} {'|J_psi|':>12} {'Re(J)':>12} {'Im(J)':>12} "
      f"{'C-S bound':>12} {'ratio':>8} {'衰减模型':>10}")
print(f"  {'─'*5} {'─'*12} {'─'*12} {'─'*12} {'─'*12} {'─'*8} {'─'*10}")

J_values = []
cs_bound = math.sqrt(np.trapz(E_over_t**2, t_vals) * (ix - 1))

for k in range(1, 101):
    re = np.trapz(E_over_t * np.cos(k * np.log(t_vals)), t_vals)
    im = np.trapz(E_over_t * np.sin(k * np.log(t_vals)), t_vals)
    J_abs = math.sqrt(re**2 + im**2)
    J_values.append(J_abs)
    
    if k <= 20 or k % 10 == 0:
        # 判断衰减模型
        if k > 1 and J_values[0] > 0:
            ratio_1k = J_values[0] / J_abs if J_abs > 0 else float('inf')
            # 如果是 1/k: ratio ~ k
            # 如果是 1/k^2: ratio ~ k^2
            model = "1/k" if abs(ratio_1k - k) < abs(ratio_1k - k*k) else "1/k^2"
        else:
            model = "—"
        ratio = J_abs / cs_bound if cs_bound > 0 else 0
        print(f"  {k:>5} {J_abs:>12.4f} {re:>12.4f} {im:>12.4f} "
              f"{cs_bound:>12.2f} {ratio:>8.6f} {model:>10}")

# 拟合衰减指数
if J_values[0] > 0 and J_values[-1] > 0:
    # |J(k)| ~ C / k^alpha => log|J(k)| = log C - alpha*log k
    # 用最后几个点拟合
    ks = np.array(range(10, 101), dtype=float)
    js = np.array(J_values[9:100])
    valid = js > 0.01
    if np.sum(valid) > 5:
        log_k = np.log(ks[valid])
        log_j = np.log(js[valid])
        # 线性回归: log_j = a - alpha * log_k
        coeffs = np.polyfit(log_k, log_j, 1)
        alpha = -coeffs[0]
        C = math.exp(coeffs[1])
        print(f"\n  衰减拟合 (k=10..100): |J(k)| ~ {C:.4f} / k^{alpha:.4f}")

# ═══════════════════════════════════════════════════════════
# 深层诊断 4: 相位正交性的统计检验
# ═══════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  深层诊断 4: E_psi(t)/t 与 cos/sin(k ln t) 的相关性")
print("="*70)

print(f"\n  {'k':>5} {'corr(E/t, cos)':>16} {'corr(E/t, sin)':>16} {'|corr|':>10}")
print(f"  {'─'*5} {'─'*16} {'─'*16} {'─'*10}")

for k in [1, 2, 3, 5, 10, 14, 20, 50]:
    cos_k = np.cos(k * np.log(t_vals))
    sin_k = np.sin(k * np.log(t_vals))
    
    # Pearson 相关系数
    corr_cos = np.corrcoef(E_over_t, cos_k)[0, 1]
    corr_sin = np.corrcoef(E_over_t, sin_k)[0, 1]
    
    print(f"  {k:>5} {corr_cos:>16.8f} {corr_sin:>16.8f} "
          f"{max(abs(corr_cos), abs(corr_sin)):>10.8f}")

# ═══════════════════════════════════════════════════════════
# 深层诊断 5: 局部反相关锯齿 — 分段分析
# ═══════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  深层诊断 5: J_psi 的分段贡献 (dyadic 分解)")
print("="*70)

k_test = 1
print(f"\n  k = {k_test}, dyadic 区间贡献:")
print(f"  {'区间':>20} {'|J_seg|':>12} {'累积':>12} {'C-S局部界':>12}")
print(f"  {'─'*20} {'─'*12} {'─'*12} {'─'*12}")

cum_J = 0.0
N_j = 2
while N_j < ix:
    N_next = min(2 * N_j, ix)
    mask = (t_vals >= N_j) & (t_vals < N_next)
    seg_t = t_vals[mask]
    seg_E = E_over_t[mask]
    
    if len(seg_t) < 2:
        N_j = N_next
        continue
    
    re_seg = np.trapz(seg_E * np.cos(k_test * np.log(seg_t)), seg_t)
    im_seg = np.trapz(seg_E * np.sin(k_test * np.log(seg_t)), seg_t)
    J_seg = math.sqrt(re_seg**2 + im_seg**2)
    cum_J += J_seg  # 注意: 这是绝对值的累积, 不是复数累积
    
    # 局部 C-S 界
    int_E2_seg = np.trapz(seg_E**2, seg_t)
    cs_local = math.sqrt(int_E2_seg * (N_next - N_j))
    
    print(f"  [{N_j:>8},{N_next:>8}) {J_seg:>12.4f} {cum_J:>12.4f} {cs_local:>12.4f}")
    N_j = N_next

# 复数累积 (真正的 J_psi)
print(f"\n  复数累积 |J_psi| = {abs(np.trapz(E_over_t * np.exp(1j * k_test * np.log(t_vals)), t_vals)):.4f}")
print(f"  绝对值累积 = {cum_J:.4f}")
print(f"  消去比 = {cum_J / abs(np.trapz(E_over_t * np.exp(1j * k_test * np.log(t_vals)), t_vals)):.1f}x")

print("\n深层诊断完成。")
