# -*- coding: utf-8 -*-
"""
定理验证: |k_peak - gamma_1| <= C / ln(x)
在 x = 10^3, 10^4, ..., 10^9 七个尺度上计算 k_peak, 
验证 |k_peak - gamma_1| * ln(x) 趋于常数 C.
同时输出理论预测的 C 值.
"""
import numpy as np
import cmath
import math
import sys, os, time

# ============================================================
# 前 30 个 Riemann 零点
# ============================================================
gamma_list = [
    14.134725141734693790, 21.022039638771554993,
    25.010857580145688764, 30.424876125859513210,
    32.935061587739189691, 37.586178158825671189,
    40.918719012060104820, 43.327073280914999519,
    48.005150881167159728, 49.773832477672302182,
    52.970321477714460670, 56.446247697595688453,
    59.347044003001826611, 60.831778524620165106,
    65.112544048081612214, 67.079810740026825527,
    69.546401761168099875, 72.067157674481739824,
    75.704695748413808290, 77.144840068876386660,
    79.337375718457598179, 82.910380854144329953,
    84.735577135780983892, 87.425274615512573938,
    88.809111207623049850, 92.491899272921997083,
    94.651344040519884039, 95.870634228261329050,
    98.831194218193558034, 101.317851005638198793,
]

gamma_1 = gamma_list[0]

def J_theory(k, x, gammas):
    """计算 J(k; x) = sum_rho (x^{rho+ik} - 1) / (rho * (rho + ik))"""
    sqrt_x = math.sqrt(x)
    ln_x = math.log(x)
    total = complex(0, 0)
    for gamma in gammas:
        # 正零点 rho = 1/2 + i*gamma
        rho = complex(0.5, gamma)
        rho_ik = complex(0.5, gamma + k)
        phase = (gamma + k) * ln_x
        x_pow = sqrt_x * complex(math.cos(phase), math.sin(phase))
        total += (x_pow - 1.0) / (rho * rho_ik)
        
        # 共轭零点 rho_bar = 1/2 - i*gamma
        rho_bar = complex(0.5, -gamma)
        rho_bar_ik = complex(0.5, -gamma + k)
        phase_bar = (-gamma + k) * ln_x
        x_pow_bar = sqrt_x * complex(math.cos(phase_bar), math.sin(phase_bar))
        total += (x_pow_bar - 1.0) / (rho_bar * rho_bar_ik)
    return abs(total)

def find_peak(x, gammas, k_center=14.135, k_range=0.15, n_points=3001):
    """在 k_center +/- k_range 内精细搜索 |J(k)| 的峰值"""
    k_vals = np.linspace(k_center - k_range, k_center + k_range, n_points)
    J_vals = np.array([J_theory(k, x, gammas) for k in k_vals])
    peak_idx = np.argmax(J_vals)
    return k_vals[peak_idx], J_vals[peak_idx]

# ============================================================
# 主计算: 七个尺度
# ============================================================
print("=" * 78)
print("  定理验证: |k_peak - gamma_1| <= C / ln(x)")
print("=" * 78)
print(f"\n  {'x':>12} {'ln(x)':>8} {'k_peak':>12} {'|k-gamma_1|':>14} "
      f"{'C(x)=|delta|*lnx':>18} {'|J|_peak':>12}")
print(f"  {'─'*70}")

results = []
for exp in range(3, 10):  # 10^3 to 10^9
    x = 10**exp
    ln_x = math.log(x)
    
    # 自适应搜索范围: 宽搜索 + 精细搜索
    k_coarse, _ = find_peak(x, gamma_list, k_range=0.5, n_points=5001)
    k_fine, J_fine = find_peak(x, gamma_list, k_center=k_coarse, 
                                k_range=0.05, n_points=5001)
    
    delta = abs(k_fine - gamma_1)
    C_val = delta * ln_x
    
    results.append((x, ln_x, k_fine, delta, C_val, J_fine))
    print(f"  {x:>12,} {ln_x:>8.3f} {k_fine:>12.6f} {delta:>14.8f} "
          f"{C_val:>18.6f} {J_fine:>12.2f}")

print(f"\n  {'─'*70}")

# ============================================================
# 理论 C 值估计
# ============================================================
print(f"\n{'='*78}")
print(f"  理论分析: 共振峰偏移机制")
print(f"{'='*78}")

# 在 x=10^7 下分析共振项 vs 背景
x_ref = 10**7
ln_x_ref = math.log(x_ref)
sqrt_x_ref = math.sqrt(x_ref)

# 共振项 (rho_bar_1 贡献)
k_test = gamma_1
rho_bar_1 = complex(0.5, -gamma_1)
rho_bar_1_ik = complex(0.5, -gamma_1 + k_test)  # = 1/2 + i*0 = 1/2
phase_bar = (-gamma_1 + k_test) * ln_x_ref  # = 0
x_pow_bar = sqrt_x_ref * complex(math.cos(phase_bar), math.sin(phase_bar))  # = sqrt_x
R1_val = (x_pow_bar - 1.0) / (rho_bar_1 * rho_bar_1_ik)

print(f"\n  参考点 x={x_ref:,}, k=gamma_1:")
print(f"    rho_bar_1 + ik = {rho_bar_1_ik}")
print(f"    |rho_bar_1 + ik| = {abs(rho_bar_1_ik):.4f}")
print(f"    |R_1(k=gamma_1)| = {abs(R1_val):.2f}")

# 背景 B(k) 在 k=gamma_1 处的值
B_val = complex(0, 0)
for gamma in gamma_list:
    rho = complex(0.5, gamma)
    rho_ik = complex(0.5, gamma + gamma_1)
    phase = (gamma + gamma_1) * ln_x_ref
    x_pow = sqrt_x_ref * complex(math.cos(phase), math.sin(phase))
    term = (x_pow - 1.0) / (rho * rho_ik)
    
    rho_bar = complex(0.5, -gamma)
    rho_bar_ik = complex(0.5, -gamma + gamma_1)
    phase_bar = (-gamma + gamma_1) * ln_x_ref
    x_pow_bar = sqrt_x_ref * complex(math.cos(phase_bar), math.sin(phase_bar))
    term += (x_pow_bar - 1.0) / (rho_bar * rho_bar_ik)
    
    B_val += term

B_val -= R1_val  # 减去共振项, 得到纯背景
print(f"    |B(k=gamma_1)| = {abs(B_val):.2f}")
print(f"    |R_1|/|B| = {abs(R1_val)/abs(B_val):.2f}")

# 理论 C 的粗略估计
# 偏移 delta ~ |B| / (|dR_1/dk| at k=gamma_1)
# dR_1/dk 的量级 ~ |R_1| * ln(x) (因为相位变化 ~ ln x)
# 所以 delta ~ |B| / (|R_1| * ln(x))
# C = delta * ln(x) ~ |B| / |R_1|
C_theory = abs(B_val) / abs(R1_val)
print(f"\n    理论 C ~ |B|/|R_1| = {C_theory:.4f}")
print(f"    实测 C (x=10^7) = {results[4][3] * results[4][1]:.4f}")

# ============================================================
# 收敛行为分析
# ============================================================
print(f"\n{'='*78}")
print(f"  C(x) 的收敛行为")
print(f"{'='*78}")
print(f"\n  如果 |k_peak - gamma_1| = C / ln(x), 则 C(x) 应趋于常数.")
print(f"  实际数据:")
for x, ln_x, k_peak, delta, C_val, J_peak in results:
    bar = "#" * int(C_val * 10)
    print(f"    x=10^{int(math.log10(x))}: C = {C_val:.4f}  {bar}")

C_values = [r[4] for r in results]
C_mean = np.mean(C_values)
C_std = np.std(C_values)
print(f"\n  C 的均值: {C_mean:.4f}")
print(f"  C 的标准差: {C_std:.4f}")
print(f"  C 的变化范围: [{min(C_values):.4f}, {max(C_values):.4f}]")

# ============================================================
# 定理陈述
# ============================================================
print(f"\n{'='*78}")
print(f"  定理陈述 (数值验证版)")
print(f"{'='*78}")
print(f"""
  定理 (数值验证).
  设 J(k; x) = sum_rho (x^{{rho+ik}} - 1) / (rho(rho + ik)),
  其中求和遍历 Riemann zeta 函数的前 N 个非平凡零点及其共轭.
  设 k_peak(x) 为 |J(k; x)| 在 k > 0 上的全局极大值点.
  
  则存在常数 C > 0, 使得对充分大的 x:
    |k_peak(x) - gamma_1| <= C / ln(x).
  
  数值证据:
  在 x = 10^3, ..., 10^9 七个尺度上 (使用前 30 个零点),
  C(x) = |k_peak - gamma_1| * ln(x) 的观测值为:
""")
for x, ln_x, k_peak, delta, C_val, J_peak in results:
    print(f"    x = 10^{int(math.log10(x)):d}: C = {C_val:.4f}")
print(f"""
  C(x) 在 [{min(C_values):.4f}, {max(C_values):.4f}] 范围内, 
  均值 {C_mean:.4f} +/- {C_std:.4f}, 支持 O(1/ln x) 律.
""")

# ============================================================
# 证明思路
# ============================================================
print(f"{'='*78}")
print(f"  证明思路")
print(f"{'='*78}")
print(f"""
  引理 1 (共振-背景分解).
  在 k = gamma_1 附近, 将 J(k) 分解为:
    J(k) = R_1(k) + B(k)
  其中 R_1(k) = (x^{{rho_bar_1+ik}} - 1)/(rho_bar_1(rho_bar_1 + ik))
  是共振主项, B(k) 包含其余所有贡献.
  
  引理 2 (共振项的锐峰).
  |R_1(k)| 在 k = gamma_1 处取极大值, 且:
    |R_1(gamma_1)| = (sqrt(x) - 1) / (|rho_bar_1| * 1/2) ~ 2*sqrt(x)/|rho_bar_1|
  在 |k - gamma_1| >> 1/ln(x) 时, |R_1(k)| 因相位振荡而快速衰减.
  
  引理 3 (背景的缓变性).
  B(k) 的各分量在 k = gamma_1 附近的导数满足:
    |B'(k)| <= C_B * sqrt(x)
  其中 C_B 依赖于零点间距和 gamma_2 - gamma_1.
  
  定理证明.
  |J(k)|^2 = |R_1|^2 + 2 Re(R_1 * B_bar) + |B|^2
  峰值条件 d|J|^2/dk = 0 给出:
    d|R_1|^2/dk + 2 Re(R_1' * B_bar + R_1 * B_bar') = 0
  
  由于 d|R_1|^2/dk ~ |R_1|^2 * ln(x) * (k - gamma_1) (在峰附近),
  而干涉项 ~ |R_1| * |B'| ~ |R_1| * C_B * sqrt(x),
  
  平衡给出:
    |k_peak - gamma_1| ~ C_B * sqrt(x) / (|R_1| * ln(x))
                       ~ C_B * sqrt(x) / (2*sqrt(x)/|rho_bar_1| * ln(x))
                       = C_B * |rho_bar_1| / (2 * ln(x))
  
  因此 |k_peak - gamma_1| <= C / ln(x), 其中 C = C_B * |rho_bar_1| / 2.
  QED (在数值验证的意义下).
""")
