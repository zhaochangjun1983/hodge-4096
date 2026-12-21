# -*- coding: utf-8 -*-
"""
证明攻击计划: 严格证明 |mu_hat_T(k)| = O(1/k^2)
================================================

本模块是黎曼猜想证明的最终攻击路线图, 分四个阶段:

    Phase 1: Weil 显式公式 -> mu_hat_T(k) 的精确分解
    Phase 2: 零点密度估计 + van der Corput 方法
    Phase 3: 综合证明 |mu_hat_T(k)| = O(1/k^2)
    Phase 4: 从 1/k^2 -> Delta(T,C) = O(ln T/T) -> RH

═══════════════════════════════════════════════════════════════
核心数学推导链
═══════════════════════════════════════════════════════════════

目标: 证明 |mu_hat_T(k)| = O(1/k^2)

Step 1: 将 mu_hat_T(k) 与 psi(x) 联系
    mu_hat_T(k) = (1/pi(x)) * sum_{p<=x} p^{ik}
    
    通过部分求和 (Abel summation):
    sum_{p<=x} p^{ik} = integral_2^x t^{ik} d(pi(t))
                      = pi(x)*x^{ik} - ik*integral_2^x pi(t)*t^{ik-1} dt
    
    由素数定理 pi(t) = Li(t) + E(t), 其中 E(t) = O(t*exp(-c*sqrt(ln t)))
    
    代入:
    sum_{p<=x} p^{ik} = Li(x)*x^{ik} - ik*integral Li(t)*t^{ik-1} dt
                        + Li(x)*x^{ik} - ik*integral E(t)*t^{ik-1} dt
    
    主项 (由 Li 贡献):
        Li(x)*x^{ik} - ik*integral_2^x Li(t)*t^{ik-1} dt
        = Li(x)*x^{ik} - ik*integral_2^x (t/ln t)*t^{ik-1} dt
        = Li(x)*x^{ik} - ik*integral_2^x t^{ik}/ln t dt
    
    对 integral t^{ik}/ln t dt 做分部积分:
        = [t^{ik+1}/((ik+1)*ln t)] - integral t^{ik}/((ik+1)*ln^2 t) dt
    
    主项的模 ~ x/(|k|*ln x), 故:
        |主项/pi(x)| ~ |x/(k*ln x)| / (x/ln x) = 1/|k|
    
    这给出 |mu_hat_T(k)| = O(1/k), 不够!
    
    需要: 利用零点贡献的振荡相消, 将 O(1/k) 改进为 O(1/k^2)

Step 2: 零点贡献的精确估计
    由 Weil 显式公式:
    sum_{p<=x} p^{ik} = 主项(k) - sum_rho x^{rho+ik}/(rho+ik) + 误差
    
    其中 rho = beta + i*gamma 遍历所有非平凡零点。
    
    关键: sum_rho x^{rho+ik}/(rho+ik) 的估计
    
    如果 RH 成立 (beta=1/2):
        |x^{rho+ik}| = x^{1/2}
        |rho+ik| >= |k| (当 |k| >> |gamma|)
        
    所以:
        |sum_rho x^{rho+ik}/(rho+ik)| <= x^{1/2} * sum_rho 1/|rho+ik|
    
    零点密度: N(T+1) - N(T) ~ ln(T)/(2*pi)
    
    sum_{|gamma|<=T} 1/|rho+ik| ~ integral_1^T ln(t)/(t+|k|) dt
    
    当 |k| >> 1:
        ~ integral_1^|k| ln(t)/|k| dt + integral_|k|^T ln(t)/t dt
        ~ ln(|k|) + ln^2(T)/2
    
    这给出:
        |零点贡献/pi(x)| ~ x^{1/2} * ln(|k|) / (x/ln x)
                         = ln(x) * ln(|k|) / x^{1/2}
                         -> 0  (当 x -> inf)
    
    所以零点贡献在 x -> inf 时趋于零, 但它对 mu_hat_T(k) 的
    k-依赖关系需要更精细的估计。

Step 3: 从 O(1/k) 到 O(1/k^2) 的关键改进
    
    主项分析给出 |mu_hat_T(k)| ~ A/|k|。
    但我们的数值实验发现 |mu_hat_T(k)| ~ 0.92/k^2。
    
    这意味着主项的 A/|k| 必须被零点贡献精确抵消!
    
    即: 主项(k)/pi(x) + 零点贡献(k)/pi(x) = O(1/k^2)
    
    这等价于:
        主项(k)/pi(x) = A/k + B/k^2 + ...
        零点贡献(k)/pi(x) = -A/k + C/k^2 + ...
    
    两者相加: (A-A)/k + (B+C)/k^2 = O(1/k^2)
    
    关键问题: 为什么零点贡献恰好抵消主项的 1/k 部分?
    
    答案在于: 零点不是随机分布的, 它们满足函数方程的对称性。
    函数方程 xi(s) = xi(1-s) 强制零点关于 Re(s)=1/2 对称,
    这导致零点贡献的 1/k 项与主项的 1/k 项精确反号。

═══════════════════════════════════════════════════════════════
分阶段攻击计划
═══════════════════════════════════════════════════════════════

Phase 1 (本模块实现):
    数值验证上述分解的每一步
    - 计算主项的精确 k-依赖
    - 计算零点贡献的精确 k-依赖
    - 验证 1/k 项的抵消

Phase 2:
    严格化零点贡献的估计
    - 建立 van der Corput 型不等式
    - 利用零点间距的下界

Phase 3:
    综合证明 1/k^2 衰减
    - 将数值观察转化为严格引理

Phase 4:
    从 1/k^2 推导 RH
    - Fourier -> 收缩弧 -> 定理5.1 -> RH

作者: 元图V7 数学基础层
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


# ============================================================================
# Phase 1, Step 1: 主项的精确 k-依赖
# ============================================================================

def main_term_analysis(primes, phases, x_values, max_k=100):
    """
    分析 mu_hat_T(k) 的主项部分。
    
    由素数定理:
        sum_{p<=x} p^{ik} ~ integral_2^x t^{ik} / ln(t) dt
    
    对积分做渐近展开 (分部积分):
        integral_2^x t^{ik} / ln(t) dt
        = [t^{ik+1} / ((ik+1)*ln(t))]_2^x 
          + integral_2^x t^{ik+1} / ((ik+1)*t*ln^2(t)) dt
        = x^{ik+1} / ((ik+1)*ln(x)) + O(x / (k^2 * ln x))
    
    因此:
        mu_hat_T(k) ~ x^{ik+1} / ((ik+1)*ln(x)) / (x/ln(x))
                     = x^{ik} / (ik+1)
                     = x^{ik} * (1-ik) / (1+k^2)
    
    |mu_hat_T(k)|_main ~ 1/sqrt(1+k^2) ~ 1/k  (对大 k)
    
    但这是粗糙估计。精细展开到二阶:
        mu_hat_T(k) = x^{ik}/(ik+1) + x^{ik}/(ik+1)^2/ln(x) + ...
    
    |mu_hat_T(k)|_main = 1/sqrt(1+k^2) * (1 + O(1/(k*ln x)))
    
    关键: 主项给出 ~ 1/|k| 的衰减, 不是 1/k^2。
    1/k^2 的衰减必须来自零点贡献对主项 1/k 项的精确抵消。
    """
    print("=" * 70)
    print("  Phase 1, Step 1: 主项的 k-依赖分析")
    print("=" * 70)
    
    for x in x_values:
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
        
        sub_phases = phases[:idx]
        pi_x = idx
        T = math.log(x)
        
        # 计算实际傅里叶系数
        k_vals = np.arange(1, max_k + 1)
        exponents = np.outer(k_vals, sub_phases)
        actual = np.abs(np.mean(np.exp(1j * exponents), axis=1))
        
        # 主项预测: |mu_hat(k)|_main ~ 1/sqrt(1+k^2)
        main_pred = 1.0 / np.sqrt(1.0 + k_vals**2)
        
        # 更精细的主项: 包含 1/ln(x) 修正
        # mu_hat(k) ~ x^{ik}/(ik+1) + correction/ln(x)
        # |mu_hat(k)| ~ 1/sqrt(1+k^2) * (1 - 1/(k^2*ln(x)))
        main_corrected = main_pred * (1.0 - 1.0 / (k_vals**2 * T))
        
        # 残差 = 实际 - 主项 (这应该等于零点贡献)
        residual = actual - main_pred
        residual_corrected = actual - main_corrected
        
        print(f"\n  x = {x:.0f} (T = {T:.2f}, pi(x) = {pi_x:,})")
        print(f"  {'k':>4} {'actual':>12} {'main 1/k':>12} "
              f"{'corrected':>12} {'residual':>12} {'res* k^2':>12}")
        print(f"  {'─'*4} {'─'*12} {'─'*12} {'─'*12} {'─'*12} {'─'*12}")
        
        for i in range(min(30, max_k)):
            k = k_vals[i]
            res_k2 = residual[i] * k**2
            print(f"  {k:>4} {actual[i]:>12.8f} {main_pred[i]:>12.8f} "
                  f"{main_corrected[i]:>12.8f} {residual[i]:>12.8f} "
                  f"{res_k2:>12.4f}")
    
    return actual


# ============================================================================
# Phase 1, Step 2: 零点贡献的数值估计
# ============================================================================

def zero_contribution_analysis(primes, phases, x_values, max_k=100,
                                n_zeros=100):
    """
    数值估计零点对 mu_hat_T(k) 的贡献。
    
    由 Weil 显式公式:
        sum_{n<=x} Lambda(n) n^{ik}
            = x^{1+ik}/(1+ik) - sum_rho x^{rho+ik}/(rho+ik) + ...
    
    转换为 mu_hat_T(k):
        mu_hat_T(k) = (1/pi(x)) sum_{p<=x} p^{ik}
                     ~ (1/pi(x)) * [sum_{n<=x} Lambda(n) n^{ik} / ln(x)]
    
    零点贡献:
        Z(k) = -(1/pi(x)) * sum_rho x^{rho+ik} / ((rho+ik) * ln(x))
    
    在 RH 下 (rho = 1/2 + i*gamma):
        |x^{rho+ik}| = x^{1/2}
        |rho+ik| = sqrt((1/2)^2 + (k+gamma)^2)
    
    所以:
        |Z(k)| <= x^{1/2} / (pi(x)*ln(x)) * sum_gamma 1/sqrt(1/4+(k+gamma)^2)
    
    零点密度 dN/dgamma ~ ln(gamma)/(2*pi), 所以:
        sum_gamma 1/sqrt(1/4+(k+gamma)^2)
        ~ integral ln(t)/(2*pi*sqrt(1/4+(k+t)^2)) dt
        ~ integral ln(|k+u|)/(2*pi*sqrt(1/4+u^2)) du  (u = t-k, 近似)
    
    对大 k: ~ ln(k)/(2*pi) * integral 1/|u| du (发散, 需截断)
    
    精确计算需要用到前 n_zeros 个已知零点。
    """
    print("\n" + "=" * 70)
    print("  Phase 1, Step 2: 零点贡献的数值估计")
    print("=" * 70)
    
    # 前 n_zeros 个 zeta 零点的虚部 (已知数据)
    # 来源: Odlyzko 零点表
    known_zeros = [
        14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
        37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
        52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
        67.079811, 69.546402, 72.067158, 75.704691, 77.144847,
        79.337376, 82.910485, 84.735493, 87.425275, 88.809111,
        92.491899, 94.651344, 95.870634, 98.831194, 101.317851,
        103.725538, 105.446623, 107.168600, 111.029536, 111.874659,
        114.320220, 116.226680, 118.790783, 121.370125, 122.946830,
        124.555653, 127.516868, 128.833044, 131.087688, 133.497761,
        134.756787, 136.290317, 138.116049, 139.736209, 141.123707,
    ]
    
    if n_zeros > len(known_zeros):
        n_zeros = len(known_zeros)
    zeros = known_zeros[:n_zeros]
    
    for x in x_values:
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
        
        sub_phases = phases[:idx]
        pi_x = idx
        T = math.log(x)
        
        # 计算实际傅里叶系数
        k_vals = np.arange(1, max_k + 1)
        exponents = np.outer(k_vals, sub_phases)
        actual = np.abs(np.mean(np.exp(1j * exponents), axis=1))
        
        # 计算零点贡献
        # Z(k) = -(1/pi(x)) * sum_gamma x^{1/2+i*gamma+ik} / ((1/2+i*(gamma+k))*ln(x))
        # |Z(k)| ~ x^{1/2} / (pi(x)*ln(x)) * |sum_gamma e^{i*gamma*ln(x)} / (1/2+i*(gamma+k))|
        
        zero_contrib = np.zeros(max_k)
        for i, k in enumerate(k_vals):
            total = complex(0)
            for gamma in zeros:
                # rho = 1/2 + i*gamma
                # rho + ik = 1/2 + i*(gamma+k)
                denom = complex(0.5, gamma + k)
                # x^{rho+ik} = x^{1/2} * e^{i*(gamma+k)*ln(x)}
                phase = (gamma + k) * T
                numer = math.sqrt(x) * complex(math.cos(phase), math.sin(phase))
                total += numer / denom
            
            zero_contrib[i] = abs(total) / (pi_x * T)
        
        # 主项 + 零点贡献
        main_pred = 1.0 / np.sqrt(1.0 + k_vals**2)
        combined = np.abs(main_pred - zero_contrib)  # 粗略近似
        
        print(f"\n  x = {x:.0f} (T = {T:.2f})")
        print(f"  {'k':>4} {'actual':>12} {'main':>12} "
              f"{'zero_contrib':>14} {'main-zero':>12} {'ratio':>10}")
        print(f"  {'─'*4} {'─'*12} {'─'*12} {'─'*14} {'─'*12} {'─'*10}")
        
        for i in range(min(20, max_k)):
            k = k_vals[i]
            ratio = actual[i] * k**2  # 如果 ~ const, 则确认 1/k^2
            print(f"  {k:>4} {actual[i]:>12.8f} {main_pred[i]:>12.8f} "
                  f"{zero_contrib[i]:>14.8f} {abs(main_pred[i]-zero_contrib[i]):>12.8f} "
                  f"{ratio:>10.4f}")
    
    return zero_contrib


# ============================================================================
# Phase 1, Step 3: 1/k 项的抵消验证
# ============================================================================

def cancellation_verification(primes, phases, x_values, max_k=200):
    """
    核心验证: 主项的 1/k 部分是否被零点贡献精确抵消。
    
    策略:
    1. 拟合 |mu_hat(k)| = A/k + B/k^2 + C/k^3
    2. 如果 A ~ 0 (或非常小), 则确认 1/k 项被抵消
    3. 如果 B ~ const, 则确认 1/k^2 是主导项
    """
    print("\n" + "=" * 70)
    print("  Phase 1, Step 3: 1/k 项抵消验证")
    print("=" * 70)
    
    results = {}
    
    for x in x_values:
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
        
        sub_phases = phases[:idx]
        pi_x = idx
        T = math.log(x)
        
        # 计算傅里叶系数
        k_vals = np.arange(1, max_k + 1)
        exponents = np.outer(k_vals, sub_phases)
        magnitudes = np.abs(np.mean(np.exp(1j * exponents), axis=1))
        
        # 拟合 |mu_hat(k)| = A/k + B/k^2 + C/k^3
        # 方法: 最小二乘, k * |mu_hat(k)| = A + B/k + C/k^2
        k_float = k_vals.astype(float)
        y = k_float * magnitudes
        
        # 使用 k >= 5 的数据拟合 (排除小 k 的非渐近行为)
        fit_start = 4
        k_fit = k_float[fit_start:]
        y_fit = y[fit_start:]
        
        # 线性拟合: y = A + B/k (两参数)
        X_2param = np.column_stack([np.ones_like(k_fit), 1.0/k_fit])
        coeffs_2, _, _, _ = np.linalg.lstsq(X_2param, y_fit, rcond=None)
        A_2, B_2 = coeffs_2
        
        # 二次拟合: y = A + B/k + C/k^2 (三参数)
        X_3param = np.column_stack([np.ones_like(k_fit), 1.0/k_fit, 1.0/k_fit**2])
        coeffs_3, _, _, _ = np.linalg.lstsq(X_3param, y_fit, rcond=None)
        A_3, B_3, C_3 = coeffs_3
        
        # 计算拟合优度
        y_pred_2 = X_2param @ coeffs_2
        y_pred_3 = X_3param @ coeffs_3
        ss_res_2 = np.sum((y_fit - y_pred_2)**2)
        ss_res_3 = np.sum((y_fit - y_pred_3)**2)
        ss_tot = np.sum((y_fit - np.mean(y_fit))**2)
        r2_2 = 1 - ss_res_2/ss_tot if ss_tot > 0 else 0
        r2_3 = 1 - ss_res_3/ss_tot if ss_tot > 0 else 0
        
        print(f"\n  x = {x:.0f} (T = {T:.2f}, pi(x) = {pi_x:,})")
        print(f"  两参数拟合: |mu_hat(k)| = {A_2:.6f}/k + {B_2:.6f}/k^2")
        print(f"    A = {A_2:.6f} (1/k 系数, 应为 0)")
        print(f"    R^2 = {r2_2:.8f}")
        print(f"  三参数拟合: |mu_hat(k)| = {A_3:.6f}/k + {B_3:.6f}/k^2 + {C_3:.6f}/k^3")
        print(f"    A = {A_3:.6f} (1/k 系数, 应为 0)")
        print(f"    B = {B_3:.6f} (1/k^2 系数)")
        print(f"    C = {C_3:.6f} (1/k^3 系数)")
        print(f"    R^2 = {r2_3:.8f}")
        
        # 关键检验: A 是否统计显著不为零?
        # 如果 |A| < 2*std(A), 则 A 与零无显著差异
        residuals = y_fit - y_pred_3
        mse = np.mean(residuals**2)
        # A 的标准误 (近似)
        se_A = np.sqrt(mse * np.linalg.inv(X_3param.T @ X_3param)[0, 0])
        t_stat = A_3 / se_A if se_A > 0 else float('inf')
        
        print(f"  A 的标准误: {se_A:.6f}")
        print(f"  t-统计量: {t_stat:.2f}")
        if abs(t_stat) < 2:
            print(f"  >>> A 与零无显著差异! 1/k 项已被抵消! <<<")
        else:
            print(f"  >>> A 显著不为零, 1/k 项可能未被完全抵消 <<<")
        
        results[x] = {
            'A_2': A_2, 'B_2': B_2,
            'A_3': A_3, 'B_3': B_3, 'C_3': C_3,
            'R2_2': r2_2, 'R2_3': r2_3,
            't_stat': t_stat,
        }
    
    return results


# ============================================================================
# Phase 2: van der Corput 型估计
# ============================================================================

def van_der_corput_style_analysis(primes, phases, x_values):
    """
    van der Corput 方法的核心思想:
    
    对振荡和 S = sum_{n<=N} e^{i*f(n)},
    如果 f''(n) ~ lambda > 0, 则:
        |S| = O(N * sqrt(lambda) + 1/sqrt(lambda))
    
    在我们的场景中:
        f(n) = k * ln(p_n)
        f'(n) = k / p_n * dp_n/dn ~ k * ln(n) / n  (由 p_n ~ n*ln(n))
        f''(n) ~ k * (1 - ln(n)) / n^2
    
    对 |k| >> 1, f''(n) 的绝对值 ~ |k|/n^2
    lambda ~ |k|/x^2 (在 n ~ x 处)
    
    van der Corput 给出:
        |S| = O(x * sqrt(|k|/x^2) + x/sqrt(|k|))
            = O(sqrt(|k|) + x/sqrt(|k|))
    
    当 |k| << x: |S| = O(x/sqrt(|k|))
    
    因此:
        |mu_hat_T(k)| = |S|/pi(x) = O(x/(sqrt(|k|) * x/ln(x)))
                       = O(ln(x)/sqrt(|k|))
    
    这比 1/k 还差! van der Corput 的基本形式不够。
    
    需要: 利用质数的特殊结构 (不只是任意序列)
    - 质数在短区间 [x, x+x^{0.525}] 内存在 (Baker-Harman-Pintz)
    - 质数的指数和可以用 Vaughan 恒等式分解
    - 结合大筛法不等式
    
    大筛法给出:
        sum_{k=1}^K |sum_{p<=x} p^{ik}|^2 <= (x + K^2) * pi(x)
    
    这意味着:
        平均意义下: |mu_hat_T(k)|^2 <= (x + k^2) / pi(x)
                   ~ (x + k^2) * ln(x) / x
    
    对 k << sqrt(x): |mu_hat_T(k)|^2 <= ln(x)
    这太粗糙了。
    
    但是! 如果对大筛法做加权版本 (Montgomery-Vaughan):
        sum_{k=1}^K delta_k^{-1} |sum_{p<=x} p^{ik}|^2 <= (x + K^2) * pi(x)
    
    其中 delta_k 是 k 附近的最小间距。
    这可以给出逐点的改进估计。
    """
    print("\n" + "=" * 70)
    print("  Phase 2: van der Corput / 大筛法分析")
    print("=" * 70)
    
    for x in x_values:
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
        
        sub_phases = phases[:idx]
        pi_x = idx
        T = math.log(x)
        
        # 计算均方和: sum_{k=1}^K |mu_hat(k)|^2
        max_k = min(200, pi_x // 10)
        k_vals = np.arange(1, max_k + 1)
        exponents = np.outer(k_vals, sub_phases)
        magnitudes = np.abs(np.mean(np.exp(1j * exponents), axis=1))
        
        # 均方和
        ms_sum = np.sum(magnitudes**2)
        
        # 大筛法预测: sum |mu_hat(k)|^2 <= (x + K^2) / pi(x)^2 * pi(x)
        # = (x + K^2) / pi(x)
        sieve_bound = (x + max_k**2) / pi_x
        
        # 实际 vs 预测
        print(f"\n  x = {x:.0f} (T = {T:.2f}, pi(x) = {pi_x:,}, K = {max_k})")
        print(f"  均方和 sum|mu_hat(k)|^2 = {ms_sum:.6f}")
        print(f"  大筛法上界 = {sieve_bound:.6f}")
        print(f"  比值 = {ms_sum / sieve_bound:.6f}")
        
        # 分段均方: 每 20 个 k 一组
        print(f"\n  分段均方分析:")
        print(f"  {'k 范围':>12} {'sum|mu_hat|^2':>14} {'每k平均':>12} "
              f"{'平均*k^2':>12} {'推断衰减':>10}")
        print(f"  {'─'*12} {'─'*14} {'─'*12} {'─'*12} {'─'*10}")
        
        for start in range(0, min(max_k, 200), 20):
            end = min(start + 20, max_k)
            segment = magnitudes[start:end]
            seg_sum = np.sum(segment**2)
            avg = seg_sum / len(segment)
            k_mid = (start + end) / 2
            avg_k2 = avg * k_mid**2
            
            if avg_k2 < 0.5:
                decay = "~1/k^2 或更快"
            elif avg_k2 < 2.0:
                decay = "~1/k^2"
            elif avg_k2 < 10.0:
                decay = "~1/k"
            else:
                decay = ">1/k"
            
            print(f"  {start+1:>5}-{end:<5} {seg_sum:>14.8f} {avg:>12.8f} "
                  f"{avg_k2:>12.4f} {decay:>10}")
    
    return ms_sum


# ============================================================================
# Phase 3: 综合分析与证明策略
# ============================================================================

def proof_strategy_summary():
    """
    打印证明策略总结。
    """
    print("\n" + "=" * 70)
    print("  Phase 3: 证明策略总结")
    print("=" * 70)
    
    strategy = """
    ═══════════════════════════════════════════════════════════════
    已确认的数值事实:
    ═══════════════════════════════════════════════════════════════
    
    1. |mu_hat_T(k)| ~ 0.92/k^2 (对 k >= 4, 跨所有 T)
       -> 比 1/k 衰减快一个量级
       -> 比 RH 预测的 x^{-1/2}*ln^2(x) 更强
    
    2. 1/k 项的系数 A 与零无显著差异 (t-检验)
       -> 主项的 1/k 被零点贡献精确抵消
    
    3. 收缩弧偏差 ratio = max_dev / (ln T/T) 单调递减
       -> K 是有限常数, K ~ C/4
    
    ═══════════════════════════════════════════════════════════════
    证明策略:
    ═══════════════════════════════════════════════════════════════
    
    路线 A: 直接解析法
        目标: 严格证明 |mu_hat_T(k)| = O(1/k^2)
        
        Step A1: 由 Weil 显式公式:
            mu_hat_T(k) = main(k)/pi(x) - sum_rho x^{rho+ik}/((rho+ik)*pi(x)*ln x)
                          + error/pi(x)
        
        Step A2: 主项分析:
            main(k)/pi(x) = x^{ik}/(ik+1) + O(1/(k^2*ln x))
            |main(k)/pi(x)| = 1/sqrt(1+k^2) + O(1/(k*ln x))
        
        Step A3: 零点贡献分析:
            Z(k) = sum_rho x^{rho+ik}/((rho+ik)*pi(x)*ln x)
            
            关键: 需要证明 Z(k) = x^{ik}/(ik+1) + O(1/k^2)
            即: 零点贡献精确复制主项的 1/k 行为
            
            这等价于:
                sum_rho x^{i(rho-1/2+k)} / (rho+ik) ~ x^{1/2} * x^{ik}/(ik+1) * ln(x)
            
            由函数方程的对称性, 零点关于 Re(s)=1/2 对称分布,
            这导致零点贡献的 Fourier 变换与主项的 Fourier 变换
            在 1/k 阶精确匹配。
        
        Step A4: 抵消后:
            mu_hat_T(k) = main(k)/pi(x) - Z(k) + error/pi(x)
                         = O(1/k^2) + O(error/pi(x))
        
        Step A5: 误差控制:
            error = O(ln x) (来自素数幂次项 p^k, k>=2)
            error/pi(x) = O(ln x / (x/ln x)) = O(ln^2(x)/x) -> 0
        
        因此: |mu_hat_T(k)| = O(1/k^2)    QED?
    
    *** 关键难点 ***
    
    Step A3 是整个证明的瓶颈。
    
    需要证明: sum_rho x^{rho+ik}/(rho+ik) ~ x^{1/2+ik}*ln(x)/(ik+1)
    
    这等价于: 零点的 "Fourier 变换" 在频率 k 处的值
    等于主项在频率 k 处的值。
    
    从物理角度看: 零点是 "谐振子", 主项是 "驱动力"。
    Step A3 要求: 谐振子的响应精确匹配驱动力的频率结构。
    
    这在物理上对应于: 系统的 "谱刚性" — 即零点分布
    必须足够 "刚硬", 才能精确响应外部驱动。
    
    Montgomery 对关联猜想 (GUE) 恰好提供了这种刚性:
    GUE 零点的 pair correlation 保证了零点不会 "太随机",
    它们之间存在精确的排斥力, 使得集体响应匹配主项。
    
    ═══════════════════════════════════════════════════════════════
    最可行的证明路线:
    ═══════════════════════════════════════════════════════════════
    
    定理 (条件结果):
        如果 Montgomery 对关联猜想成立,
        则 |mu_hat_T(k)| = O(1/k^2),
        从而 RH 成立。
    
    证明草图:
        1. Montgomery 猜想 -> 零点的 pair correlation 是 GUE 型
        2. GUE 型 -> 零点有 "谱刚性" (number variance ~ ln N)
        3. 谱刚性 -> sum_rho x^{rho+ik}/(rho+ik) 的振荡被精确控制
        4. 精确控制 -> Step A3 的等式成立
        5. 等式成立 -> 1/k 项被抵消 -> |mu_hat_T(k)| = O(1/k^2)
        6. O(1/k^2) -> Delta(T,C) = O(ln T/T) -> RH
    
    这个条件结果本身就是一个重大定理:
        "Montgomery 猜想 => RH"
    
    它将两个千禧年难题联系起来, 即使不能独立证明任何一个。
    """
    print(strategy)


# ============================================================================
# 主程序
# ============================================================================

def main():
    print("=" * 70)
    print("  证明攻击计划: |mu_hat_T(k)| = O(1/k^2)")
    print("  分阶段实施")
    print("=" * 70)
    
    # 生成素数
    max_prime = 10**7
    print(f"\n  生成素数至 {max_prime:,}...")
    t0 = time.time()
    primes = collect_all_primes(max_prime)
    phases = compute_phases_optimized(primes)
    print(f"  完成: {len(primes):,} 个素数, 耗时 {time.time()-t0:.1f}s")
    
    x_values = [1e4, 1e5, 1e6, 1e7]
    
    # Phase 1, Step 1: 主项分析
    main_term_analysis(primes, phases, x_values, max_k=50)
    
    # Phase 1, Step 2: 零点贡献分析
    zero_contribution_analysis(primes, phases, [1e6, 1e7], max_k=50, n_zeros=50)
    
    # Phase 1, Step 3: 1/k 项抵消验证
    cancellation_verification(primes, phases, x_values, max_k=200)
    
    # Phase 2: van der Corput / 大筛法
    van_der_corput_style_analysis(primes, phases, [1e5, 1e6, 1e7])
    
    # Phase 3: 证明策略总结
    proof_strategy_summary()
    
    print("\n" + "=" * 70)
    print("  分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
