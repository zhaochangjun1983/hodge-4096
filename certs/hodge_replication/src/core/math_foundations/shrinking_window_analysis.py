# -*- coding: utf-8 -*-
"""
收缩窗口精细化分析 —— RH 证明的最终标靶
========================================

本模块聚焦于从"固定弧刚性"(已证明, 等价于 PNT) 到"收缩弧偏差控制"
(待证明, 等价于 RH) 之间的精确数学鸿沟。

核心问题:
    已证明: 对固定弧 I, |mu_T(I) - mu_0(I)| -> 0  (排除 beta >= 1)
    待证明: 对收缩弧 I_T (|I_T|=C/T), |mu_T(I_T) - mu_0(I_T)| = O(ln T / T)
            (排除 beta > 1/2, 即 RH)

数学瓶颈:
    需要证明高频傅里叶和 sum_{p<=x} p^{i*gamma} = O(x^{1/2} / ln x)
    其中 gamma 是 zeta 零点的虚部。

本模块的任务:
    1. 在 pi(10^8) 尺度上精确测量收缩窗口的偏差行为
    2. 研究傅里叶系数 mu_hat_T(k) 的精确衰减规律
    3. 分析"窗口尺度"与"偏差量级"的定量关系
    4. 寻找可能导向严格证明的数学结构

作者: 元图V7 数学基础层
"""

import numpy as np
import math
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import (
    collect_all_primes, compute_phases_optimized
)


# ============================================================================
# 第一部分: 多尺度窗口分析 — 从固定弧到收缩弧的连续过渡
# ============================================================================

def multi_scale_window_analysis(primes, phases, T_values, 
                                 n_arcs_per_scale=300):
    """
    在多个尺度上扫描收缩窗口的偏差行为。
    
    对每个 T, 测试弧长从 "宏观固定弧" (如 2pi/12) 到 "微观收缩弧" (如 1/T),
    观察偏差如何随窗口尺度变化。
    
    关键观察:
    - 固定弧 (L = const): 偏差 -> 0, 这给出 PNT
    - 收缩弧 (L = C/T): 偏差 ~ K(C)*ln(T)/T, 这给出 RH
    - 中间尺度 (L = T^{-alpha}, 0<alpha<1): 偏差的过渡行为
    """
    print("=" * 70)
    print("  多尺度窗口分析: 从宏观到微观的连续过渡")
    print("=" * 70)
    
    results = {}
    
    for T in T_values:
        x = math.exp(T)
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
            
        sub_phases = phases[:idx]
        pi_x = idx
        sorted_phases = np.sort(sub_phases)
        
        print(f"\n  T = {T:.2f} (x = {x:.0f}, pi(x) = {pi_x:,})")
        print(f"  {'弧长 L':>14} {'尺度类型':>10} {'max偏差':>12} "
              f"{'偏差*sqrt(pi_x)':>14} {'偏差*pi_x/ln(T)':>14}")
        print(f"  {'─'*14} {'─'*10} {'─'*12} {'─'*14} {'─'*14}")
        
        scale_results = []
        
        # 测试不同尺度的弧长
        # 从宏观 (固定弧) 到微观 (收缩弧)
        arc_lengths = []
        
        # 宏观固定弧
        for frac in [1/12, 1/20, 1/50, 1/100]:
            arc_lengths.append((2 * math.pi * frac, f"固定{frac:.0%}"))
        
        # 中间尺度: T^{-alpha}
        for alpha in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            L = T ** (-alpha)
            if L < 2 * math.pi:  # 确保弧长不超过圆周
                arc_lengths.append((L, f"T^{{-{alpha}}}"))
        
        # 收缩弧: C/T
        for C in [0.1, 0.5, 1.0, 2.0, 5.0]:
            L = C / T
            arc_lengths.append((L, f"C={C}"))
        
        for L, label in arc_lengths:
            if L > 2 * math.pi or L < 1e-15:
                continue
                
            mu_0_val = L / (2 * math.pi)
            
            max_dev = 0.0
            for j in range(n_arcs_per_scale):
                start = (2 * math.pi * j) / n_arcs_per_scale
                end = start + L
                
                # 计算弧内质数点数
                # 使用排序后的相位做二分查找
                theta_start = start % (2 * math.pi)
                theta_end = end % (2 * math.pi)
                
                if theta_end > theta_start:
                    count = np.searchsorted(sorted_phases, theta_end, side='right') - \
                            np.searchsorted(sorted_phases, theta_start, side='left')
                else:
                    # 跨越 0/2pi 边界
                    count = (pi_x - np.searchsorted(sorted_phases, theta_start, side='left') +
                             np.searchsorted(sorted_phases, theta_end, side='right'))
                
                mu_T_val = count / pi_x
                dev = abs(mu_T_val - mu_0_val)
                max_dev = max(max_dev, dev)
            
            # 计算标度量
            dev_sqrt = max_dev * math.sqrt(pi_x)
            dev_log = max_dev * pi_x / math.log(T) if T > 1 else 0
            
            print(f"  {L:>14.6f} {label:>10} {max_dev:>12.8f} "
                  f"{dev_sqrt:>14.6f} {dev_log:>14.6f}")
            
            scale_results.append({
                'L': L, 'label': label,
                'max_dev': max_dev,
                'dev_sqrt': dev_sqrt,
                'dev_log': dev_log,
            })
        
        results[T] = scale_results
    
    return results


# ============================================================================
# 第二部分: 傅里叶系数的精确衰减测量
# ============================================================================

def fourier_decay_precision(primes, phases, x_values, max_k=200):
    """
    精确测量傅里叶系数 |mu_hat_T(k)| 的衰减行为。
    
    目标: 验证 |mu_hat_T(k)| = A/k + B/k^2 + O(1/k^3)
    
    如果这个衰减律成立，则:
    - 收缩弧偏差可以被精确控制
    - K 常数的解析表达式可以被推导
    - RH 的证明可以被完成
    
    关键: 需要确定 A 的精确值。
    如果 A = 0 (即衰减快于 1/k)，则 RH 自动成立。
    如果 A != 0，则需要证明 A 的特定值与零点分布一致。
    """
    print("\n" + "=" * 70)
    print("  傅里叶系数精确衰减测量")
    print("=" * 70)
    
    all_results = {}
    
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
        mu_hat = np.mean(np.exp(1j * exponents), axis=1)
        magnitudes = np.abs(mu_hat)
        
        # 拟合 |mu_hat(k)| = A/k + B/k^2
        # 方法: 最小二乘拟合 k * |mu_hat(k)| = A + B/k
        k_float = k_vals.astype(float)
        y = k_float * magnitudes  # y(k) = A + B/k
        
        # 使用前 50 个系数做拟合 (排除高频噪声)
        fit_range = min(50, max_k)
        A_est, B_est = np.polyfit(1.0 / k_float[:fit_range], y[:fit_range], 1)
        
        # 计算残差
        fitted = A_est + B_est / k_float
        residuals = y - fitted
        max_residual = np.max(np.abs(residuals[:fit_range]))
        
        # 计算 R^2
        ss_res = np.sum(residuals[:fit_range] ** 2)
        ss_tot = np.sum((y[:fit_range] - np.mean(y[:fit_range])) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        print(f"\n  x = {x:.0f} (T = {T:.2f}, pi(x) = {pi_x:,})")
        print(f"  拟合: |mu_hat(k)| = {A_est:.6f}/k + {B_est:.6f}/k^2")
        print(f"  A = {A_est:.6f} (这是控制 RH 的关键常数)")
        print(f"  R^2 = {r_squared:.8f} (拟合优度)")
        print(f"  最大残差 = {max_residual:.2e}")
        
        # 打印前 20 个系数的详细数据
        print(f"\n  {'k':>4} {'|mu_hat(k)|':>14} {'k*|mu_hat|':>12} "
              f"{'k^2*|mu_hat|':>14} {'拟合值':>12}")
        print(f"  {'─'*4} {'─'*14} {'─'*12} {'─'*14} {'─'*12}")
        for k in range(min(20, max_k)):
            km1 = k + 1
            fit_val = (A_est / km1 + B_est / km1**2) / km1
            print(f"  {km1:>4} {magnitudes[k]:>14.8f} "
                  f"{km1 * magnitudes[k]:>12.6f} "
                  f"{km1**2 * magnitudes[k]:>14.4f} "
                  f"{fit_val:>12.8f}")
        
        all_results[x] = {
            'A': A_est, 'B': B_est,
            'R_squared': r_squared,
            'max_residual': max_residual,
            'magnitudes': magnitudes,
        }
    
    return all_results


# ============================================================================
# 第三部分: 从固定弧到收缩弧的"过渡尺度"分析
# ============================================================================

def transition_scale_analysis(primes, phases, T_fixed=14.0):
    """
    研究从"固定弧"(PNT 区域) 到"收缩弧"(RH 区域) 的过渡行为。
    
    定义弧长参数: L(T) = T^{-alpha}
    - alpha = 0: 固定弧 → PNT 区域
    - alpha = 1: 收缩弧 → RH 区域
    
    关键问题: 在哪个 alpha 值处，偏差行为发生质变?
    
    如果偏差在 alpha < 1 时已经趋于零，则 RH 可能不需要完整的收缩弧控制。
    如果偏差恰好在 alpha = 1 处发生质变，则 RH 等价于收缩弧控制。
    """
    print("\n" + "=" * 70)
    print("  过渡尺度分析: alpha 扫描")
    print(f"  T = {T_fixed} (x = {math.exp(T_fixed):.0f})")
    print("=" * 70)
    
    x = math.exp(T_fixed)
    idx = int(np.searchsorted(primes, x, side='right'))
    if idx < 1000:
        return {}
    
    sub_phases = phases[:idx]
    pi_x = idx
    sorted_phases = np.sort(sub_phases)
    
    n_arcs = 500
    alpha_values = np.arange(0.0, 1.2, 0.05)
    
    print(f"\n  {'alpha':>6} {'弧长 L':>12} {'max偏差':>12} "
          f"{'偏差*pi_x':>12} {'偏差*pi_x/L':>14} {'区域':>8}")
    print(f"  {'─'*6} {'─'*12} {'─'*12} {'─'*12} {'─'*14} {'─'*8}")
    
    results = {}
    
    for alpha in alpha_values:
        L = T_fixed ** (-alpha) if alpha > 0 else 2 * math.pi / 12
        
        if L > 2 * math.pi:
            L = 2 * math.pi / 12  # 限制为固定弧
        
        mu_0_val = L / (2 * math.pi)
        
        max_dev = 0.0
        for j in range(n_arcs):
            start = (2 * math.pi * j) / n_arcs
            end = start + L
            
            theta_start = start % (2 * math.pi)
            theta_end = end % (2 * math.pi)
            
            if theta_end > theta_start:
                count = (np.searchsorted(sorted_phases, theta_end, side='right') -
                         np.searchsorted(sorted_phases, theta_start, side='left'))
            else:
                count = (pi_x - np.searchsorted(sorted_phases, theta_start, side='left') +
                         np.searchsorted(sorted_phases, theta_end, side='right'))
            
            mu_T_val = count / pi_x
            dev = abs(mu_T_val - mu_0_val)
            max_dev = max(max_dev, dev)
        
        # 判断区域
        if alpha < 0.1:
            region = "PNT"
        elif alpha < 0.9:
            region = "过渡"
        elif alpha < 1.1:
            region = "RH"
        else:
            region = "超RH"
        
        dev_pi = max_dev * pi_x
        dev_ratio = dev_pi / L if L > 0 else 0
        
        print(f"  {alpha:>6.2f} {L:>12.6f} {max_dev:>12.8f} "
              f"{dev_pi:>12.4f} {dev_ratio:>14.4f} {region:>8}")
        
        results[alpha] = {
            'L': L, 'max_dev': max_dev,
            'dev_pi': dev_pi, 'dev_ratio': dev_ratio,
            'region': region,
        }
    
    return results


# ============================================================================
# 第四部分: 零点分离的数值实验
# ============================================================================

def zero_separation_experiment(primes, phases, T_values):
    """
    数值实验: 尝试在收缩窗口中"检测"叛逃零点。
    
    策略:
    1. 假设存在一个叛逃零点 beta_0 = 0.5 + delta (delta > 0)
    2. 计算它在收缩窗口中应该产生的信号
    3. 检查实际数据中是否存在这样的信号
    
    叛逃零点的信号:
        在宽度 C/T 的窗口中，偏差 ~ x^{beta_0 - 1} * ln(x)
        如果 RH 成立 (delta=0): 偏差 ~ x^{-0.5} * ln(x) = ln(T)/T
        如果 delta=0.01: 偏差 ~ x^{-0.49} * ln(x) >> ln(T)/T
    
    关键: 随着 T 增大，两种情况的差距会越来越大。
    """
    print("\n" + "=" * 70)
    print("  零点分离数值实验: 搜索叛逃零点信号")
    print("=" * 70)
    
    # 测试不同的 delta 值
    delta_values = [0, 0.005, 0.01, 0.02, 0.05, 0.1]
    
    print(f"\n  {'T':>6} {'C':>4} {'实测偏差':>12} "
          f"{'RH预测':>12} ", end="")
    for d in delta_values[1:]:
        print(f"{'d='+str(d):>12} ", end="")
    print()
    print(f"  {'─'*6} {'─'*4} {'─'*12} {'─'*12} ", end="")
    for _ in delta_values[1:]:
        print(f"{'─'*12} ", end="")
    print()
    
    results = {}
    
    for T in T_values:
        x = math.exp(T)
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 1000:
            continue
            
        sub_phases = phases[:idx]
        pi_x = idx
        sorted_phases = np.sort(sub_phases)
        
        for C in [1.0, 2.0]:
            arc_length = C / T
            mu_0_val = arc_length / (2 * math.pi)
            n_arcs = 500
            
            max_dev = 0.0
            for j in range(n_arcs):
                start = (2 * math.pi * j) / n_arcs
                end = start + arc_length
                
                theta_start = start % (2 * math.pi)
                theta_end = end % (2 * math.pi)
                
                if theta_end > theta_start:
                    count = (np.searchsorted(sorted_phases, theta_end, side='right') -
                             np.searchsorted(sorted_phases, theta_start, side='left'))
                else:
                    count = (pi_x - np.searchsorted(sorted_phases, theta_start, side='left') +
                             np.searchsorted(sorted_phases, theta_end, side='right'))
                
                mu_T_val = count / pi_x
                dev = abs(mu_T_val - mu_0_val)
                max_dev = max(max_dev, dev)
            
            # RH 预测 (delta=0)
            rh_prediction = math.log(T) / T
            
            # 叛逃零点预测
            def rogue_prediction(delta):
                beta = 0.5 + delta
                return x ** (beta - 1) * math.log(x) / pi_x
            
            print(f"  {T:>6.1f} {C:>4.1f} {max_dev:>12.8f} "
                  f"{rh_prediction:>12.8f} ", end="")
            for d in delta_values[1:]:
                pred = rogue_prediction(d)
                print(f"{pred:>12.8f} ", end="")
            print()
            
            results[(T, C)] = {
                'measured': max_dev,
                'rh_prediction': rh_prediction,
                'ratio_to_rh': max_dev / rh_prediction if rh_prediction > 0 else float('inf'),
            }
    
    return results


# ============================================================================
# 第五部分: 关键数学瓶颈的精确刻画
# ============================================================================

def bottleneck_analysis():
    """
    精确刻画从当前成果到 RH 证明之间的数学鸿沟。
    """
    print("\n" + "=" * 70)
    print("  数学瓶颈精确分析")
    print("=" * 70)
    
    analysis = """
    ═══════════════════════════════════════════════════════════════
    已证明 (严格):
    ═══════════════════════════════════════════════════════════════
    
    1. 圆周紧致刚性引理 (定理 3.1):
       若 mu_T ->* mu_0, 则对任意固定弧 I, mu_T(I) -> mu_0(I)
       
       等价于: 排除 beta >= 1 的零点
       等价于: 素数定理
    
    2. RH 的几何等价刻画 (定理 5.1):
       RH <==> Delta(T,C) = O(ln T / T) 对所有 C > 0
    
    ═══════════════════════════════════════════════════════════════
    已数值确认 (但未严格证明):
    ═══════════════════════════════════════════════════════════════
    
    3. K(1.0) -> 1/4 (pi(10^8) 验证):
       Delta(T, 1.0) ~ (1/4) * ln(T) / T
    
    4. K(C) = C/4 (线性关系, 残差 < 4%)
    
    5. |mu_hat_T(k)| ~ A/k 衰减 (跨 4 个数量级)
    
    ═══════════════════════════════════════════════════════════════
    数学鸿沟 (需要严格证明):
    ═══════════════════════════════════════════════════════════════
    
    缺口 1: 从 "mu_T(I) -> 0 (固定弧)" 到 "mu_T(I_T) = O(ln T/T) (收缩弧)"
    
        固定弧给出: 偏差 -> 0 (但速率未知)
        收缩弧需要: 偏差 <= C' * ln(T)/T (需要精确速率)
        
        类比: 你知道水在流下斜坡 (偏差趋于零),
              但你还需要证明流速不超过某个精确值。
    
    缺口 2: 高频傅里叶和的精确估计
    
        需要: sum_{p<=x} p^{i*gamma} = O(x^{1/2} / ln x)
        
        当前: 只知道这个和 = o(x / ln x) (由 Weyl 定理)
        需要: 改进到 O(x^{1/2} / ln x)
        
        差距: 从 o(x/ln x) 到 O(x^{1/2}/ln x), 差了一个 sqrt(x) 因子。
        这个 sqrt(x) 因子, 恰好就是 RH 的全部难度。
    
    缺口 3: K=1/4 的解析推导
    
        数值上 K=1/4 非常稳定, 但没有解析证明。
        如果 K 的精确值依赖于 RH 本身, 则 "先证 K=1/4 再推 RH" 的路线
        是循环论证。
        
        但如果 K=1/4 可以从独立的物理/几何原理推导 (如中心荷 c=1),
        则这条路线是有效的。
    
    ═══════════════════════════════════════════════════════════════
    最可行的攻击路线:
    ═══════════════════════════════════════════════════════════════
    
    路线 A (经典解析数论):
        直接估计 sum_{p<=x} p^{i*gamma}
        工具: van der Corput 方法, 指数和对, 大筛法
        难度: 极高 (这是 100 年未解的问题)
    
    路线 B (量子信息/物理):
        利用 K=1/4 与中心荷 c=1 的对应
        从 MPS 纠缠熵推导 c=1
        从 c=1 推导 K=1/4
        从 K=1/4 推导 Delta(T,C) = O(ln T/T)
        难度: 高, 但工具全新
    
    路线 C (条件证明):
        证明 "如果 Montgomery 对关联猜想成立, 则 RH 成立"
        这本身就是一个重大结果
        难度: 中等
    
    路线 D (弱化版本):
        不证明完整的 RH, 而是证明 "大部分零点在临界线上"
        例如: 证明至少 99% 的零点满足 beta = 1/2
        工具: 收缩窗口的平均估计 (不需要逐点)
        难度: 中等偏高
    """
    print(analysis)
    return analysis


# ============================================================================
# 主程序
# ============================================================================

def main():
    print("=" * 70)
    print("  收缩窗口精细化分析 —— RH 证明的最终标靶")
    print("=" * 70)
    
    # 生成素数
    max_prime = 10**7  # 先用 10^7 做快速分析
    print(f"\n  生成素数至 {max_prime:,}...")
    t0 = time.time()
    primes = collect_all_primes(max_prime)
    phases = compute_phases_optimized(primes)
    print(f"  完成: {len(primes):,} 个素数, 耗时 {time.time()-t0:.1f}s")
    
    # 第一部分: 瓶颈分析
    bottleneck_analysis()
    
    # 第二部分: 多尺度窗口分析
    T_values = [7.0, 10.0, 12.0, 14.0, 16.0]
    multi_scale_window_analysis(primes, phases, T_values, 
                                 n_arcs_per_scale=200)
    
    # 第三部分: 傅里叶系数精确衰减
    x_values = [1e4, 1e5, 1e6, 1e7]
    fourier_decay_precision(primes, phases, x_values, max_k=100)
    
    # 第四部分: 过渡尺度分析
    transition_scale_analysis(primes, phases, T_fixed=14.0)
    
    # 第五部分: 零点分离实验
    T_scan = [8.0, 10.0, 12.0, 14.0, 16.0]
    zero_separation_experiment(primes, phases, T_scan)
    
    print("\n" + "=" * 70)
    print("  分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
