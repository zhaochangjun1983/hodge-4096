# -*- coding: utf-8 -*-
"""
大规模数值验证：π(10⁸) 级别的收缩弧常数 K 稳定性检验

内存优化策略：
- 使用 numpy bool 数组做筛法（1 bit/element via packbits）
- 质数用 int32 存储（10⁸ < 2³¹）
- 相位用 float32 存储
- 分段计算傅里叶系数，避免大数组同时驻留

预计内存：~200MB
预计时间：筛法 ~10s，相位计算 ~5s，验证 ~30s
"""

import numpy as np
import math
import time
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def segmented_sieve(limit: int, segment_size: int = 10**7):
    """
    分段 Eratosthenes 筛法。
    
    内存占用：O(segment_size + sqrt(limit))
    时间复杂度：O(limit * log(log(limit)))
    
    Yields:
        numpy arrays of primes in each segment
    """
    if limit < 2:
        return
    
    sqrt_limit = int(math.sqrt(limit)) + 1
    
    # 基础筛法：找 ≤ sqrt(limit) 的质数
    base_sieve = np.ones(sqrt_limit + 1, dtype=np.bool_)
    base_sieve[0] = base_sieve[1] = False
    for i in range(2, int(math.sqrt(sqrt_limit)) + 1):
        if base_sieve[i]:
            base_sieve[i*i::i] = False
    
    base_primes = np.nonzero(base_sieve)[0].astype(np.int32)
    print(f"  基础筛法完成: π({sqrt_limit}) = {len(base_primes)}")
    
    # 分段筛法
    total_primes = 0
    for low in range(2, limit + 1, segment_size):
        high = min(low + segment_size - 1, limit)
        seg_size = high - low + 1
        
        segment = np.ones(seg_size, dtype=np.bool_)
        
        for p in base_primes:
            # 找到 segment 中第一个 p 的倍数
            start = ((low + p - 1) // p) * p
            if start == p:
                start += p  # 跳过 p 本身
            idx_start = start - low
            if idx_start < seg_size:
                segment[idx_start::p] = False
        
        # 处理 low=0,1 的边界情况
        if low == 0:
            segment[0] = False
        if low <= 1 < high:
            segment[1 - low] = False
        
        primes_in_seg = low + np.nonzero(segment)[0]
        total_primes += len(primes_in_seg)
        
        yield primes_in_seg.astype(np.int32)
    
    print(f"  分段筛法完成: 总计 {total_primes} 个质数")


def collect_all_primes(limit: int, segment_size: int = 10**7):
    """收集所有质数到单个数组。"""
    all_primes = []
    t0 = time.time()
    
    for seg_primes in segmented_sieve(limit, segment_size):
        all_primes.append(seg_primes)
    
    primes = np.concatenate(all_primes)
    t1 = time.time()
    
    print(f"  质数收集完成: π({limit}) = {len(primes)}, 耗时 {t1-t0:.1f}s")
    print(f"  内存占用: {primes.nbytes / 1024**2:.1f} MB")
    
    return primes


def compute_phases_optimized(primes: np.ndarray) -> np.ndarray:
    """
    计算质数相位 θ_p = ln(p) mod 2π。
    使用 float32 节省内存。
    """
    t0 = time.time()
    # 分块计算避免大临时数组
    chunk_size = 10**6
    phases = np.empty(len(primes), dtype=np.float32)
    two_pi = np.float32(2 * math.pi)
    
    for i in range(0, len(primes), chunk_size):
        chunk = primes[i:i+chunk_size].astype(np.float64)
        log_p = np.log(chunk)
        phases[i:i+chunk_size] = np.mod(log_p, two_pi).astype(np.float32)
    
    t1 = time.time()
    print(f"  相位计算完成: 耗时 {t1-t0:.1f}s, 内存 {phases.nbytes / 1024**2:.1f} MB")
    
    return phases


def compute_fourier_spectrum_fast(phases: np.ndarray, max_k: int) -> np.ndarray:
    """
    快速计算傅里叶系数谱 |μ̂(k)| for k = 1, ..., max_k。
    使用向量化操作。
    """
    N = len(phases)
    result = np.zeros(max_k, dtype=np.float32)
    
    # 分块处理以控制内存
    chunk_size = 2 * 10**6
    
    for k in range(1, max_k + 1):
        total_cos = 0.0
        total_sin = 0.0
        
        for i in range(0, N, chunk_size):
            chunk = phases[i:i+chunk_size].astype(np.float64)
            angles = k * chunk
            total_cos += np.sum(np.cos(angles))
            total_sin += np.sum(np.sin(angles))
        
        result[k-1] = math.sqrt(total_cos**2 + total_sin**2) / N
    
    return result


def max_arc_deviation_fast(phases: np.ndarray, pi_x: int, 
                           arc_length: float, n_test_arcs: int = 200) -> float:
    """
    快速计算最大弧偏差。
    
    Δ = max_j |μ_T(I_j) - μ₀(I_j)|
    
    其中 I_j 是圆周上长度为 arc_length 的弧段。
    """
    mu_0_I = arc_length / (2 * math.pi)
    max_dev = 0.0
    
    # 将相位排序以加速区间计数
    sorted_phases = np.sort(phases)
    
    for j in range(n_test_arcs):
        start = (2 * math.pi * j) / n_test_arcs
        end = start + arc_length
        
        if end <= 2 * math.pi:
            # 标准区间
            left = np.searchsorted(sorted_phases, start, side='left')
            right = np.searchsorted(sorted_phases, end, side='right')
            count = right - left
        else:
            # 跨越 2π 边界
            end_wrapped = end - 2 * math.pi
            left = np.searchsorted(sorted_phases, start, side='left')
            right = np.searchsorted(sorted_phases, end_wrapped, side='right')
            count = (pi_x - left) + right
        
        mu_T_I = count / pi_x
        dev = abs(mu_T_I - mu_0_I)
        max_dev = max(max_dev, dev)
    
    return max_dev


def psi_x_fast(primes: np.ndarray, x: float) -> float:
    """
    快速计算 ψ(x) = Σ_{p^k ≤ x} ln(p)
    """
    result = 0.0
    for p in primes:
        if p > x:
            break
        pk = float(p)
        while pk <= x:
            result += math.log(pk)
            pk *= p
    return result


def run_large_scale_verification(limit: int = 10**8):
    """
    运行大规模数值验证。
    """
    print("=" * 70)
    print(f"  大规模数值验证: π(10^{int(math.log10(limit))})")
    print(f"  目标: 检验收缩弧常数 K(1.0) 的稳定性")
    print("=" * 70)
    
    total_t0 = time.time()
    
    # 1. 筛法
    print(f"\n[1/4] 分段筛法 (limit={limit:,})...")
    primes = collect_all_primes(limit)
    n_primes = len(primes)
    
    # 2. 相位计算
    print(f"\n[2/4] 计算质数相位...")
    phases = compute_phases_optimized(primes)
    
    # 3. 傅里叶谱分析（在几个关键 x 值上）
    print(f"\n[3/4] 傅里叶谱分析...")
    x_checkpoints = [10**4, 10**5, 10**6, 10**7, 10**8]
    x_checkpoints = [x for x in x_checkpoints if x <= limit]
    
    for x in x_checkpoints:
        idx = int(np.searchsorted(primes, x, side='right'))
        if idx < 100:
            continue
        
        T = math.log(x)
        sub_phases = phases[:idx]
        
        # 计算前10个傅里叶系数
        spectrum = compute_fourier_spectrum_fast(sub_phases, max_k=10)
        
        print(f"\n  x = {x:>12,} (T={T:.2f}, π(x)={idx:,})")
        print(f"  傅里叶系数 |μ̂_T(k)|:")
        for k in range(len(spectrum)):
            bar = "█" * int(spectrum[k] * 40)
            print(f"    k={k+1:2d}: {spectrum[k]:.6f} {bar}")
    
    # 4. 收缩弧常数 K(T) 的大规模验证
    print(f"\n[4/4] 收缩弧常数 K(T) 验证 (核心)...")
    
    # T 值选择：覆盖更大范围
    T_values = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    T_values = [T for T in T_values if math.exp(T) <= limit]
    
    print(f"\n  {'T':>4} {'x=e^T':>12} {'π(x)':>10} {'Δ(T,1)':>10} {'ln(T)/T':>10} {'K(T)':>8}")
    print(f"  {'─'*4} {'─'*12} {'─'*10} {'─'*10} {'─'*10} {'─'*8}")
    
    K_results = []
    
    for T in T_values:
        x = math.exp(T)
        x_int = int(x)
        idx = int(np.searchsorted(primes, x_int, side='right'))
        
        if idx < 100:
            continue
        
        sub_phases = phases[:idx]
        arc_length = 1.0 / T  # C=1.0, |I_T| = C/T
        
        # 计算最大弧偏差（使用200个测试弧段）
        n_arcs = min(200, max(50, int(2 * math.pi / arc_length)))
        dev = max_arc_deviation_fast(sub_phases, idx, arc_length, n_arcs)
        
        ln_T = math.log(T)
        K_est = dev * T / ln_T if ln_T > 0 else 0.0
        
        K_results.append({
            'T': T, 'x': x, 'pi_x': idx,
            'delta': dev, 'ln_T_over_T': ln_T / T,
            'K': K_est
        })
        
        print(f"  {T:>4d} {x:>12,.0f} {idx:>10,} {dev:>10.6f} {ln_T/T:>10.6f} {K_est:>8.4f}")
    
    # 统计分析
    if K_results:
        K_vals = np.array([r['K'] for r in K_results])
        
        # 只统计 T ≥ 8 的稳定区域
        stable_K = [r['K'] for r in K_results if r['T'] >= 8]
        
        print(f"\n  {'='*50}")
        print(f"  K(1.0) 统计:")
        print(f"    全部 T:  均值={np.mean(K_vals):.4f}, 标准差={np.std(K_vals):.4f}")
        print(f"    全部 T:  范围=[{np.min(K_vals):.4f}, {np.max(K_vals):.4f}]")
        
        if stable_K:
            stable_arr = np.array(stable_K)
            print(f"    T≥8:     均值={np.mean(stable_arr):.4f}, 标准差={np.std(stable_arr):.4f}")
            print(f"    T≥8:     范围=[{np.min(stable_arr):.4f}, {np.max(stable_arr):.4f}]")
        
        # 趋势分析：K 是否收敛？
        if len(K_results) >= 4:
            last_4 = [r['K'] for r in K_results[-4:]]
            trend = "收敛" if (max(last_4) - min(last_4)) < 0.05 else "仍在变化"
            print(f"    最后4个T的K值: {[f'{k:.4f}' for k in last_4]}")
            print(f"    收敛趋势: {trend}")
    
    # 5. ψ(x) 误差项验证（在几个关键点）
    print(f"\n  ψ(x) 误差项验证:")
    psi_checkpoints = [10**4, 10**5, 10**6, 10**7]
    psi_checkpoints = [x for x in psi_checkpoints if x <= limit]
    
    print(f"  {'x':>12} {'ψ(x)-x':>12} {'|ψ-x|/√x':>10} {'Schoenfeld':>12} {'比值':>8}")
    print(f"  {'─'*12} {'─'*12} {'─'*10} {'─'*12} {'─'*8}")
    
    for x in psi_checkpoints:
        psi = psi_x_fast(primes, float(x))
        err = psi - x
        rel = abs(err) / math.sqrt(x)
        schoenfeld = (1.0 / (8 * math.pi)) * math.sqrt(x) * (math.log(x)) ** 2
        ratio = abs(err) / schoenfeld if schoenfeld > 0 else 0
        
        print(f"  {x:>12,} {err:>12.2f} {rel:>10.4f} {schoenfeld:>12.2f} {ratio:>8.4f}")
    
    total_t1 = time.time()
    print(f"\n{'=' * 70}")
    print(f"  大规模验证完成，总耗时: {total_t1 - total_t0:.1f}s")
    print(f"{'=' * 70}")
    
    # 释放内存
    del primes, phases
    
    return K_results


if __name__ == "__main__":
    run_large_scale_verification(limit=10**8)
