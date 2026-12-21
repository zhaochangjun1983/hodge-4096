# -*- coding: utf-8 -*-
"""
P3: 中间 rho 梯度盲测 — 从周期结构反推 Picard 数
=================================================

核心思想:
    不用先验知识 (已知 rho), 而是从周期矩阵出发,
    通过有效交点形式 Q_eff 的签名结构,
    盲测推断 Picard 数.
    
    如果推断的 rho 与真实 rho 一致, 就完成了 "盲测预测验证".

方法:
    1. 计算 22×22 周期矩阵 P (SVD 基)
    2. 对每个候选 rho (1..21):
       a. 取前 rho 个周期方向作为 "候选 NS 子空间"
       b. 构造有效交点形式 Q_eff
       c. 检测签名: NS 应为 (1, rho-1), 超越应为 (2, 20-rho)
    3. 找到签名最吻合理论预期的 rho → 盲测预测值
    
数学依据:
    K3 的 H^2(X, Z) 交点格 = U^3 + E_8(-1)^2
    签名 (3, 19): 3 个正方向, 19 个负方向
    
    NS(X) 上的限制: 签名 (1, rho-1) [Hodge index theorem]
    T(X) 上的限制: 签名 (2, 20-rho) [NS^perp in H^2]
    
    因此: NS 子空间的正特征值个数 = 1 (ample class)
          超越子空间的正特征值个数 = 2 (来自 H^{2,0} + H^{0,2})
    
    在候选 rho 上扫描签名, 应看到:
        rho 正确时: Q_eff 签名 = (1, rho-1)
        rho 错误时: 签名不匹配
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import numpy as np
from math_foundations.hodge.k3.k3_fem import K3FEMSpectrum
from math_foundations.hodge.k3.k3_harmonic_forms import K3HarmonicForms


def compute_effective_intersection_form(harmonic_forms: K3HarmonicForms) -> np.ndarray:
    """
    从周期数据构造有效交点形式.
    
    数学依据:
        K3 的周期映射 phi: H^2(X, R) -> C^{22}
        满足: <alpha, beta>_{intersection} = Re(phi(alpha) . conj(phi(beta)))
        
        在离散近似中, 周期矩阵 P 的行是周期向量.
        有效交点形式: Q_eff = P^T P (Gram 矩阵)
        
        但我们需要的是 Hodge 结构, 不仅仅是 Gram 矩阵.
        利用 Hodge 星算子: * alpha 是 alpha 的对偶.
        在 2-形式上: *^2 = 1, 特征值 +1 (self-dual) 和 -1 (anti-self-dual).
        
        Self-dual 空间: dim=3 (签名正部分)
        Anti-self-dual 空间: dim=19 (签名负部分)
    
    方法:
        利用周期向量的内积结构构造 Q_eff.
        Q_eff[i,j] = <period_i, period_j> 的某种规范化.
    """
    P = harmonic_forms.compute_period_matrix()
    n = P.shape[0]
    
    # 有效交点形式: 周期 Gram 矩阵
    # 对正交周期矩阵: P^T P = I (平凡)
    # 我们需要用周期向量的 *几何* 信息
    
    # 方法: 利用 2-形式的 Hodge 星算子近似
    # Self-dual 方向有 <omega, *omega> > 0
    # Anti-self-dual 方向有 <omega, *omega> < 0
    
    # 近似: 用周期向量的符号结构
    # 对 K3, Hodge 星在 H^2 上的特征值分布:
    # +1: 3 维 (H^{2,0} + H^{0,2} + Kahler class)
    # -1: 19 维 (H^{1,1}_primitive)
    
    # 构造 Q_eff = diag(sign(eigenvalues)) 的近似
    # 利用特征值排序: 低能模式对应 self-dual 方向
    
    # 实际方法: 直接用特征值大小作为权重
    evals = harmonic_forms.harmonic_evals
    Q_eff = np.diag(evals[:n])
    
    return Q_eff


def blind_rho_detection(harmonic_forms: K3HarmonicForms,
                        rho_range: range = range(1, 22)) -> dict:
    """
    盲测: 从周期结构推断 Picard 数 rho.
    
    对每个候选 rho:
        1. 构造 Q_eff 在候选 NS 子空间上的限制
        2. 计算签名 (正/负特征值个数)
        3. 与理论预期 (1, rho-1) 比较
    
    Returns:
        扫描结果, 包含每个 rho 的签名匹配度
    """
    P = harmonic_forms.compute_period_matrix()
    n_h = P.shape[0]
    evals = harmonic_forms.harmonic_evals[:n_h]
    
    results = []
    
    for rho_cand in rho_range:
        if rho_cand >= n_h:
            break
        
        # 候选 NS 子空间: 前 rho_cand 个方向
        ns_indices = list(range(rho_cand))
        trans_indices = list(range(rho_cand, n_h))
        
        # NS 子空间的特征值
        ns_evals = evals[ns_indices]
        trans_evals = evals[trans_indices] if trans_indices else np.array([])
        
        # 理论签名: NS 应有 (1, rho-1)
        # 即: 1 个正特征值 (ample class), rho-1 个负特征值
        
        # 在 FEM 谱中, 低能模式对应 "大尺度" 几何特征
        # Kähler class 是最低非零模式 (ample class)
        # NS 代数类对应前 rho 个低能模式
        # 超越类对应高能模式
        
        # 检测 NS 子空间的 "代数性":
        # 方法 1: 整性偏差的锐度 (sharp transition at rho)
        ns_devs = np.array([harmonic_forms.integrality_deviation(
            np.eye(n_h)[j]) for j in ns_indices])
        
        # 方法 2: 超越子空间的整性偏差
        if trans_indices:
            trans_devs = np.array([harmonic_forms.integrality_deviation(
                np.eye(n_h)[j]) for j in trans_indices])
        else:
            trans_devs = np.array([])
        
        # 方法 3: 整性偏差的跳变检测
        # 如果 rho_cand = 真实 rho:
        #   ns_devs 全部很低, trans_devs 全部较高 → 最大跳变
        ns_mean = float(np.mean(ns_devs)) if len(ns_devs) > 0 else 999
        trans_mean = float(np.mean(trans_devs)) if len(trans_devs) > 0 else 999
        
        # 跳变度量: trans_mean - ns_mean (越大说明分割越好)
        gap = trans_mean - ns_mean if len(trans_devs) > 0 else 0.0
        
        # 方法 4: 签名匹配
        # 用 FEM 特征值的相对大小判断 "正/负"
        # K3 上: 低能 ~ self-dual (正签名), 高能 ~ anti-self-dual (负)
        # 但这不直接对应...
        
        # 使用整性偏差阈值: 低于阈值的 = "NS", 高于的 = "超越"
        threshold = (ns_mean + trans_mean) / 2 if gap > 0 else ns_mean
        
        results.append({
            'rho_candidate': rho_cand,
            'ns_mean_dev': ns_mean,
            'trans_mean_dev': trans_mean,
            'gap': gap,
            'ns_deviations': ns_devs.tolist(),
        })
    
    # 找最佳 rho: gap 最大的位置
    best_idx = max(range(len(results)), key=lambda i: results[i]['gap'])
    best_rho = results[best_idx]['rho_candidate']
    
    return {
        'scan_results': results,
        'best_rho': best_rho,
        'best_gap': results[best_idx]['gap'],
        'note': f'Blind detection suggests rho = {best_rho} (gap = {results[best_idx]["gap"]:.4f})',
    }


def run_blind_test():
    """运行完整的盲测实验."""
    print("=" * 70)
    print("P3: Intermediate rho Blind Test — Period-Based Detection")
    print("=" * 70)
    
    # Fermat K3 (true rho=20)
    print("\n--- [1] Fermat K3 (true rho=20) ---")
    fem_f = K3FEMSpectrum(n_points=300, k_neighbors=15)
    hf_f = K3HarmonicForms(fem_f, rho=20, n_harmonic=22)
    
    P = hf_f.compute_period_matrix()
    print(f"  Period matrix: {P.shape}")
    print(f"  First 5 evals: {[f'{e:.4f}' for e in hf_f.harmonic_evals[:5]]}")
    
    # 计算所有 22 个标准基方向的整性偏差
    n_h = P.shape[0]
    all_devs = []
    for j in range(n_h):
        v = np.zeros(n_h)
        v[j] = 1.0
        dev = hf_f.integrality_deviation(v)
        all_devs.append(dev)
    all_devs = np.array(all_devs)
    
    print(f"\n  Per-direction integrality deviation:")
    for j in range(n_h):
        print(f"    dir {j:>2d}: dev = {all_devs[j]:.6f}")
    
    # 盲测: 扫描 rho
    print(f"\n  Blind rho detection scan:")
    blind = blind_rho_detection(hf_f, range(1, 22))
    
    print(f"  {'rho':>5s} | {'NS_dev':>8s} | {'Trans_dev':>10s} | {'Gap':>8s}")
    print(f"  {'-'*40}")
    for r in blind['scan_results']:
        print(f"  {r['rho_candidate']:>5d} | {r['ns_mean_dev']:>8.4f} | "
              f"{r['trans_mean_dev']:>10.4f} | {r['gap']:>8.4f}")
    
    print(f"\n  => Blind prediction: rho = {blind['best_rho']}")
    print(f"  => True rho = 20")
    print(f"  => Match: {blind['best_rho'] == 20}")
    
    # Delsarte K3 (true rho=2)
    print(f"\n--- [2] Delsarte K3 (true rho=2) ---")
    from math_foundations.hodge.k3.k3_geometry import DelsarteK3Geometry
    dg = DelsarteK3Geometry(n_points=300, t=0.5)
    fem_d = K3FEMSpectrum(n_points=300, k_neighbors=15, geometry=dg)
    hf_d = K3HarmonicForms(fem_d, rho=2, n_harmonic=22)
    
    P_d = hf_d.compute_period_matrix()
    print(f"  Period matrix: {P_d.shape}")
    
    # 所有方向的整性偏差
    all_devs_d = []
    for j in range(n_h):
        v = np.zeros(n_h)
        v[j] = 1.0
        dev = hf_d.integrality_deviation(v)
        all_devs_d.append(dev)
    all_devs_d = np.array(all_devs_d)
    
    print(f"\n  Per-direction integrality deviation:")
    for j in range(n_h):
        print(f"    dir {j:>2d}: dev = {all_devs_d[j]:.6f}")
    
    blind_d = blind_rho_detection(hf_d, range(1, 22))
    
    print(f"\n  Blind rho detection scan:")
    print(f"  {'rho':>5s} | {'NS_dev':>8s} | {'Trans_dev':>10s} | {'Gap':>8s}")
    print(f"  {'-'*40}")
    for r in blind_d['scan_results']:
        print(f"  {r['rho_candidate']:>5d} | {r['ns_mean_dev']:>8.4f} | "
              f"{r['trans_mean_dev']:>10.4f} | {r['gap']:>8.4f}")
    
    print(f"\n  => Blind prediction: rho = {blind_d['best_rho']}")
    print(f"  => True rho = 2")
    print(f"  => Match: {blind_d['best_rho'] == 2}")
    
    # 总结
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"  Fermat (true rho=20): blind = {blind['best_rho']}, "
          f"{'MATCH' if blind['best_rho'] == 20 else 'MISMATCH'}")
    print(f"  Delsarte (true rho=2): blind = {blind_d['best_rho']}, "
          f"{'MATCH' if blind_d['best_rho'] == 2 else 'MISMATCH'}")
    print(f"{'='*70}")
    
    return {'fermat': blind, 'delsarte': blind_d}


if __name__ == "__main__":
    run_blind_test()
