# -*- coding: utf-8 -*-
"""
Delsarte K3 (rho=2) 整性检验交叉验证
=====================================

核心预测:
    Delsarte K3 的 Picard 数 rho=2,
    因此整性检验中应当恰好有 2 个方向的整性偏差显著偏低,
    其余 18 个方向应与随机水平无差异.
    
    如果预测命中, 就彻底排除了 "Fermat 高对称性巧合" 的可能.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import numpy as np
from math_foundations.hodge.k3.k3_geometry import FermatK3Geometry, DelsarteK3Geometry
from math_foundations.hodge.k3.k3_fem import K3FEMSpectrum
from math_foundations.hodge.k3.k3_harmonic_forms import K3HarmonicForms


def run_delsarte_cross_validation():
    """Delsarte K3 整性检验交叉验证."""
    print("=" * 70)
    print("P0: Delsarte K3 (rho=2) Integrality Cross-Validation")
    print("=" * 70)
    
    # ============================================================
    # 1. Fermat K3 (rho=20) 基准
    # ============================================================
    print("\n--- [1] Fermat K3 (rho=20) Baseline ---")
    fem_f = K3FEMSpectrum(n_points=300, k_neighbors=15)
    hf_f = K3HarmonicForms(fem_f, rho=20, n_harmonic=22)
    result_f = hf_f.integrality_test(n_random=200)
    
    print(f"  NS mean dev: {result_f['ns_mean']:.4f}")
    print(f"  Random mean dev: {result_f['random_mean']:.4f}")
    print(f"  p-value: {result_f['p_value']:.4f}, Cohen's d: {result_f['cohens_d']:.2f}")
    print(f"  => {result_f['conclusion']}")
    
    # ============================================================
    # 2. Delsarte K3 (rho=2) 交叉验证
    # ============================================================
    print("\n--- [2] Delsarte K3 (rho=2) Cross-Validation ---")
    dg = DelsarteK3Geometry(n_points=300, t=0.5)
    print(f"  Delsarte point cloud: {dg.n_points} points")
    
    fem_d = K3FEMSpectrum(n_points=300, k_neighbors=15, geometry=dg)
    print(f"  FEM: n_max={fem_d.n_max}")
    print(f"  First 5 evals: {[round(e, 6) for e in fem_d.evals[:5]]}")
    if fem_d.n_max > 22:
        print(f"  Spectral gap at 22: {fem_d.evals[22]:.6f}")
    print(f"  Fermat vs Delsarte spectra differ: "
          f"{not np.allclose(fem_f.evals[:22], fem_d.evals[:22])}")
    
    hf_d = K3HarmonicForms(fem_d, rho=2, n_harmonic=22)
    result_d = hf_d.integrality_test(n_random=200)
    
    print(f"\n  NS directions: {result_d['n_ns_directions']}")
    print(f"  NS mean dev: {result_d['ns_mean']:.4f}")
    print(f"  NS median dev: {result_d['ns_median']:.4f}")
    print(f"  Random mean dev: {result_d['random_mean']:.4f}")
    print(f"  Random median dev: {result_d['random_median']:.4f}")
    print(f"  p-value: {result_d['p_value']:.4f}")
    print(f"  Cohen's d: {result_d['cohens_d']:.2f}")
    print(f"  => {result_d['conclusion']}")
    
    # ============================================================
    # 3. 关键预测: 逐方向分析
    # ============================================================
    print("\n--- [3] Per-Direction Analysis (Key Prediction) ---")
    print("  Prediction: exactly rho=2 NS directions should have")
    print("  significantly lower integrality deviation than random.")
    print()
    
    ns_devs = result_d['ns_deviations']
    rnd_mean = result_d['random_mean']
    rnd_std = result_d['random_std']
    
    # 分析每个 NS 方向
    for i, d in enumerate(ns_devs):
        z_score = (d - rnd_mean) / rnd_std if rnd_std > 1e-10 else 0
        if i < 2:
            tag = "NS basis (rho=2)"
        elif i == 2:
            tag = "positive combo"
        else:
            tag = f"dir {i} (should be random-level)"
        
        below_random = "BELOW" if d < rnd_mean - rnd_std else "AT" if d < rnd_mean + rnd_std else "ABOVE"
        print(f"  dir {i:>2d}: dev={d:.4f}, z={z_score:+.2f} [{below_random}] {tag}")
    
    # 核心判定: 前 2 个方向 vs 其余
    first_2_mean = float(np.mean(ns_devs[:2]))
    rest_mean = float(np.mean(ns_devs[2:]))
    
    print(f"\n  Summary:")
    print(f"    First 2 NS dirs mean dev: {first_2_mean:.4f}")
    print(f"    Remaining dirs mean dev:  {rest_mean:.4f}")
    print(f"    Random baseline:          {rnd_mean:.4f} +/- {rnd_std:.4f}")
    
    if first_2_mean < rnd_mean - rnd_std:
        print(f"    => PREDICTION HIT: first 2 NS dirs are more integral than random!")
    else:
        print(f"    => PREDICTION MISS: first 2 NS dirs not significantly more integral")
    
    # ============================================================
    # 4. Fermat vs Delsarte 对比
    # ============================================================
    print(f"\n--- [4] Fermat vs Delsarte Comparison ---")
    print(f"  Fermat (rho=20):")
    print(f"    NS dev = {result_f['ns_mean']:.4f}, "
          f"Random dev = {result_f['random_mean']:.4f}, "
          f"p = {result_f['p_value']:.4f}, d = {result_f['cohens_d']:.2f}")
    print(f"  Delsarte (rho=2):")
    print(f"    NS dev = {result_d['ns_mean']:.4f}, "
          f"Random dev = {result_d['random_mean']:.4f}, "
          f"p = {result_d['p_value']:.4f}, d = {result_d['cohens_d']:.2f}")
    
    both_significant = result_f['reject_null'] and result_d['reject_null']
    print(f"\n  Both significant: {both_significant}")
    if both_significant:
        print(f"  => Integrality signal is NOT Fermat-specific!")
        print(f"  => Signal persists across different complex structures!")
    
    print("\n" + "=" * 70)
    print("Cross-validation completed")
    print("=" * 70)
    
    return {'fermat': result_f, 'delsarte': result_d}


if __name__ == "__main__":
    run_delsarte_cross_validation()
