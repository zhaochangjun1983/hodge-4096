# -*- coding: utf-8 -*-
"""P1c: 鲁棒性测试 — 参数变化下整性检验的稳定性."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
import numpy as np
from math_foundations.hodge.k3.k3_fem import K3FEMSpectrum
from math_foundations.hodge.k3.k3_harmonic_forms import K3HarmonicForms

print("=" * 70)
print("P1c: Robustness Test — Parameter Stability")
print("=" * 70)

configs = [
    (200, 10, "low density, small k"),
    (300, 15, "baseline"),
    (400, 20, "higher density, larger k"),
    (300, 10, "baseline density, small k"),
    (200, 20, "low density, large k"),
]

print(f"\n{'Config':>35s} | {'p-val':>6s} | {'d':>6s} | {'NS_dev':>7s} | {'Rnd_dev':>7s} | {'Sig':>3s}")
print("-" * 80)

for n_pts, k_nn, label in configs:
    try:
        fem = K3FEMSpectrum(n_points=n_pts, k_neighbors=k_nn)
        hf = K3HarmonicForms(fem, rho=20, n_harmonic=22)
        result = hf.integrality_test(n_random=100)
        sig = "YES" if result['reject_null'] else "no"
        print(f"{label:>35s} | {result['p_value']:>6.4f} | {result['cohens_d']:>+6.2f} | "
              f"{result['ns_mean']:>7.4f} | {result['random_mean']:>7.4f} | {sig:>3s}")
    except Exception as e:
        print(f"{label:>35s} | ERROR: {e}")

print("\n" + "=" * 70)
print("Robustness test completed")
print("=" * 70)
