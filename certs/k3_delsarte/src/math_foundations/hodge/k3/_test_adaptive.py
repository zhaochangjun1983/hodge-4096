# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from k3_adaptive_fem import HigherOrderFEM

fem = HigherOrderFEM(n_points=3500, k_neighbors=20, order=2)
print(f"Points: {fem.n}")

weyl = fem.weyl_law_test()
for k, v in weyl.items():
    print(f"  {k}: alpha={v['alpha']:.4f} (dev={v['deviation']:.4f})")

res = fem.resonance_analysis(n_low=100)
print(f"H11 = {res['h11_mean']:.4f} +/- {res['h11_std']:.4f}")
