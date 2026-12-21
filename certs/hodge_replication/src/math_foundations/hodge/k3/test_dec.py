# -*- coding: utf-8 -*-
"""DEC 框架测试脚本 - 使用外部 2-形式"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

import time
import numpy as np
from math_foundations.hodge.k3.k3_fem import K3FEMSpectrum
from math_foundations.hodge.k3.k3_geometry import FermatK3Geometry, DelsarteK3Geometry
from math_foundations.hodge.k3.k3_harmonic_forms import K3HarmonicForms
from math_foundations.hodge.k3.k3_dec import K3DEC

print("=" * 60)
print("DEC Framework Test (with external 2-forms)")
print("=" * 60)

# 1. 创建 FEM 谱
t0 = time.time()
fem = K3FEMSpectrum(n_points=200, k_neighbors=15)
print(f"\nFEM: {fem.geom.n_points} points, {time.time()-t0:.1f}s")

# 2. 构造 2-形式 (从 harmonic_forms)
t1 = time.time()
hf = K3HarmonicForms(fem, rho=20, n_harmonic=22)
form_values, form_indices = hf.construct_2forms()
print(f"2-forms: {form_values.shape} ({time.time()-t1:.1f}s)")

# 3. 创建 DEC 并构造单纯复形 (使用 harmonic_forms 的三角形)
t2 = time.time()
triangles = hf.find_triangles()
dec = K3DEC(fem, n_harmonic=22)
sc = dec.build_simplicial_complex(external_triangles=triangles)
print(f"\nSimplicial complex: V={sc['n_vertices']}, E={sc['n_edges']}, T={sc['n_triangles']} ({time.time()-t2:.1f}s)")

# 4. 外微分
d0 = dec.exterior_derivative_d0()
d1 = dec.exterior_derivative_d1()
print(f"d0: {d0.shape}, d1: {d1.shape}")

# 验证 d1 o d0 = 0
d1d0 = (d1 @ d0).toarray()
print(f"d1@d0 max: {np.max(np.abs(d1d0)):.6e} (should be ~0)")

# 5. Hodge 分解 (使用外部 2-形式)
t3 = time.time()
print(f"\n--- Hodge Decomposition ---")
result = dec.hodge_decomposition(form_values=form_values, form_indices=form_indices)
print(f"Done ({time.time()-t3:.1f}s)")
print(f"  n_harmonic: {result['n_harmonic_2forms']}")
print(f"  n_self_dual: {result['n_self_dual']} (expected 3)")
print(f"  n_anti_self_dual: {result['n_anti_self_dual']} (expected 19)")
star_evals = result['hodge_star_eigenvalues']
print(f"  Star eigenvalues: {[f'{x:.3f}' for x in star_evals]}")
print(f"  Summary: {result['summary']}")

# 6. 验证 *² = +1
star_mat = result['star_matrix']
star_sq = star_mat @ star_mat
identity_err = np.max(np.abs(star_sq - np.eye(star_sq.shape[0])))
print(f"\n  star^2 = I check: max error = {identity_err:.6e}")

print("\n" + "=" * 60)
print("DEC test completed")
print("=" * 60)
