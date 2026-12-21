# -*- coding: utf-8 -*-
"""
M8 补充: 参数化 K3 族 rho 扫描.

对三个预定义参数化族扫描形变参数 t,
寻找中间 Picard 数 (rho=4/8/12/16) 的特殊参数值.

用法:
    python k3_rho_scan.py [--family A|B|C|all] [--n-points 200]
"""

import sys
import os
import time
import numpy as np
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from math_foundations.hodge.k3.k3_geometry import (
    make_family_a, make_family_b, make_family_c,
    FermatK3Geometry, DelsarteK3Geometry
)
from math_foundations.hodge.k3.k3_fem import K3FEMSpectrum
from math_foundations.hodge.k3.k3_harmonic_forms import K3HarmonicForms
from math_foundations.hodge.k3.k3_dec import K3DEC
from math_foundations.hodge.k3.k3_hodge_integrality import K3HodgeIntegrality


def run_blind_rho(geom, n_points=200, k_neighbors=15):
    """
    对给定几何体运行完整 DEC + 盲测流水线.

    Returns:
        dict: {rho_predicted, sorted_devs, ns_dev, random_dev, cohens_d}
    """
    fem = K3FEMSpectrum(n_points=n_points, k_neighbors=k_neighbors,
                        geometry=geom)
    hf = K3HarmonicForms(fem, rho=20, n_harmonic=22)
    triangles = hf.find_triangles()
    dec = K3DEC(fem, n_harmonic=22)
    dec.build_simplicial_complex(external_triangles=triangles)
    integrality = K3HodgeIntegrality(fem, dec, hf)

    # 整性排序
    sorted_dirs, sorted_devs = integrality.compute_integrality_sorted_basis()

    # 盲测
    blind = integrality.rho_blind_test()
    rho_pred = blind['predicted_rho_adaptive']

    # 整性检验 (假设 rho=rho_pred)
    test = integrality.hodge_integrality_test(rho=max(1, rho_pred))

    return {
        'rho_predicted': rho_pred,
        'sorted_devs': sorted_devs,
        'dev_min': float(sorted_devs[0]),
        'dev_max': float(sorted_devs[-1]),
        'ns_dev': test['ns_mean_deviation'],
        'random_dev': test['random_mean_deviation'],
        'cohens_d': test['cohens_d'],
        'gap1': float(np.diff(sorted_devs)[1]) if len(sorted_devs) > 2 else 0.0,
    }


def scan_family(family_name, t_values, n_points=200):
    """
    扫描单个参数化族.

    Args:
        family_name: 'A', 'B', 'C'
        t_values: 参数值列表
        n_points: 点云规模

    Returns:
        list of (t, result_dict)
    """
    factories = {
        'A': lambda t: make_family_a(t, n_points=n_points),
        'B': lambda t: make_family_b(t, s=t*0.3, n_points=n_points),
        'C': lambda t: make_family_c(t, n_points=n_points),
    }
    factory = factories[family_name]
    results = []

    for t in t_values:
        t0 = time.time()
        geom = factory(t)
        if geom.n_points < n_points * 0.5:
            print(f"  t={t:.3f}: SKIP (only {geom.n_points} points)")
            continue

        try:
            result = run_blind_rho(geom, n_points=n_points)
        except Exception as e:
            print(f"  t={t:.3f}: ERROR ({e})")
            continue

        elapsed = time.time() - t0
        result['time'] = elapsed
        results.append((t, result))

        devs_str = (f"[{result['dev_min']:.4f}, "
                    f"{', '.join(f'{d:.4f}' for d in result['sorted_devs'][1:5])}, "
                    f"... {result['dev_max']:.4f}]")
        print(f"  t={t:.3f}: rho={result['rho_predicted']:>2d}, "
              f"dev={devs_str}, "
              f"gap1={result['gap1']:.4f}, "
              f"d={result['cohens_d']:.1f}, "
              f"({elapsed:.1f}s)")

    return results


def main():
    parser = argparse.ArgumentParser(description='K3 rho scan')
    parser.add_argument('--family', default='all', choices=['A', 'B', 'C', 'all'])
    parser.add_argument('--n-points', type=int, default=200)
    args = parser.parse_args()

    n_points = args.n_points
    print("=" * 70)
    print(f"M8 rho Scan: Parameterized K3 Families (n_points={n_points})")
    print("=" * 70)

    # 粗扫描: t in [0, 0.1, 0.2, ..., 2.0]
    t_coarse = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    # 特殊值
    t_special = [1.0/3, 0.5, 1.0, np.sqrt(2), 2.0]

    families = ['A', 'B', 'C'] if args.family == 'all' else [args.family]

    all_results = {}

    for fam in families:
        print(f"\n{'='*50}")
        print(f"  Family {fam}: Coarse Scan")
        print(f"{'='*50}")

        # 合并粗扫描 + 特殊值 (去重)
        t_all = sorted(set(t_coarse + t_special))
        results = scan_family(fam, t_all, n_points=n_points)
        all_results[fam] = results

        # 统计 rho 分布
        rho_counts = {}
        for t, r in results:
            rho = r['rho_predicted']
            rho_counts[rho] = rho_counts.get(rho, 0) + 1

        print(f"\n  Family {fam} rho distribution:")
        for rho in sorted(rho_counts.keys()):
            print(f"    rho={rho}: {rho_counts[rho]} samples")

    # ============ 汇总 ============
    print(f"\n{'='*70}")
    print("Summary: All Families")
    print(f"{'='*70}")
    print(f"{'Family':<8} {'t':<10} {'rho':<6} {'dev_min':<10} "
          f"{'dev_max':<10} {'gap1':<8} {'Cohen d':<10}")
    print("-" * 70)

    for fam in families:
        for t, r in all_results.get(fam, []):
            print(f"{fam:<8} {t:<10.3f} {r['rho_predicted']:<6} "
                  f"{r['dev_min']:<10.4f} {r['dev_max']:<10.4f} "
                  f"{r['gap1']:<8.4f} {r['cohens_d']:<10.1f}")

    # 找中间 rho 值
    intermediate = {}
    for fam in families:
        for t, r in all_results.get(fam, []):
            rho = r['rho_predicted']
            if 2 < rho < 20:
                if rho not in intermediate:
                    intermediate[rho] = []
                intermediate[rho].append((fam, t, r))

    if intermediate:
        print(f"\nIntermediate rho values found:")
        for rho in sorted(intermediate.keys()):
            entries = intermediate[rho]
            print(f"  rho={rho}: {len(entries)} candidates")
            for fam, t, r in entries:
                print(f"    Family {fam}, t={t:.3f}")
    else:
        print("\nNo intermediate rho values found in coarse scan.")
        print("Fallback: verify prediction consistency across n_points.")

    print("\n" + "=" * 70)
    return all_results


if __name__ == "__main__":
    main()
