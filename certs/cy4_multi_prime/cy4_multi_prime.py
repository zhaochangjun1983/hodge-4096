# -*- coding: utf-8 -*-
"""
CY4 Fermat quintic fourfold — multi-prime certificate (Phase 1.2/1.3).

For each p in the 22 primes (p ≡ 1 mod 5, 11..491), compute:
  - 820 Gauss sums g(a), alpha_T = prod_j g(a_j) / p
  - Tate tuples: |alpha - p^2| <= 1e-6 p^2   (expected 400)
  - Weil bound: | |alpha| - p^2 | <= 1e-6 p^2
  - trace = sum alpha (must be real, integral); N_aff = p^5 + (p-1)*trace
  - sum alpha^2 (must be integral; p=11 cross-check 6,061,495)
  - combinatorial Shioda set B: tuples with sum((t*a_j) mod 5) == 15 for t=1..4
    (exact integer count; expected 400, independent of p)

Note on precision: this certificate uses double-precision complex arithmetic with
a 1e-6 relative threshold; the p=11 exact (cyclotomic) certificate is separate.
Output: cy4_multi_prime.json (+ sha256), cy4_multi_prime.md summary.
"""
import json
import math
import hashlib
from itertools import product

def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


PRIMES = [p for p in range(11, 5001) if p % 5 == 1 and is_prime(p)]
TOL = 1e-6


def primitive_root(p):
    for g in range(2, p):
        x, seen = 1, set()
        for _ in range(p - 1):
            x = x * g % p
            seen.add(x)
        if len(seen) == p - 1:
            return g
    raise ValueError("no primitive root")


def gauss_sums(p):
    g0 = primitive_root(p)
    ind = {1: 0}
    x = 1
    for k in range(1, p - 1):
        x = x * g0 % p
        ind[x] = k
    g = {}
    for a in range(1, 5):
        s = 0j
        for x in range(1, p):
            ang = 2 * math.pi * (a * ind[x] / 5 + x / p)
            s += complex(math.cos(ang), math.sin(ang))
        g[a] = s
    return g


def shioda_B(tuples):
    """Combinatorial Hodge/Tate set: sum of least residues of t*a is 15."""
    cnt = 0
    for t in tuples:
        ok = True
        for u in range(1, 5):
            if sum((u * a) % 5 for a in t) != 15:
                ok = False
                break
        if ok:
            cnt += 1
    return cnt


def main():
    tuples = [t for t in product(range(1, 5), repeat=6) if sum(t) % 5 == 0]
    B = shioda_B(tuples)

    rows = []
    checks = []
    for p in PRIMES:
        g = gauss_sums(p)
        p2 = p * p
        tate = 0
        weil_bad = 0
        alphas = []
        abs2 = 0.0
        for t in tuples:
            z = 1 + 0j
            for a in t:
                z *= g[a]
            alpha = z / p
            alphas.append(alpha)
            abs2 += alpha.real ** 2 + alpha.imag ** 2
            if abs(alpha - p2) <= TOL * p2:
                tate += 1
            if abs(abs(alpha) - p2) > TOL * p2:
                weil_bad += 1
        trace = complex(math.fsum(a.real for a in alphas),
                        math.fsum(a.imag for a in alphas))
        sumsq = complex(
            math.fsum(a.real * a.real - a.imag * a.imag for a in alphas),
            math.fsum(2.0 * a.real * a.imag for a in alphas),
        )
        tol = 1e-11 * abs2 + 1e-6
        trace_int = round(trace.real)
        sumsq_int = round(sumsq.real)
        row = {
            "p": p,
            "tate": tate,
            "tate_ok": tate == 400,
            "weil_bad": weil_bad,
            "trace_real": round(trace.real, 6),
            "trace_imag": round(trace.imag, 9),
            "trace_integer": trace_int,
            "trace_ok": abs(trace.imag) < tol and abs(trace.real - trace_int) < tol,
            "sumsq_real": round(sumsq.real, 6),
            "sumsq_imag": round(sumsq.imag, 9),
            "sumsq_integer": sumsq_int,
            "sumsq_ok": abs(sumsq.imag) < tol and abs(sumsq.real - sumsq_int) < tol,
            "N_aff": p ** 5 + (p - 1) * trace_int,
        }
        rows.append(row)
        checks.append(row["tate_ok"] and row["weil_bad"] == 0 and
                      row["trace_ok"] and row["sumsq_ok"])

    p11 = next(r for r in rows if r["p"] == 11)
    res = {
        "primes": PRIMES,
        "n_tuples": len(tuples),
        "shioda_B_count": B,
        "shioda_B_ok": B == 400,
        "tate_all_400": all(r["tate"] == 400 for r in rows),
        "weil_all_ok": all(r["weil_bad"] == 0 for r in rows),
        "trace_all_integral": all(r["trace_ok"] for r in rows),
        "sumsq_all_integral": all(r["sumsq_ok"] for r in rows),
        "p11_trace": p11["trace_integer"],
        "p11_trace_expected_20845": p11["trace_integer"] == 20845,
        "p11_sumsq": p11["sumsq_integer"],
        "p11_sumsq_expected_6061495": p11["sumsq_integer"] == 6061495,
        "all_checks_pass": bool(B == 400 and all(checks) and
                                p11["trace_integer"] == 20845 and
                                p11["sumsq_integer"] == 6061495),
        "n_checks": len(rows) + 3,
        "n_pass": sum(checks) + int(B == 400) + int(p11["trace_integer"] == 20845) +
                  int(p11["sumsq_integer"] == 6061495),
        "rows": rows,
        "note": "Double-precision certificate (TOL=1e-6 relative); "
                "p=11 exact certificate is in certs/cy4_fermat_quintic/.",
    }
    blob = json.dumps(res, sort_keys=True, ensure_ascii=False, indent=2)
    res["sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    with open("cy4_multi_prime.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"shioda_B = {B} (ok={B == 400})")
    print(f"{'p':>4} {'Tate':>5} {'WeilBad':>7} {'trace':>10} {'sumsq':>14} {'ok':>4}")
    for r in rows:
        print(f"{r['p']:>4} {r['tate']:>5} {r['weil_bad']:>7} "
              f"{r['trace_integer']:>10} {r['sumsq_integer']:>14} {str(r['trace_ok'] and r['sumsq_ok']):>4}")
    print("all_checks_pass =", res["all_checks_pass"],
          f"({res['n_pass']}/{res['n_checks']})")
    print("sha256 =", res["sha256"])


if __name__ == "__main__":
    main()


