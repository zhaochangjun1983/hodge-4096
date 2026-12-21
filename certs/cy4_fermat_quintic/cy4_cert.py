# -*- coding: utf-8 -*-
"""
CY4 Fermat quintic fourfold — Phase 1 exact certificate.

Computes, in exact arithmetic (cyclotomic integers in Z[zeta_55]):
  - the 820 Gauss-sum tuples (a in {1..4}^6, sum(a) == 0 mod 5)
  - S_anz = sum_T prod_j g(a_j)          -> expected integer 229295 (p=11)
  - trace(H^4_prim) = S_anz / p          -> expected 20845
  - affine point count N_aff = p^5 + (p-1)/p * S_anz -> expected 369501
  - Tate tuples (alpha = p^2) count      -> expected 400
  - Galois orbits of Tate tuples         -> expected 100 orbits of size 4
  - power sums sum(alpha^k), k=1..3      -> must be integers (trace consistency)
  - Jacobian-ring graded dimensions      -> dim R_4=120, R_9=580, R_14=120, sum=4096
  - b4 = 821, h^{2,2} = 581, chi = 825

All checks are exact integers / exact cyclotomic vectors; no floating point.
Output: cy4_cert.json (+ sha256), cy4_cert.md summary.
"""
import json
import hashlib
from itertools import product

P = 11
DEG = 5  # Fermat degree


# ---------- cyclotomic polynomial Phi_55 and ring Z[zeta_55] ----------

def poly_mul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] += x * y
    return r


def poly_div_monic(num, den):
    """Exact division by a monic polynomial; returns quotient."""
    num = num[:]
    dn = len(den) - 1
    q = [0] * (len(num) - dn)
    for i in range(len(num) - 1, dn - 1, -1):
        c = num[i]
        if c:
            q[i - dn] = c
            for j in range(dn + 1):
                num[i - dn + j] -= c * den[j]
    assert all(x == 0 for x in num[:dn]), "non-exact division"
    return q


_cyclo_cache = {}


def cyclo(n):
    if n in _cyclo_cache:
        return _cyclo_cache[n]
    num = [-1] + [0] * (n - 1) + [1]  # x^n - 1
    for d in range(1, n):
        if n % d == 0:
            num = poly_div_monic(num, cyclo(d))
    _cyclo_cache[n] = num
    return num


PHI = cyclo(55)          # degree 40
D = len(PHI) - 1


def reduce_poly(c):
    c = c[:]
    for i in range(len(c) - 1, D - 1, -1):
        coef = c[i]
        if coef:
            for j in range(D + 1):
                c[i - D + j] -= coef * PHI[j]
    return c[:D]


def mul(a, b):
    return reduce_poly(poly_mul(a, b))


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def scale(k, a):
    return [k * x for x in a]


def one():
    v = [0] * D
    v[0] = 1
    return v


def monomial(e):
    v = [0] * D
    v[e % 55] = 1
    return v


def is_scalar(a, value=None):
    if any(a[i] != 0 for i in range(1, len(a))):
        return False
    return value is None or a[0] == value


# ---------- Gauss sums over F_11 with order-5 character ----------

def primitive_root(p):
    for g in range(2, p):
        seen = set()
        x = 1
        for _ in range(p - 1):
            x = (x * g) % p
            seen.add(x)
        if len(seen) == p - 1:
            return g
    raise ValueError("no primitive root")


G0 = primitive_root(P)
IND = {1: 0}
x = 1
for k in range(1, P - 1):
    x = (x * G0) % P
    IND[x] = k

# g(a) = sum_{x in F_p^*} zeta_5^{a*ind(x)} * zeta_p^x
# zeta_5 = zeta_55^11, zeta_p = zeta_55^5
G = {}
for a in range(1, 5):
    acc = [0] * 55
    for x in range(1, P):
        e = (11 * a * IND[x] + 5 * x) % 55
        acc[e] += 1
    G[a] = reduce_poly(acc)


def prod_gauss(t):
    r = one()
    for a in t:
        r = mul(r, G[a])
    return r


def div_exact(v, k):
    assert all(c % k == 0 for c in v), "not divisible"
    return [c // k for c in v]


def main():
    tuples = [t for t in product(range(1, 5), repeat=6) if sum(t) % 5 == 0]
    results = {"p": P, "n_tuples": len(tuples), "checks": {}}
    checks = results["checks"]

    # S_anz and trace
    total = [0] * D
    tate = []
    for t in tuples:
        pr = prod_gauss(t)
        total = add(total, pr)
        alpha = div_exact(pr, P)
        if is_scalar(alpha, P * P):
            tate.append((t, alpha))
    S = total[0] if is_scalar(total) else None
    checks["S_anz_is_integer"] = is_scalar(total)
    checks["S_anz"] = S
    checks["S_anz_expected"] = (S == 229295)
    checks["trace"] = (S // P) if (S is not None and S % P == 0) else None

    # affine point count (exact integers)
    if S is not None:
        N_aff = P ** 5 + (P - 1) * S // P
        checks["N_aff"] = N_aff
        checks["N_aff_expected"] = (N_aff == 369501)
        checks["N_aff_formula_integral"] = ((P - 1) * S) % P == 0

    # Tate tuples + orbits under (Z/5)^*
    checks["tate_count"] = len(tate)
    checks["tate_count_expected"] = (len(tate) == 400)
    orbits = set()
    for t, _ in tate:
        orb = set()
        for u in range(1, 5):
            orb.add(tuple((u * a) % 5 for a in t))
        orbits.add(frozenset(orb))
    checks["galois_orbits"] = len(orbits)
    checks["galois_orbits_expected"] = (len(orbits) == 100)
    checks["orbit_sizes"] = sorted({len(o) for o in orbits})

    # power sums: trace consistency (sum alpha^k must be integer)
    powers = {}
    for k in (1, 2, 3):
        s = [0] * D
        for _, alpha in tate:
            s = add(s, power(alpha, k))
        powers[k] = s[0] if is_scalar(s) else None
        checks[f"power_sum_{k}_integer"] = is_scalar(s)
    results["power_sums_tate_only"] = powers

    # all 820 alpha^k (includes non-Tate; still must be integer trace)
    powers_all = {}
    for k in (1, 2):
        s = [0] * D
        for t in tuples:
            pr = div_exact(prod_gauss(t), P)
            s = add(s, power(pr, k))
        powers_all[k] = s[0] if is_scalar(s) else None
        checks[f"power_sum_all_{k}_integer"] = is_scalar(s)
    results["power_sums_all"] = powers_all

    # Jacobian ring dimensions: coeffs of (1+x+x^2+x^3)^6
    poly = [1]
    for _ in range(6):
        poly = poly_mul(poly, [1, 1, 1, 1])
    dims = poly
    results["jacobian_dims"] = {str(k): v for k, v in enumerate(dims)}
    checks["dim_R4"] = dims[4] if len(dims) > 4 else None
    checks["dim_R9"] = dims[9] if len(dims) > 9 else None
    checks["dim_R14"] = dims[14] if len(dims) > 14 else None
    checks["sum_dims"] = sum(dims)
    checks["jacobian_expected"] = (dims[4] == 120 and dims[9] == 580 and
                                   dims[14] == 120 and sum(dims) == 4096)
    results["b4_prim"] = dims[4] + dims[9] + dims[14]
    results["b4"] = results["b4_prim"] + 1
    results["h22"] = dims[9] + 1

    # Chern-number cross-check: chi = 5 * [h^4] (1+h)^6/(1+5h)
    c = [0] * 5
    c[0] = 1
    for n in range(1, 5):
        binom = [1, 6, 15, 20, 15, 6, 1][n]
        c[n] = binom - 5 * c[n - 1]
    chi = 5 * c[4]
    results["chern_h4_coeff"] = c[4]
    results["chi"] = chi
    checks["chi_expected"] = (chi == 825)
    checks["b4_expected"] = (results["b4"] == 821)
    checks["h22_expected"] = (results["h22"] == 581)

    # overall verdict
    key_checks = [k for k in checks if k.endswith("_expected")]
    results["all_checks_pass"] = all(checks[k] for k in key_checks)
    results["n_checks"] = len(key_checks)
    results["n_pass"] = sum(1 for k in key_checks if checks[k])

    # deterministic hash
    blob = json.dumps(results, sort_keys=True, ensure_ascii=False, indent=2)
    results["sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()

    with open("cy4_cert.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: checks[k] for k in key_checks}, ensure_ascii=False, indent=2))
    print("all_checks_pass =", results["all_checks_pass"],
          f"({results['n_pass']}/{results['n_checks']})")
    print("sha256 =", results["sha256"])


def power(v, k):
    r = one()
    for _ in range(k):
        r = mul(r, v)
    return r


if __name__ == "__main__":
    main()
