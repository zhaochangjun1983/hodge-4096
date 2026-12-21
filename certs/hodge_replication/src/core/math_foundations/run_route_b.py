# -*- coding: utf-8 -*-
import sys, os, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import collect_all_primes

primes = collect_all_primes(10**7)
n_max = 10**7 + 1
Lambda_arr = np.zeros(n_max)
for p in primes:
    p_int = int(p)
    if p_int >= n_max: break
    ln_p = math.log(p_int)
    Lambda_arr[p_int] = ln_p
    pk = p_int * p_int
    while pk < n_max:
        Lambda_arr[pk] = ln_p
        pk_next = pk * p_int
        if pk_next >= n_max: break
        pk = pk_next
psi_cumsum = np.cumsum(Lambda_arr)

print("=== Route B: mu_hat(k, chi) for small q ===")
q_values = [3, 4, 5, 6, 7, 8]
for q in q_values:
    coprime = [a for a in range(1, q) if math.gcd(a, q) == 1]
    phi_q = len(coprime)
    g = None
    for gc in coprime[1:]:
        powers = set(); val = 1
        for _ in range(phi_q):
            powers.add(val); val = (val * gc) % q
        if len(powers) == phi_q:
            g = gc; break
    if g is None:
        print(f"q={q}: no generator, skip")
        continue
    log_table = {}; val = 1
    for kk in range(phi_q):
        log_table[val] = kk; val = (val * g) % q
    print(f"\nq={q}, phi={phi_q}, g={g}, coprime={coprime}")

    for j in range(1, phi_q):
        chi_vals = np.zeros(n_max, dtype=np.complex128)
        for n in range(1, n_max):
            if math.gcd(n, q) == 1:
                n_mod = n % q
                if n_mod in log_table:
                    kl = log_table[n_mod]
                    angle = 2*math.pi*j*kl/phi_q
                    chi_vals[n] = complex(math.cos(angle), math.sin(angle))

        print(f"\n  chi_{j} mod {q}:")
        print(f"  {'T':>5} {'sup k*|mu_chi|':>16} {'k*|mu|*T':>14}")
        print(f"  {'---':>5} {'---':>16} {'---':>14}")
        for T in [10.0, 12.0, 14.0, 16.0]:
            x = math.exp(T)
            ix = min(int(x), n_max-1)
            if ix < 1000: continue
            psi_x = psi_cumsum[ix-1]
            max_k = min(int(T), 20)
            n_vals = np.arange(1, ix+1, dtype=np.float64)
            ln_n = np.log(n_vals)
            L = Lambda_arr[:ix]
            chi_sub = chi_vals[:ix]
            kmu_max = 0.0
            for k in range(1, max_k+1):
                phases_k = k * ln_n
                weight = chi_sub * L
                S_k = np.sum(weight * np.exp(1j * phases_k))
                mu_hat = abs(S_k) / psi_x
                kmu = k * abs(mu_hat)
                kmu_max = max(kmu_max, kmu)
            print(f"  {T:>5.0f} {kmu_max:>16.6f} {kmu_max*T:>14.6f}")

print("\nDone.")
