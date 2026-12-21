# -*- coding: utf-8 -*-
"""
Prime log-circle counterexample — Phase 0/1 evidence.

Tests the docx claim: "the normalized prime counting measure on
theta_p = log p mod 2*pi converges to the uniform Lebesgue measure"
(Proposition 3.1 of 质数的几何拓扑刚性与黎曼猜想的证明.docx).

Exact integer counts + Fourier coefficient + the correct limit density.

Output: prime_log_check.json (+ sha256), prime_log_check.md summary.
"""
import json
import math
import hashlib
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6
ARC_FRACTION = 0.1          # arc = 10% of the circle = width 0.6283 rad
TWO_PI = 2.0 * math.pi


def sieve(n):
    s = bytearray([1]) * (n + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = b"\x00" * len(s[i * i::i])
    return [i for i in range(2, n + 1) if s[i]]


def frac(x):
    return x - math.floor(x)


def main():
    primes = sieve(N)
    piN = len(primes)
    U = math.log(N)

    # 1) arc fraction [0, 0.1) of the circle:  frac(log p / 2pi) < 0.1
    in_arc = [p for p in primes if frac(math.log(p) / TWO_PI) < ARC_FRACTION]
    ratio = len(in_arc) / piN

    # 2) first Fourier coefficient c_1 = (1/pi(N)) sum p^{i}
    re = sum(math.cos(math.log(p)) for p in primes)
    im = sum(math.sin(math.log(p)) for p in primes)
    c1 = complex(re, im) / piN

    # 3) finite-U prediction: d pi ~ dx/log x, u=log x -> density e^u du / u
    #    (normalized by integral_0^U e^u/u du); trapezoid on a fine grid
    steps = 200000
    du = U / steps
    mass_tot = 0.0
    mass_arc = 0.0
    c1_pred = 0j
    for i in range(steps):
        u = (i + 0.5) * du
        w = math.exp(u) / max(u, 1e-12)
        mass_tot += w
        if frac(u / TWO_PI) < ARC_FRACTION:
            mass_arc += w
        c1_pred += w * complex(math.cos(u), math.sin(u))
    pred_mass = mass_arc / mass_tot
    pred_c1 = c1_pred / mass_tot

    # 4) per-k counts inside the arc (shows the e^u weighting)
    by_k = {}
    for p in in_arc:
        kk = int(math.log(p) // TWO_PI)
        by_k[kk] = by_k.get(kk, 0) + 1

    res = {
        "N": N,
        "pi_N": piN,
        "arc_fraction": ARC_FRACTION,
        "arc_width_rad": TWO_PI * ARC_FRACTION,
        "arc_count": len(in_arc),
        "arc_ratio": round(ratio, 6),
        "uniform_ratio": ARC_FRACTION,
        "ratio_vs_uniform": round(ratio / ARC_FRACTION, 4),
        "arc_by_k": {str(k): v for k, v in sorted(by_k.items())},
        "fourier_c1_magnitude": round(abs(c1), 6),
        "fourier_c1_real": round(c1.real, 6),
        "fourier_c1_imag": round(c1.imag, 6),
        "predicted_arc_mass_density_eu": round(pred_mass, 6),
        "predicted_c1_magnitude": round(abs(pred_c1), 6),
        "c1_expected_if_uniform": 0.0,
        "verdict": "NON-UNIFORM" if abs(c1) > 0.1 or abs(ratio - ARC_FRACTION) > 0.02 else "uniform-consistent",
        "ratio_below_uniform": ratio < ARC_FRACTION,
        "note": "theta_p = log p mod 2pi; finite-U density ~ e^u/u; the circle measure "
                "does not converge to Lebesgue (the arc ratio oscillates with U mod 2pi).",
    }
    blob = json.dumps(res, sort_keys=True, ensure_ascii=False, indent=2)
    res["sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    out_name = "prime_log_check.json" if N == 10 ** 6 else f"prime_log_check_{N}.json"
    with open(out_name, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    for k in ("pi_N", "arc_count", "arc_ratio", "uniform_ratio",
              "fourier_c1_magnitude", "predicted_arc_mass_density_eu",
              "predicted_c1_magnitude", "verdict"):
        print(f"{k}: {res[k]}")
    print("sha256 =", res["sha256"])


if __name__ == "__main__":
    main()

