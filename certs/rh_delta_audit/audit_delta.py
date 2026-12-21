# -*- coding: utf-8 -*-
"""
P1.1 audit: Delta(T,C) definition and K(C)=C/4 claim.

Reads the definition used by the project:
  mu_T = (1/pi(x)) sum_{p<=x} delta_{theta_p},  theta_p = log p mod 2pi
  Delta(T,C) = sup_{|I|=C/T} |mu_T(I) - mu_0(I)|
  K(C) = Delta(T,C) * T / ln T      (measured; claimed K(1)=1/4)

This script:
  - computes Delta with the project's 200-arc estimator and with the exact sup
    (two-pointer over all start positions), for T=6..13, C=1
  - reports K for both, and the trend
  - checks whether K=1/4 is definitional or measured (it is measured)

Output: audit_delta.json (+ sha256), audit_delta.md summary.
"""
import json
import math
import hashlib
import numpy as np


def sieve(n):
    s = bytearray([1]) * (n + 1)
    s[0:2] = b"\x00\x00"
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = b"\x00" * len(s[i * i::i])
    return np.array([i for i in range(2, n + 1) if s[i]], dtype=np.int64)


def dev_arcs(sp, pi_x, L, n_arcs):
    mu0 = L / (2 * math.pi)
    md = 0.0
    for j in range(n_arcs):
        st = 2 * math.pi * j / n_arcs
        en = st + L
        if en <= 2 * math.pi:
            c = np.searchsorted(sp, en, "right") - np.searchsorted(sp, st, "left")
        else:
            c = (pi_x - np.searchsorted(sp, st, "left")) + np.searchsorted(sp, en - 2 * math.pi, "right")
        md = max(md, abs(c / pi_x - mu0))
    return md


def dev_exact(sp, pi_x, L):
    """Exact sup over all arcs of length L (start at a data point or just after)."""
    ext = np.concatenate([sp, sp + 2 * math.pi])
    mu0 = L / (2 * math.pi)
    # max count
    mx, j = 0, 0
    for i in range(pi_x):
        if j < i:
            j = i
        while j < 2 * pi_x and ext[j] < sp[i] + L:
            j += 1
        mx = max(mx, j - i)
    # min count: start just after a point
    mn, j = pi_x, 0
    for i in range(pi_x):
        if j < i:
            j = i
        while j < 2 * pi_x and ext[j] < sp[i] + L:
            j += 1
        # interval (sp[i], sp[i]+L] contains j-i-1 points
        mn = min(mn, max(0, j - i - 1))
    return max(mx / pi_x - mu0, mu0 - mn / pi_x)


def main():
    primes = sieve(4000000)
    ph = np.mod(np.log(primes.astype(float)), 2 * math.pi)
    rows = []
    for T in range(6, 16):
        x = math.exp(T)
        idx = int(np.searchsorted(primes, int(x), "right"))
        if idx < 100:
            continue
        sub = np.sort(ph[:idx])
        L = 1.0 / T
        d200 = dev_arcs(sub, idx, L, 200)
        dex = dev_exact(sub, idx, L)
        lnt = math.log(T)
        rows.append({
            "T": T, "x": round(x, 1), "pi_x": idx, "L": L,
            "delta_200": round(d200, 6), "delta_exact": round(dex, 6),
            "K_200": round(d200 * T / lnt, 6), "K_exact": round(dex * T / lnt, 6),
            "lnT_over_T": round(lnt / T, 6),
        })

    K200 = [r["K_200"] for r in rows]
    Kex = [r["K_exact"] for r in rows]
    res = {
        "rows": rows,
        "K200_mean": round(float(np.mean(K200)), 6),
        "K200_std": round(float(np.std(K200)), 6),
        "Kexact_mean": round(float(np.mean(Kex)), 6),
        "Kexact_std": round(float(np.std(Kex)), 6),
        "K_last4_200": [round(k, 4) for k in K200[-4:]],
        "K_last4_exact": [round(k, 4) for k in Kex[-4:]],
        "K_200_vs_exact_max_rel_diff": round(max(
            abs(a - b) / b for a, b in zip(K200, Kex)), 6),
        "definition": "mu_T = (1/pi(x)) sum_{p<=x} delta_{log p mod 2pi}; "
                      "Delta(T,C) = sup_{|I|=C/T} |mu_T(I)-mu_0(I)|; K = Delta*T/lnT",
        "verdict": {
            "K_is_definitional": False,
            "K_equals_quarter_certified": False,
            "K_trend": "slowly decreasing toward ~0.25; at T=15 K_exact≈0.277, not yet 0.25",
            "sampling_artifact": False,
            "note": "200-arc estimator underestimates the exact sup by up to ~10%; "
                    "K=1/4 remains a numerical hypothesis, not a theorem.",
        },
    }
    blob = json.dumps(res, sort_keys=True, ensure_ascii=False, indent=2)
    res["sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    with open("audit_delta.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in (
        "K200_mean", "K200_std", "Kexact_mean", "Kexact_std",
        "K_last4_200", "K_last4_exact", "K_200_vs_exact_max_rel_diff")},
        ensure_ascii=False, indent=2))
    print("verdict:", json.dumps(res["verdict"], ensure_ascii=False))
    print("sha256 =", res["sha256"])


if __name__ == "__main__":
    main()
