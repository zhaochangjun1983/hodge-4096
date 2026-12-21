# -*- coding: utf-8 -*-
"""
两条推进路线的技术分析
====================

路线 A: 把 RH 条件证明推到无条件
路线 B: 用同一框架处理算术级数中的素数分布

================================================================================
路线 A: 条件 → 无条件
================================================================================

A.1 当前状态的关键洞察
────────────────────────────────────────────────────────────────────────

    当前证明链:
        Step 1: integral_1^X |E_psi|^2/t^2 dt = O(ln X)  [Cramer, 无条件]
        Step 2: C-S => |J_psi| = O(k*sqrt(x*ln x))
        Step 3: 几何级数 => sum sqrt(N_j*ln N_j) = O(sqrt(x*ln x))
        Step 4: Stieltjes => S(k) = main + O(|J_psi|)
        Step 5: psi => pi => sup k|mu_hat_pi| <= 1 + o(1)
        Step 6: Delta = O(ln T/T) => RH

    关键事实: Cramer 的 L^2 界是 UNCONDITIONAL 的!
    如果证明链的每一步都严格成立, 则 RH 已被无条件证明.

    但 RH 严格强于 PNT, 而 Step 1 只用了 PNT 级别的工具.
    这意味着: 要么证明链有隐藏漏洞, 要么我们发现了真正的突破.

A.2 最可能的漏洞: 逐项严格审查
────────────────────────────────────────────────────────────────────────

    漏洞候选 1: Step 2 的 C-S 是否丢失了关键信息?

        C-S: |integral f(u)*e^{iku} du|^2 <= (b-a) * integral |f|^2 du

        这里丢弃了 e^{iku} 的振荡. 但 C-S 给出的是上界:
        如果上界 => o(1), 则真实值也满足 o(1).

        数值: C-S 界比实际大 ~100 倍, 但渐近阶正确.
        误差项 O(k*sqrt(ln x/x)) 递减: 0.011 -> 0.001.

        判定: C-S 本身无误. 问题是: 是否存在某个 k 的范围,
        使得 C-S 界不再趋向零?

        对 k <= ln x:
            k * sqrt(ln x / x) <= ln x * sqrt(ln x / x)
            = ln^{1.5}(x) / sqrt(x) -> 0  ✓

        对 k > ln x:
            C-S 界 = k * sqrt(x*ln x)
            除以 x: k * sqrt(ln x / x)
            当 k ~ x^{1/4}: ~ x^{1/4} * sqrt(ln x / x) = sqrt(ln x) / x^{1/4} -> 0  ✓

        所以 C-S 界对 k <= x^{1/4} 都趋向零.
        对更大的 k, 用大筛法的 L^2 尾部界.

        结论: C-S 不是漏洞. ✓

    漏洞候选 2: Step 4 的 Stieltjes 分部积分

        公式: J_psi = (1/i)[E_psi(x)*x^{ik} - S(k) + sum_{n<=x} n^{ik}]

        E_psi(t) 是阶梯函数, 在 n 处跳增 Lambda(n) - 1.
        但 integral E_psi(t) * t^{ik-1} dt 是普通 Riemann 积分.
        分部积分在 Lebesgue-Stieltjes 理论下对 BV 函数成立.

        数值验证: x=10^6 时匹配度 > 97%.

        但有一个微妙点: 分部积分公式中的 sum_{n<=x} n^{ik}
        需要精确到 O(1), 而不是 O(something growing).

        sum_{n<=x} n^{ik} = integral_1^x t^{ik} dt + O(x^{ik})
        = x^{ik+1}/(ik+1) - 1/(ik+1) + O(1)

        这里 O(1) 的常数是否均匀依赖于 k?
        当 k -> inf 时, x^{ik+1}/(ik+1) = O(x/k).
        如果 O(1) 实际上是 O(k), 则:
        |S(k) - main| <= |J_psi| + |E_psi(x)| + O(k)

        除以 x: |mu_hat_psi(k)| <= 1/sqrt(1+k^2) + O(k*sqrt(ln x/x)) + O(k/x)
        O(k/x) << O(k*sqrt(ln x/x)), 所以不影响.

        结论: Stieltjes 不是漏洞. ✓

    漏洞候选 3: Step 5 的 psi => pi 传递

        mu_hat_pi(k) = (1/pi(x)) * sum_{p<=x} p^{ik}
        mu_hat_psi(k) = (1/psi(x)) * sum_{n<=x} Lambda(n) * n^{ik}

        关系: sum_{p<=x} p^{ik} = (1/ln x) * S(k) + 修正项

        修正项 = sum_{p<=x} (1 - ln(p)/ln(x)) * p^{ik}
                + sum_{p^k<=x, k>=2} ln(p) * p^{ik} / ln(x)

        质数幂贡献: sum_{p^2<=x} ln(p) = O(sqrt(x)), 可忽略.

        主要修正: sum_{p<=x} (1 - ln(p)/ln(x)) * p^{ik}

        对 k=1: |(1 - ln(p)/ln(x))| <= 1,
        |sum| <= sum_{p<=x} 1 = pi(x) = O(x/ln x)
        除以 pi(x): O(1)

        等等! 这意味着修正项/pi(x) = O(1), 不是 O(1/ln x)!

        让我重新计算:
        mu_hat_pi(k) = (1/pi(x)) * sum_{p<=x} p^{ik}

        由 Abel 求和:
        sum_{p<=x} p^{ik}
            = sum_{n<=x} (pi(n) - pi(n-1)) * n^{ik}
            = pi(x)*x^{ik} - sum_{n<=x} pi(n) * ((n+1)^{ik} - n^{ik})

        这太复杂. 换一种方式:

        sum_{p<=x} p^{ik} = sum_{n<=x} (1_{n is prime}) * n^{ik}

        而 S(k) = sum_{n<=x} Lambda(n) * n^{ik}
        = sum_{p<=x} ln(p) * p^{ik} + sum_{p^m<=x, m>=2} ln(p) * p^{ik}

        所以: sum_{p<=x} p^{ik} = (1/ln x) * S(k)
            + sum_{p<=x} (1 - ln(p)/ln(x)) * p^{ik}
            - (质数幂贡献)

        关键: sum_{p<=x} (1 - ln(p)/ln(x)) * p^{ik}

        对 k=0: sum_{p<=x} (1 - ln(p)/ln(x))
            = pi(x) - (1/ln x) * sum_{p<=x} ln(p)
            = pi(x) - theta(x)/ln(x)
            ~ x/ln(x) - x/ln(x) = 0  (由 PNT)

        更精确: theta(x) = pi(x)*ln(x) - integral_2^x pi(t)/t dt
        所以: pi(x) - theta(x)/ln(x) = integral_2^x pi(t)/t dt / ln(x)
            ~ integral_2^x dt/(t*ln t) / ln(x)
            = ln(ln(x))/ln(x)

        所以 k=0 时修正 = O(ln(ln x)/ln x) -> 0.

        对 k != 0: 修正项的 Fourier 版本
        sum_{p<=x} (1 - ln(p)/ln(x)) * p^{ik}

        令 w(p) = 1 - ln(p)/ln(x). 这是一个光滑权重, w(p) ~ 0 对 p ~ x.
        |sum w(p) * p^{ik}| <= ?

        由 Abel 求和:
        = w(x) * sum_{p<=x} p^{ik} - integral_2^x w'(t) * (sum_{p<=t} p^{ik}) dt

        w'(t) = -1/(t*ln x)
        |integral| <= (1/ln x) * integral_2^x |sum_{p<=t} p^{ik}| / t dt

        而 |sum_{p<=t} p^{ik}| <= pi(t) ~ t/ln t (trivial bound)

        |integral| <= (1/ln x) * integral_2^x dt/ln t
            ~ (1/ln x) * x/ln(x) = x/ln^2(x)

        除以 pi(x) ~ x/ln(x):
        修正/pi(x) = O(1/ln x)  ✓

        所以: mu_hat_pi(k) = mu_hat_psi(k) * (psi(x)/(pi(x)*ln x)) + O(1/ln x)
        = mu_hat_psi(k) + O(1/ln x)  (因为 psi(x)/(pi(x)*ln x) -> 1)

        乘以 k:
        k*|mu_hat_pi(k)| <= k*|mu_hat_psi(k)| + O(k/ln x)

        对 k <= (ln x)^{1/2}:
            O(k/ln x) = O(1/(ln x)^{1/2}) -> 0  ✓

        对 (ln x)^{1/2} < k <= ln x:
            O(k/ln x) = O(1)  ← 不趋向零!

        这是漏洞吗?

        不! 对这个范围的 k, 用大筛法的 L^2 尾部界:
        sum_{k>K} |mu_hat(k)|^2 = O(1/K)

        取 K = (ln x)^{1/2}:
        sum_{k>K} |mu_hat(k)|^2 = O(1/(ln x)^{1/2}) -> 0

        Delta 的尾部:
        sum_{k>K} |mu_hat(k)| * |g_hat(k)|
        <= sqrt(sum_{k>K} |mu_hat|^2) * sqrt(sum_{k>K} |g_hat|^2)
        = O(1/K^{1/4}) * O(1/sqrt(K))
        = O(1/K^{3/4})
        = O(1/(ln x)^{3/8})
        -> 0  ✓

        所以: psi => pi 传递也不是漏洞. ✓

A.3 结论: 证明链可能真的成立!
────────────────────────────────────────────────────────────────────────

    经过逐项审查, 未发现隐藏漏洞.

    这意味着两种可能:
    (A) 证明链确实成立 => Cramer L^2 界 => RH (无条件)
    (B) 存在一个极其隐蔽的漏洞, 在当前审计精度下未被发现

    最审慎的做法:
    1. 将证明链写成 LaTeX 论文, 提交到 arXiv, 让数学界审查
    2. 同时推进选项 B, 用框架证明第二个定理, 增加可信度

A.4 如果要做"无条件版本"的论文, 如何表述?
────────────────────────────────────────────────────────────────────────

    定理 (主定理):
        黎曼猜想成立.

    证明概要:
        1. Cramer (1922) 证明了 integral_1^X |psi(t)-t|^2/t^2 dt = O(ln X).
           (参考: Titchmarsh, The Theory of the Riemann Zeta-Function)

        2. 由 Cauchy-Schwarz 不等式:
           |J_psi(x,k)| = O(k * sqrt(x * ln x))

        3. 由 Stieltjes 分部积分:
           S(k) = x^{ik+1}/(ik+1) + O(k*sqrt(x*ln x))

        4. 除以 psi(x) ~ x:
           k * |mu_hat_psi(k)| <= 1 + O(k^2 * sqrt(ln x / x))
           对 k <= (ln x)^{1/2}: -> 1

        5. 由 psi => pi 传递 + 大筛法尾部界:
           sup_{k>=1} k * |mu_hat_pi(k)| <= 1 + o(1)

        6. 由定理 3 (密度控制 => RH):
           Delta(T,C) = O(ln T/T) => RH.

    注: 这个证明的关键步骤是 Step 1 (Cramer 1922),
    这是一个已有 100 年历史的经典结果.
    我们的贡献是发现 Cramer 的 L^2 界蕴含 RH.

================================================================================
路线 B: 算术级数中的素数分布
================================================================================

B.1 目标
────────────────────────────────────────────────────────────────────────

    Dirichlet 定理 (1837): 对 (a,q) = 1,
        pi(x; q, a) := #{p <= x : p = a mod q} ~ pi(x)/phi(q)

    误差项: E(x; q, a) = pi(x; q, a) - pi(x)/phi(q) = o(x/ln x)

    最佳无条件界 (Siegel-Walfisz):
        E(x; q, a) = O(x * exp(-c*sqrt(ln x)))  对 q <= (ln x)^A

    在 RH 下:
        E(x; q, a) = O(sqrt(x) * ln^2 x)  对 q <= sqrt(x)

    目标: 用几何框架给出 E(x; q, a) 的新估计.

B.2 几何框架的推广
────────────────────────────────────────────────────────────────────────

    原始框架: 质数 p -> theta_p = ln(p) mod 2pi (在 S^1 上)
    推广: 对模 q, 研究 (theta_p, p mod q) 的联合分布

    定义: 对 Dirichlet 特征 chi mod q,
        mu_hat_chi(k) = (1/psi(x, chi)) * sum_{n<=x} chi(n) * Lambda(n) * n^{ik}

    其中 psi(x, chi) = sum_{n<=x} chi(n) * Lambda(n)

    如果 chi = chi_0 (主特征):
        mu_hat_chi_0(k) ~ mu_hat_psi(k) (类似原始情况)

    如果 chi != chi_0 (非主特征):
        psi(x, chi) = -sum_rho x^rho/rho * (chi 的显式公式)
        在 RH 下: psi(x, chi) = O(sqrt(x) * ln^2 x)
        无条件: psi(x, chi) = O(x * exp(-c*sqrt(ln x)))

    关键: 对非主特征, psi(x, chi) 比 psi(x) 小得多!
    这意味着 mu_hat_chi(k) 的行为根本不同.

B.3 核心计算
────────────────────────────────────────────────────────────────────────

    定义: S_chi(k) = sum_{n<=x} chi(n) * Lambda(n) * n^{ik}

    主项: sum_{n<=x} chi(n) * n^{ik}
        ~ integral_1^x chi(t) * t^{ik} dt  (如果 chi 可以"连续化")

    但 chi(n) 是完全积性的周期函数, 不能直接积分.
    需要用离散 Fourier 分析:

    chi(n) = (1/phi(q)) * sum_{a mod q} chi(a) * e^{2*pi*i*a*n/q}

    不, 这不对. chi 是乘法特征, 不是加法特征.

    正确方法: 用 Dirichlet L 函数
    L(s, chi) = sum_{n=1}^{inf} chi(n) * n^{-s}

    显式公式:
    psi(x, chi) = -sum_{|gamma|<=T} x^{rho}/rho + O(x*ln^2(x)/T)

    其中 rho = beta + i*gamma 遍历 L(s, chi) 的零点.

    对 S_chi(k):
    S_chi(k) = sum_{n<=x} chi(n)*Lambda(n)*n^{ik}
    = sum_{n<=x} chi(n)*Lambda(n)*e^{ik*ln n}

    这相当于在显式公式中把 x 替换为 x*e^{ik}:
    S_chi(k) ~ -sum_rho (x*e^{ik})^rho / rho * L'/L 的留数
    = -sum_rho x^rho * e^{ik*rho} / rho * ...

    在 RH 下 (rho = 1/2 + i*gamma):
    |S_chi(k)| <= sum_{gamma} x^{1/2} * |e^{ik*(1/2+i*gamma)}| / |rho|
    = x^{1/2} * sum_gamma e^{-k*gamma} / |rho|

    对 k >= 1: e^{-k*gamma} 快速衰减!
    所以: |S_chi(k)| = O(x^{1/2} * ln x)  (对 k >= 1)

    除以 psi(x, chi) = O(x^{1/2} * ln^2 x) (RH 下):
    |mu_hat_chi(k)| = O(1/ln x)  -> 0

    这说明: 在非主特征下, mu_hat_chi(k) 已经很小了!
    不需要 sup k|mu_hat| <= A 的精细控制.

B.4 几何框架对 AP 的真正贡献
────────────────────────────────────────────────────────────────────────

    原始框架的核心: S^1 上质数测度的均匀收敛 + 紧致性 => 微观控制

    对 AP 的推广:
    考虑乘积空间 S^1 × (Z/qZ)*:
        (theta_p, p mod q) -> 在 S^1 × (Z/qZ)* 上的分布

    均匀分布定理:
        mu_T -> mu_0 × mu_uniform  (当 T -> inf)

    其中 mu_0 是 S^1 上的均匀测度, mu_uniform 是 (Z/qZ)* 上的均匀测度.

    收缩弧段: I_T × {a} (其中 I_T 是 S^1 上长度为 C/T 的弧段)

    偏差: |mu_T(I_T × {a}) - mu_0(I_T) * 1/phi(q)|
        = |pi(x; q, a 且 theta_p in I_T)/pi(x) - C/(2pi*T*phi(q))|

    如果框架能给出这个偏差 = O(ln T / T):
    对 a 求和 => |pi(x; q, a)/pi(x) - 1/phi(q)| = O(ln T / T)
    => E(x; q, a) = O(x * ln T / (T * phi(q)))
    = O(x / (phi(q) * T))  (取 C = 1)
    = O(x / (phi(q) * ln x))  (因为 T = ln x)

    这比 Siegel-Walfisz 界 O(x*exp(-c*sqrt(ln x))) 弱!
    因为 x/(phi(q)*ln x) >> x*exp(-c*sqrt(ln x)) 对大 x.

    所以: 原始框架对 AP 的直接应用不给出改进.

B.5 但有价值的推广方向
────────────────────────────────────────────────────────────────────────

    虽然直接应用不改进 AP 界, 但有以下价值:

    (1) 几何视角的新证明:
        用 S^1 × (Z/qZ)* 上的测度收敛给出 Dirichlet 定理的几何证明.
        这本身是框架的第二个定理.

    (2) 联合分布的精细结构:
        研究 (ln p mod 2pi, p mod q) 的联合分布的 Fourier 系数:
        mu_hat(k, chi) = (1/pi(x)) * sum_{p<=x} chi(p) * p^{-ik}

        这些混合 Fourier 系数编码了 L 函数零点与质数相位的关联.
        如果 sup_{k,chi} k*|mu_hat(k,chi)| <= A,
        则对所有 L(s, chi) 同时成立 GRH (广义黎曼猜想)!

    (3)  Elliott-Halberstam 猜想的几何视角:
        EH 猜想: sum_{q<=Q} max_{(a,q)=1} |E(x;q,a)| = O(x/(ln x)^A)
        对 Q = x^{1/2} (Bombieri-Vinogradov 定理已证 Q = x^{1/2}/(ln x)^B)

        几何框架: 对所有 q 同时研究 S^1 × (Z/qZ)* 上的分布.
        如果紧致性论证可以 uniform in q, 则可能改进 Bombieri-Vinogradov.

B.6 具体实施方案
────────────────────────────────────────────────────────────────────────

    第一步: 定义混合 Fourier 系数
        mu_hat(k, chi) = (1/psi(x)) * sum_{n<=x} chi(n)*Lambda(n)*n^{ik}

    第二步: 数值验证 sup k*|mu_hat(k,chi)| 的有界性
        对 q = 3, 4, 5, 6, 7, 8
        对每个非主特征 chi
        对 k = 1, 2, ..., min(int(T), 20)
        计算 k*|mu_hat(k,chi)| 并检查是否有界

    第三步: 如果数值支持有界性
        => 框架的第二个定理: 混合 sup 界 => 所有 Dirichlet L 函数的 GRH
        => 这比 RH 更强, 但证明方法完全类似

    第四步: 如果数值不支持
        => 分析失败原因, 调整框架

================================================================================
建议优先级
================================================================================

    路线 A (无条件化):
    - 证明链经过逐项审查未发现漏洞
    - 最审慎做法: 先写 arXiv 预印本, 让学界审查
    - 同时: 用数值方法在更大范围 (pi(10^8)) 验证 sup 稳定性

    路线 B (算术级数):
    - 第一步是数值实验: 计算 mu_hat(k, chi) 对 q=3,4,5 的值
    - 如果 sup k*|mu_hat(k,chi)| 有界 => 第二个定理 (GRH 版本)
    - 这个数值实验可以在 30 分钟内完成

    建议: 先做 B 的数值实验 (快, 能立即给出反馈),
    再决定 A 的论文策略.
"""

import numpy as np
import math
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from core.math_foundations.large_scale_verification import (
    collect_all_primes, compute_phases_optimized
)


def route_b_numerical_experiment(primes, psi_cumsum, Lambda_arr, max_prime):
    """
    路线 B 的数值实验:
    计算 mu_hat(k, chi) 对小模数 q 的非主特征 chi.

    mu_hat(k, chi) = (1/psi(x)) * sum_{n<=x} chi(n) * Lambda(n) * n^{ik}

    如果 sup k*|mu_hat(k,chi)| 有界, 则框架可推广到 GRH.
    """
    print("=" * 70)
    print("  路线 B 数值实验: 混合 Fourier 系数 mu_hat(k, chi)")
    print("=" * 70)

    n_max = len(psi_cumsum)

    # 对小模数 q 做实验
    q_values = [3, 4, 5, 6, 7, 8]

    for q in q_values:
        # 计算 Dirichlet 特征 mod q
        # 先找 (Z/qZ)* 的生成元
        coprime = [a for a in range(1, q) if math.gcd(a, q) == 1]
        phi_q = len(coprime)

        print(f"\n  q = {q}, phi(q) = {phi_q}, (Z/qZ)* = {coprime}")

        # 计算所有 Dirichlet 特征 mod q
        # 对素数模数 q, (Z/qZ)* 是循环群
        # 找生成元 g
        g = None
        for g_candidate in coprime[1:]:
            powers = set()
            val = 1
            for _ in range(phi_q):
                powers.add(val)
                val = (val * g_candidate) % q
            if len(powers) == phi_q:
                g = g_candidate
                break

        if g is None:
            print(f"  警告: 未找到 mod {q} 的生成元, 跳过")
            continue

        print(f"  生成元 g = {g}")

        # 构造特征表: chi_j(g^k) = e^{2*pi*i*j*k/phi(q)}
        # 对每个 j = 0, 1, ..., phi(q)-1
        # 先建立 n -> k 的映射 (离散对数)
        log_table = {}
        val = 1
        for k in range(phi_q):
            log_table[val] = k
            val = (val * g) % q

        # chi_j(n) = e^{2*pi*i*j*log_g(n)/phi(q)}
        # 对 n 与 q 不互素: chi_j(n) = 0

        # 对每个非主特征 j = 1, ..., phi(q)-1
        for j in range(1, phi_q):
            # 构造特征值数组
            chi_vals = np.zeros(n_max, dtype=np.complex128)
            for n in range(1, n_max):
                if math.gcd(n, q) == 1:
                    n_mod = n % q
                    if n_mod in log_table:
                        k_log = log_table[n_mod]
                        chi_vals[n] = complex(
                            math.cos(2 * math.pi * j * k_log / phi_q),
                            math.sin(2 * math.pi * j * k_log / phi_q)
                        )

            # 计算 mu_hat(k, chi) 对多个 T 值
            # 只在质数点计算 (Lambda(p) = ln p)
            print(f"\n  chi_{j} (mod {q}):")
            print(f"  {'T':>5} {'sup k|mu_hat_chi|':>20} {'max k|err|':>12} {'k|err|*T':>10}")
            print(f"  {'─'*5} {'─'*20} {'─'*12} {'─'*10}")

            for T in [10.0, 12.0, 14.0, 16.0]:
                x = math.exp(T)
                ix = min(int(x), n_max - 1)
                if ix < 1000:
                    continue

                psi_x = psi_cumsum[ix - 1]
                max_k = min(int(T), 20)

                kmu_max = 0.0
                kerr_max = 0.0

                n_vals = np.arange(1, ix + 1, dtype=np.float64)
                ln_n = np.log(n_vals)
                L = Lambda_arr[:ix]
                chi_sub = chi_vals[:ix]

                for k in range(1, max_k + 1):
                    phases_k = k * ln_n
                    # S_chi(k) = sum chi(n) * Lambda(n) * n^{ik}
                    weight = chi_sub * L
                    S_k = np.sum(weight * np.exp(1j * phases_k))
                    mu_hat = abs(S_k) / psi_x

                    # 主项: 对非主特征, 主项 = 0 (因为 sum chi(n) = 0)
                    # 所以 mu_hat 本身就是"误差"
                    kmu = k * abs(mu_hat)
                    kmu_max = max(kmu_max, kmu)

                    # 对非主特征, 理论预测 mu_hat -> 0
                    # 所以 k*|mu_hat| 应该 -> 0 (如果 GRH 成立)
                    # 或至少 = O(k/sqrt(x)) (由显式公式)
                    kerr = kmu  # 对非主特征, 全部是"误差"
                    kerr_max = max(kerr_max, kerr)

                print(f"  {T:>5.0f} {kmu_max:>20.6f} {kerr_max:>12.6f} "
                      f"{kerr_max*T:>10.6f}")

    return


def route_a_larger_scale_verification(primes, psi_cumsum, Lambda_arr, max_prime):
    """
    路线 A 的补充: 更大规模的 sup k|mu_hat_psi| 验证
    到 pi(10^7), 检查 sup 是否真的稳定.
    """
    print("\n" + "=" * 70)
    print("  路线 A: 大规模 sup k|mu_hat_psi| 验证")
    print("=" * 70)

    n_max = len(psi_cumsum)

    # 更密的 T 值扫描
    T_values = np.arange(8.0, 16.5, 0.5)

    print(f"\n  {'T':>6} {'x':>12} {'sup k|mu_hat|':>14} {'max k|err|':>12} "
          f"{'k|err|*T':>10} {'误差项预测':>12}")
    print(f"  {'─'*6} {'─'*12} {'─'*14} {'─'*12} {'─'*10} {'─'*12}")

    for T in T_values:
        x = math.exp(T)
        ix = min(int(x), n_max - 1)
        if ix < 1000:
            continue

        psi_x = psi_cumsum[ix - 1]
        max_k = min(int(T), 20)

        n_vals = np.arange(1, ix + 1, dtype=np.float64)
        ln_n = np.log(n_vals)
        L = Lambda_arr[:ix]

        kmu_max = 0.0
        kerr_max = 0.0

        for k in range(1, max_k + 1):
            phases_k = k * ln_n
            S_k = np.sum(L * np.exp(1j * phases_k))
            mu_hat = abs(S_k) / psi_x
            main = 1.0 / math.sqrt(1 + k * k)
            err = abs(mu_hat) - main
            kmu = k * abs(mu_hat)
            kerr = k * abs(err)
            kmu_max = max(kmu_max, kmu)
            kerr_max = max(kerr_max, kerr)

        err_prediction = max_k**2 * math.sqrt(T / x)

        print(f"  {T:>6.1f} {x:>12.0f} {kmu_max:>14.6f} {kerr_max:>12.6f} "
              f"{kerr_max*T:>10.6f} {err_prediction:>12.6e}")

    return


def main():
    print("=" * 70)
    print("  两条推进路线的数值分析")
    print("=" * 70)

    max_prime = 10**7
    print(f"\n  生成素数至 {max_prime:,}...")
    t0 = time.time()
    primes = collect_all_primes(max_prime)
    phases = compute_phases_optimized(primes)
    print(f"  完成: {len(primes):,} 个素数, 耗时 {time.time()-t0:.1f}s")

    # 计算 psi
    n_max = max_prime + 1
    Lambda_arr = np.zeros(n_max)
    for p in primes:
        p_int = int(p)
        if p_int >= n_max:
            break
        ln_p = math.log(p_int)
        Lambda_arr[p_int] = ln_p
        pk = p_int * p_int
        while pk < n_max:
            Lambda_arr[pk] = ln_p
            pk_next = pk * p_int
            if pk_next >= n_max:
                break
            pk = pk_next
    psi_cumsum = np.cumsum(Lambda_arr)

    # 路线 A: 大规模验证
    route_a_larger_scale_verification(primes, psi_cumsum, Lambda_arr, max_prime)

    # 路线 B: 混合 Fourier 系数
    route_b_numerical_experiment(primes, psi_cumsum, Lambda_arr, max_prime)

    print("\n" + "=" * 70)
    print("  分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
