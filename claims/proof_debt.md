# Hodge 引理形式化债务清单（PROOF_DEBT · Hodge 部分）

**路线**：霍奇优先；RH 副线。
**日期**：2026-11-25
**用途**：为 Phase 2（Lean 骨架）与 Phase 3（小引理完整证明）列出目标、依赖与预计工作量。
**说明**：mathlib 覆盖情况需在安装后以当前版本实测；以下为初步估计，不构成承诺。

---

## G1 Gauss 和模长

- **定义**：`p` 素数，`χ` 为 `F_p^*` 上 5 阶乘法特征，`ψ(x)=e^{2πix/p}`，
  `g(a)=Σ_{x∈F_p^*} χ^a(x) ψ(x)`。
- **目标定理**：`a ≠ 0 → |g(a)| = √p`。
- **依赖**：有限域、乘法特征、离散对数、复数/代数数。
- **mathlib 现状（估）**：有限域与特征基础较可能已有；Gauss 和的一般理论需核查。
- **工作量**：2–4 周（含定义与特例）。
- **对应证书**：`certs/cy4_fermat_quintic/`（p=11 精确值）。

## G2 Hasse–Davenport

- **目标定理**：`g_{p^k}(a) = (−1)^{k−1} g_p(a)^k`（对阶数整除 `p−1` 的特征）。
- **依赖**：分圆域、Gauss 和的域扩张、Hasse–Davenport 恒等式。
- **mathlib 现状（估）**：大概没有；需自建分圆域上的 Gauss 和。
- **工作量**：3–6 周。
- **对应证书**：`cy4_multi_prime.py` 的 `Σα²`（k=2 复核）。

## G3 Jacobian 环维数

- **定义**：`R = C[x_0..x_5]/(x_0^4,...,x_5^4)`，`R_k` 为次数 `k` 的分量。
- **目标**：`dim R_4 = 120`、`dim R_9 = 580`、`dim R_14 = 120`、`Σ dim = 4096`。
- **依赖**：组合计数（系数提取），或 `(1+x+x²+x³)^6` 的系数公式。
- **mathlib 现状（估）**：多项式系数/`norm_num` 可处理。
- **工作量**：1–2 周。
- **对应证书**：`cy4_cert.py` 的 `jacobian_dims`。

## G4 Fermat 五次四fold 的 b₄

- **目标**：`b₄ = 821`、`h^{2,2}=581`（Griffiths 留数维数 + Lefschetz）。
- **依赖**：G3 + Griffiths 留数/Jacobian 环的 Hodge 分级公式。
- **mathlib 现状（估）**：Griffiths 留数无；需形式化公式（可作为 hypothesis 先陈述）。
- **工作量**：2–4 周（在 G3 之后）。
- **对应证书**：`cy4_cert.py`。

## G5（暂不做）Shioda B=C

- **内容**：素数次 Fermat 超曲面 `B_m^n = C_m^n`。
- **原因**：需要代数几何（Chow 群、对应构造），mathlib 缺口大；短期只作为引理陈述的 hypothesis，不承诺证明。

---

## RH 副线（低优先级）

- `ConditionalChain.lean`：六步陈述 + 显式假设（Cramér L²、K=1/4、零点分离）；
- `PrimeLogMeasure.lean`：非均匀/不收敛陈述（已有数值证书）；
- 完整形式化排在 G1–G4 之后。

---

## 验收标准

1. 每个文件 `lake build` 通过；
2. 每个 `sorry` 有 TODO + 文献；
3. Phase 3 完成后 `#print axioms` 无 `sorry`；
4. 每条定理与 `certs/` 的数值一一对应。
