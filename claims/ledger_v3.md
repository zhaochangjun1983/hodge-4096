# 台账 v3（2026-12-21）

在 v2（2026-11-25）基础上：并入 Lean 形式化状态，抹平 ROADMAP 的口径漂移，并给每条结论钉上可复算的入口。

**标签**：`PROVEN` · `CONDITIONAL` · `NUMERICAL` · `HEURISTIC` · `SKELETON` · `RETRACTED` · `MACHINE-CHECKED`

> 对外引用规则：`PROVEN` / `CONDITIONAL`（须同时写假设）/ `NUMERICAL`（须写"数值证据"）可用；
> `RETRACTED` 不得作为已证明出现；每个 `NUMERICAL` 必须能由 `certs/` 脚本复现。

| ID | 结论 | 状态 | 证据 / 入口 | Lean |
|---|---|---|---|---|
| C-01 | 质数对数投影 ⇒ 均匀 ⇒ RH | **RETRACTED** | `certs/prime_log_uniformity/`：$10^6$ 弧占比 24.8%、$10^7$ 2.93%，越过均匀值 10%；测度不收敛 | — |
| C-02 | RH ⟺ $\Delta(T,C)=O(\ln T/T)$ | CONDITIONAL | `certs/rh_delta_audit/`：$K$ 非定义性，$T=15$ 时 $K\approx0.277$，200 弧低估 ≤10% | 条件命题，未形式化 |
| C-03 | Cramér $L^2$ 界 ⇒ 六步 ⇒ RH | CONDITIONAL | `core/math_foundations/conditional_proof*.py` | 假设待显式化为 Lean 骨架 |
| C-04 | 谱检测 $J_\psi$ 以 0.3% 误差复现零点谱 | NUMERICAL | `paper_spectral.tex`，7 个数量级 | — |
| C-05 | Fermat 五次四fold：$b_4=821$、$h^{2,2}=581$、Tate Q-秩 101、Tate $=400$ | NUMERICAL | `certs/cy4_fermat_quintic/`（$p=11$，8/8）+ `certs/cy4_multi_prime/`（163 素数，166/166） | Jacobian 环维数已 `MACHINE-CHECKED` |
| C-06 | 元-霍奇假说 | HEURISTIC | `certs/k3_delsarte/`（3 SUPPORT / 1 NULL / 1 NOT SUPPORT）+ `certs/hodge_replication/`（实验 1–3 独立复现） | — |
| C-07 | 对称破缺相变 = 跨出连续相窗口 | NUMERICAL | `certs/hodge_replication/`：$R$ 曲线、阶跃比 3.8/7.5、$S_\angle=1.640$ 一致；$p=11$ 单点 | — |
| C-08 | 量子推理系统（正向收敛 / 反向反演） | SKELETON | `core/quantum_engine`、`liangzitui` | — |
| C-09 | MG-KEM 抗量子验证、真机任务可溯源 | NUMERICAL（工程证据） | 任务 ID / 芯片时间可查 | — |
| C-10 | $K=1/4$（收缩弧常数） | NUMERICAL（低置信） | `certs/rh_delta_audit/`：$K(T)$ 从 0.31 缓降，$T=15$ 仍 0.277；"1/4"是外推假设 | — |
| G3 | Jacobian 环分次维数 $\dim R_4,\dim R_9,\dim R_{14}$、$\sum=4096$ | **MACHINE-CHECKED** | `lean/LGQFormal/LGQFormal/JacobianRing.lean`，`by decide`，`#print axioms` 无公理 | ✅ |
| G1 | Gauss 和模长 $\lvert g(a)\rvert=\sqrt p$ | 降级：mathlib 已有 | `Mathlib/NumberTheory/LSeries/Nonvanishing.lean`：`norm_gaussSum_stdAddChar` 对任意本原 Dirichlet 特征成立 | 待实例化 |
| G2 | Hasse–Davenport | 待建 | — | — |
| G4 | $b_4=821$ 的形式化 | 待建 | 有数值证书，无形式化 | — |

---

## 口径漂移修正

`ROADMAP.md` 里 H1（多素数扩围）、H2（K3/Delsarte 复现）、H3（PROOF_DEBT 清单）仍标"待做"，
实际三条都已完成：

- H1：`cy4_multi_prime.py` 的 `PRIMES = [p for p in range(11,5001) if p%5==1 and is_prime(p)]`
  共 163 个素数，早已越过 ROADMAP 的 $p \le 1000$ 目标，166/166 全过；
- H2：`certs/k3_delsarte/` 已有 `replication_stdout.txt` 与结论（3 SUPPORT / 1 NULL / 1 NOT SUPPORT）；
- H3：`proof_debt.md` 已含 G1–G4。

真实待办只剩 H4（本台账 v3）、Lean 骨架、元-霍奇缺口。

---

## 保留历史版本，不覆盖

- `claims/ledger_v2.md`（2026-11-25）
- 撤稿说明：`docx_retraction_note.md`
