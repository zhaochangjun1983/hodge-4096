# 数学研究推进路线图 v2（霍奇优先）

**目录**：`D:\数学研究`
**日期**：2026-11-25
**优先级**：**霍奇 70% / 黎曼 30%**
**原则**：结论带状态；数值先做证书（F0）；陈述再做 Lean 骨架（F1）；完整形式化（F2）只对小引理承诺；不对外称"已证明 RH"或"已证明 Hodge"。

---

## 0. 当前基线（已完成）

| 项 | 状态 | 产物 |
|---|---|---|
| 口径台账 | ✅ v2 | `claims_ledger_v2.md` |
| docx 撤回 | ✅ | `docx_retraction_note.md` + 1e6/1e7 反例 |
| CY4 精确证书 | ✅ 8/8 | `certs/cy4_fermat_quintic/` |
| CY4 多素数证书 | ✅ 166/166 | `certs/cy4_multi_prime/` |
| 短文初稿 | ✅ v0.2 | `papers/fermat_cy4_numerical/paper.md` |
| K3/Delsarte 复现 | ✅ | `certs/k3_delsarte/` |
| K3 实验 2–3 + CY4 实验 4 复现 | ✅ | `certs/hodge_replication/` |
| Δ(T,C) 审计 | ✅ | `certs/rh_delta_audit/` |
| 素数对数反例 | ✅ 1e6/1e7 | `certs/prime_log_uniformity/` |

---

## 1. 未来 4 周：霍奇证书扩围（Phase 1.6）

### H1 多素数扩到 p≤1000（~40 个 p）

- `cy4_multi_prime.py` 自动生成 `p ≡ 1 (mod 5), p ≤ 1000`；
- 每个 p 复核：Tate=400、Weil 界、迹/Σα² 整数性；
- 组合学 `B=400` 独立对照；
- 产物：更新 `certs/cy4_multi_prime/`；
- 验收：全部通过；p=11 与精确证书一致。

### H2 K3/Delsarte 复现证书

- 复现 `reports/Delsarte_MPS_纠缠谱对照_实验1.md` 的核心数字（代数 S≈0.686 vs 超越 S≈2.832）；
- 脚本从主系统**只读复制**到 `D:\数学研究\certs\k3_delsarte\`，输出写在本目录；
- 明确"这是数值代理，不是 Hodge 证明"；
- 验收：数字与报告一致（容差内），并保留 NULL/NOT SUPPORT 判定。

### H3 Hodge 引理清单（为 Lean 准备）

- 列出 Phase 2 要形式化的 4 个目标：Gauss 和模长、Hasse–Davenport、Jacobian 环维数、Fermat 点计数公式；
- 每个目标标注：定义、依赖、mathlib 现状、预计工作量；
- 产物：`PROOF_DEBT.md`（Hodge 部分）。

### H4 台账 v3

- 更新 C-05：多素数扩到 ~40 个 p；C-07 补 K3 复现状态。

---

## 2. 第 2 个月：Lean 骨架（霍奇优先）

安装 Lean 后，文件顺序：

```
LGQFormal/
  Hodge/Fermat/GaussSum.lean        -- 定义 + |g(a)|=√p 陈述
  Hodge/Fermat/HasseDavenport.lean  -- 恒等式陈述
  Hodge/Fermat/JacobianRing.lean    -- 维数公式陈述
  Hodge/Fermat/FermatPointCount.lean-- 点计数公式陈述
  NumberTheory/PrimeLogMeasure.lean -- RH 副线：非均匀陈述（最后）
  RH/ConditionalChain.lean          -- RH 副线：假设骨架（最后）
```

- 先 `sorry` 骨架 + `lake build` 绿；
- `PROOF_DEBT.md` 维护每个 sorry 的依赖。

---

## 3. 第 3–4 个月：形式化小引理（霍奇优先）

顺序：

1. Gauss 和模长 `|g(a)|=√p`；
2. Hasse–Davenport；
3. Jacobian 环维数（组合恒等式，`norm_num`/归纳）；
4. Fermat 五次四fold `b₄=821`（Griffiths + 计数）。

验收：每条 `#print axioms` 无 `sorry`；与 `certs/` 数值一一对应。

---

## 4. 黎曼副线（30%）

- **不做**：任何"几何刚性 ⇒ RH"的路线；
- **保留**：条件链骨架（显式假设）、谱检测论文；
- 谱检测论文可独立投稿，不绑定 RH 证明；
- 形式化排在 Hodge 小引理之后。

---

## 5. 决策点

| # | 决策 | 选项 | 建议 |
|---|---|---|---|
| D1 | Lean 安装方式 | 原生 / WSL2 / 远程 | WSL2 |
| D2 | 优先级 | 霍奇 / 黎曼 | **已定：霍奇优先** |
| D4 | 版本管理 | 是否 `git init` | 建议初始化 |

---

## 6. 风险

1. **一般 Hodge 猜想不可及**：只做 Fermat 特例复核 + 元-霍奇假说检验；
2. **K3 复现依赖 numpy/scipy**：主系统脚本只读复制，输出隔离；
3. **mathlib 缺口**：Hodge 小引理可做，但 Shioda 定理本身短期不形式化；
4. **口径**：对外材料以 `claims_ledger` 为准。

---

## 7. 本周执行

1. H1：多素数扩到 p≤1000；
2. H2：K3/Delsarte 复现；
3. H3：`PROOF_DEBT.md`（Hodge 部分）；
4. 你确认 D1/D4 后启动 Lean。



