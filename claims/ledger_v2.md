# 数学研究结论台账 v2（2026-11-25）

**变更**：基于 P1.1–P1.4 证书更新状态；v1 保留在 `claims_ledger.md`。
**标签**：`PROVEN` · `CONDITIONAL` · `NUMERICAL` · `HEURISTIC` · `RETRACTED`

| ID | 结论 | 来源 | 状态 | 证据 / 备注 |
|---|---|---|---|---|
| C-01 | "质数对数投影 ⇒ 均匀分布 ⇒ 圆周刚性 ⇒ RH 严格证明" | `E:\质数的几何拓扑刚性与黎曼猜想的证明.docx` | **RETRACTED** | 1e6：弧占比 24.8% vs 10%；1e7：2.93% vs 10%（越过均匀值）；`|c₁|`≈0.68；解析密度 `e^u/u` 预测吻合至 0.1%。测度不收敛，命题 3.1 为假 |
| C-02 | RH ⟺ `Δ(T,C)=O(lnT/T)` | `paper_unified`、`rh_proof_roadmap` | **CONDITIONAL** | 方向 2 依赖 K=1/4 等；K 审计：T≤15 时 K 从 0.31 降到 0.277，尚未到 0.25；200 弧估计低估最多 10% |
| C-03 | Cramér L² 界 ⇒ 六步 ⇒ RH | `conditional_proof.py`、`proof_chain_audit.py` | **CONDITIONAL** | 条件结果；假设显式化留给 Lean 骨架 |
| C-04 | 谱检测 `J_ψ` 以 0.3% 误差复现零点谱 | `paper_spectral.tex` | **NUMERICAL** | 7 个数量级；检测方法，不是 RH 证明 |
| C-05 | Fermat 五次四fold：`b₄=821`、`h^{2,2}=581`、Tate Q-秩 101、Tate=400 | CY4 报告 | **NUMERICAL**（已知特例复核） | p=11 精确证书 8/8；**163 个素数数值证书 166/166**；组合 Shioda B=400 独立吻合 |
| C-06 | 元-霍奇假说 | 总纲 §5、Delsarte 报告 | **HEURISTIC** | 3/5 SUPPORT、1 NULL、1 NOT SUPPORT；实验1–3 已独立复现（数字一致；发现原报告 p>1 的实现 bug） |
| C-07 | 对称破缺相变 = 跨出连续相窗口 | CY4 对称破缺实验 | **NUMERICAL** | p=11 单点；实验4 已独立复现（R 曲线、阶跃比 3.8/7.5、S_angle 1.640 一致）；报告已声明边界 |
| C-08 | 量子推理系统（正向收敛/反向反演） | `core/quantum_engine`、`liangzitui` | **SKELETON** | 生产骨架与完整算法分离；能量/语义编码按实际实现表述 |
| C-09 | MG-KEM 抗量子验证、真机任务可溯源 | `liangzitui`、意见陈述书 | **NUMERICAL**（工程证据） | 任务 ID / 芯片时间可查 |
| C-10 | `K=1/4`（收缩弧常数） | `large_scale_verification.py` | **NUMERICAL（低置信）** | 实测 K(T) 从 0.31 缓降，T=15 仍 0.277；"1/4"是外推假设，不是已确认常数 |

---

## 本次新增证据

| 文件 | 内容 |
|---|---|
| `certs/rh_delta_audit/` | Δ 定义审计：K 非定义性、200 弧低估、K≈0.28–0.31 |
| `certs/cy4_multi_prime/` | 22 素数证书 25/25；Shioda B=400 组合学吻合 |
| `certs/prime_log_uniformity/` | 1e6/1e7 双档反例；密度 `e^u/u` 解析预测 |

## 使用规则（不变）

1. 对外只能引用 PROVEN / CONDITIONAL（写假设）/ NUMERICAL（写"数值证据"）；
2. RETRACTED 不得作为"已证明"出现；
3. 每个 NUMERICAL 必须能由 `certs/` 脚本复现；
4. 台账保留历史版本，不覆盖。


