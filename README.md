# 4096：CY4 上同调的机器核验

[![repro](https://github.com/zhaochangjun1983/hodge-4096/actions/workflows/repro.yml/badge.svg?branch=main)](https://github.com/zhaochangjun1983/hodge-4096/actions/workflows/repro.yml)


**163 个素数、166/166 项检查全过、4096 维分次代数、Lean 4 内核判定且不依赖任何公理。**

顺带，这条线把我们自己写过的一篇关于黎曼猜想的论文跑死了 —— 见 [C-01](#c-01)。

---

## 一句话

在一台 4 核 7 GB 的机器上，把 Fermat 五次四维超曲面 $X_5^4 \subset \mathbb{P}^5$ 的中间上同调
从头算了一遍：Tate 结构、$b_4$、$h^{2,2}$、Jacobian 环的完整分次维数，全部给出可复算的证书；
其中纯组合的那部分（Jacobian 环维数）用 Lean 4 交给内核判定，`#print axioms` 输出
`does not depend on any axioms`。

全部结果一条命令复跑：`python scripts/repro_all.py`。

---

## 三个可以直接核的数

| 量 | 值 | 怎么来的 | 状态 |
|---|---|---|---|
| Jacobian 环维数 $\dim R_k$ | $120,\ 580,\ 120$（$k=4,9,14$），$\sum_k \dim R_k = 4096 = 4^6$ | Lean 4 内核 `decide`，无公理 | **MACHINE-CHECKED** |
| $b_4(X_5^4)$ | $821$ | 精确证书，$p=11$ 上 8/8 项通过 | **NUMERICAL** |
| $h^{2,2}$ / Tate Q-秩 / $B_{\text{Shioda}}$ | $581$ / $101$ / $400$ | 163 个素数（$p\equiv 1 \bmod 5$，$p\le 5000$）逐点验证，166/166 | **NUMERICAL** |

$4096 = 4^6$ 不是巧合：$\mathbb{C}[x_0,\dots,x_5]/(x_0^4,\dots,x_5^4)$ 每个变量取 $0..3$ 次，
组合学上就是 $4^6$。Lean 侧把这个计数写成 `ways` 的递归，让内核自己数一遍。

---

## 复现

```bash
pip install numpy==1.26.4 scipy==1.15.3
python scripts/repro_all.py            # 核心四证（约 10 秒）
python scripts/repro_all.py --all      # 加上 K3/Delsarte 与对称破缺复现（需要 numpy/scipy）
```

每个证书脚本都会把结果哈希写进自己的 JSON，`repro_all.py` 逐条比对
`certs/manifest.json` 里登记的 `sha256`。对不上就红。

```
[1/4] cy4_fermat_quintic       sha256 57bd3788...  OK
[2/4] cy4_multi_prime          sha256 c3e2fd8c...  OK   (163 primes, 166/166)
[3/4] prime_log_uniformity     sha256 22c27d0c...  OK
[4/4] rh_delta_audit           sha256 3e45db81...  OK
```

---

## 证书清单

| 目录 | 内容 | 关键结果 |
|---|---|---|
| `certs/cy4_fermat_quintic/` | $p=11$ 精确计数 | 8/8 项通过，$b_4=821$、$h^{2,2}=581$、Tate Q-秩 $101$、Tate $=400$ |
| `certs/cy4_multi_prime/` | $p\le 5000$ 全素数扩围 | **163 个素数、166/166 通过**，Shioda $B=400$ 与组合学独立吻合 |
| `certs/prime_log_uniformity/` | 素数的对数投影是否均匀 | **否**：弧占比 24.8% vs 均匀 10%，$|c_1|\approx 0.675$ |
| `certs/rh_delta_audit/` | $\Delta(T,C)=O(\ln T/T)$ 中常数 $K$ 的审计 | $K$ 非定义性；$T=15$ 时 $K\approx 0.277$，未达 $0.25$ |
| `certs/k3_delsarte/` | K3 的 Delsarte 占据谱复现 | 3 SUPPORT / 1 NULL / 1 NOT SUPPORT；发现原报告 $p=1.8284>1$ 的实现 bug |
| `certs/hodge_replication/` | 元-霍奇假说的三个独立实验 + 对称破缺 | 数字全部一致；$R$ 曲线、阶跃比 3.8/7.5、$S_\angle=1.640$ 复现 |

---

## 台账（10 条结论，状态不修饰）

完整版见 [`claims/ledger_v3.md`](claims/ledger_v3.md)。

| ID | 结论 | 状态 |
|---|---|---|
| C-01 | 质数对数投影 ⇒ 均匀 ⇒ RH | **RETRACTED** |
| C-02 | RH ⟺ $\Delta(T,C)=O(\ln T/T)$ | CONDITIONAL |
| C-03 | Cramér $L^2$ 界 ⇒ 六步 ⇒ RH | CONDITIONAL |
| C-04 | 谱检测 $J_\psi$ 以 0.3% 误差复现零点谱 | NUMERICAL |
| C-05 | Fermat 五次四fold：$b_4=821$、$h^{2,2}=581$、Tate Q-秩 101 | NUMERICAL |
| C-06 | 元-霍奇假说 | HEURISTIC |
| C-07 | 对称破缺相变 = 跨出连续相窗口 | NUMERICAL（单点 $p=11$） |
| C-08 | 量子推理系统（正向收敛/反向反演） | SKELETON |
| C-09 | MG-KEM 抗量子验证、真机可溯源 | NUMERICAL（工程证据） |
| C-10 | $K=1/4$ | NUMERICAL（低置信） |

### C-01

这一条曾经是我们的主结果：素数在对数尺度上的投影均匀分布，推出圆周刚性，进而 RH。
我们把它算到 $10^6$、再算到 $10^7$，弧占比 24.8% → 2.93%，**跨过了均匀值 10%**，
测度不收敛。论文里那条命题 3.1 是假的，整篇撤稿。

撤稿说明留在 [`docx_retraction_note.md`](docx_retraction_note.md)。这个仓库保留了它，因为
一个只晒成功结果的数学仓库没有信息量。

---

## Lean 4 这一层

`lean/LGQFormal/` 是可编译的 Lean 4 工程（`leanprover/lean4:v4.38.0-rc2`）：

```lean
def ways : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | v + 1, k => ((List.range 4).map (fun d => if d ≤ k then ways v (k - d) else 0)).sum

def dimR (k : Nat) : Nat := ways 6 k

theorem dim_R4  : dimR 4  = 120 := by decide
theorem dim_R9  : dimR 9  = 580 := by decide
theorem dim_R14 : dimR 14 = 120 := by decide
theorem sum_dims : ((List.range 19).map dimR).sum = 4096 := by decide
theorem dim_R0 : dimR 0 = 1 := by decide
```

`lake build` 7 个 job 全绿，`#print axioms` 对这五条定理都输出
`'LGQFormal.dim_R4' does not depend on any axioms`。
用的是内核 `decide`，不是 `native_decide`，没有 `trustEvalAsAxioms` 这类后门。

另外，Gauss 和模长那条不需要我们写：mathlib 里已经有

```lean
theorem norm_gaussSum_stdAddChar (hχ : χ.IsPrimitive) :
    ‖gaussSum χ ZMod.stdAddChar‖ = .sqrt N
```

对任意本原 Dirichlet 特征成立，5 阶特征直接套。

### 还没做的

`claims/proof_debt.md` 里 G1–G4 的原始账。实际盘点下来只有一条是真欠的：

- G1（$|g(a)|=\sqrt p$）→ mathlib 已有，降级为"待实例化"
- G2（Hasse–Davenport）→ 待建
- G3（Jacobian 环维数）→ **本仓库已闭合**
- G4（$b_4=821$）→ 有数值证书，无形式化

---

## 仓库结构

```
hodge-4096/
├─ claims/          台账 v3 与证明债清单
├─ certs/           六个证书目录，脚本 + 输出 JSON + 说明 md
├─ lean/LGQFormal/  Lean 4 工程（Std only，不依赖 mathlib）
├─ scripts/         repro_all.py 统一复跑
└─ .github/         CI：每次 push 自动重跑核心四证
```

---

## 环境

原始证书由 Python 3.10 / numpy 1.26.4 / scipy 1.15.3 产出；Lean 部分由
Lean 4.38.0-rc2 + lake 5 构建。所有 sha256 都是脚本自算自写，不是手填。

---

## 许可与引用

代码 MIT，文本与数据 CC BY 4.0。引用格式见 `CITATION.cff`。

数值实验与形式化检查由 元图 LGQV7 与 豆包 辅助完成。
