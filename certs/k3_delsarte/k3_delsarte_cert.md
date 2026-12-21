# K3 / Delsarte 实验 1 复现证书（H2）

**对象**：`reports/Delsarte_MPS_纠缠谱对照_实验1.md`（元-霍奇预言 2 的数值检验）
**日期**：2026-11-25
**方式**：把主系统 `core/math_foundations` **只读复制**到本目录，入口脚本只改两处（`sys.path` 指向副本、报告写到本目录），**计算逻辑零改动**。
**结论**：**复现成功，核心数字与原文完全一致；原报告的 5 条判定（3 SUPPORT / 1 NULL / 1 NOT SUPPORT）全部重现。另发现原报告一处 p 值实现 bug（p=1.8284 > 1），不影响判定方向。**

---

## 1. 运行方式

```
certs/k3_delsarte/
├─ src/
│  ├─ math_foundations/                     # 只读复制自主系统（3.18 MB）
│  └─ entry_k3_delsarte_mps_spectrum.py     # 入口（仅改路径）
├─ replication_stdout.txt                   # 完整控制台输出
└─ src/report_replication.md                # 生成的报告
```

复现命令（在主系统 venv 下）：

```powershell
cd D:\数学研究\certs\k3_delsarte\src
python entry_k3_delsarte_mps_spectrum.py
```

主系统 `D:\元图V7\V7核心\reports\Delsarte_MPS_纠缠谱对照_实验1.md` **未被写入**（报告路径已改为本目录）。

## 2. 数字对照（分布级，每样本 500 点 × 30 种子）

| 组 | 原报告 S | 复现 S | 原报告 PR | 复现 PR |
|---|---|---|---|---|
| A 代数 NS 格点 | 0.686 ± 0.010 | **0.686 ± 0.010** | 2.0 | 2.0 |
| B 超越方向 | 2.832 ± 0.007 | **2.832 ± 0.007** | 16.1 | 16.1 |
| C 随机全空间 | 2.929 ± 0.006 | **2.929 ± 0.006** | 17.6 | 17.6 |
| D 随机 2D 连续 | 0.691 ± 0.002 | **0.691 ± 0.002** | 2.0 | 2.0 |

单类级同样一致：E 0.652、F 2.072、G 0.651、H 2.072。

## 3. 判定重现

| # | 判定 | 复现 |
|---|---|---|
| 1 | 离散骨架签名（A vs D） | SUPPORT（p=0.0157, d=−0.732） |
| 2 | 超越 vs 全空间随机（B vs C） | **NULL**（各向同性，无内部异常） |
| 3 | 代数 vs 超越（A vs B） | SUPPORT（p≈0，d=−247.2） |
| 4 | 单类级结构签名（E vs G） | **NOT SUPPORT**（t=0.109, d=0.035） |
| 5 | 单类级核心对照（E vs F） | SUPPORT（p≈0, d=−28.2） |

**发现**：原报告与复现中 `E vs G` 的 p 值均为 **1.8284（>1）**——这是无 scipy 时"不完全 beta 精确双尾 p"实现的数值 bug（p 应 ≤1）。它不影响裁定：t=0.109、d=0.035，本就应判 NOT SUPPORT。建议原报告修订为"p 值实现异常，按 t/d 判 NOT SUPPORT"。

## 4. 边界（必须随结论引用）

1. **这是数值代理**：S 是协方差矩阵的 Schmidt 谱熵，不是 MPS 张量网络的纠缠熵（原报告 §5 已声明）；
2. **不是 Hodge 证明**：它检验的是"代数类 vs 超越方向的谱差异"，不是"所有 Hodge 类都是代数闭链"；
3. **单类级判定 4 为 NOT SUPPORT**：说明"代数=低纠缠"在单类级不成立，只有分布级成立；
4. **随机性与种子固定**：复现使用同一组 `default_rng(seed)`，因此数字可逐位一致。

## 5. 校验

| 文件 | SHA256 |
|---|---|
| `src/report_replication.md` | `e2a4a870b8828353c79f69fc5fa1e3de6ff50666be5c386e154f0a3f39ee0f50` |
| `replication_stdout.txt` | `a47606fe25ab85f1f3ac6b6e80baffc8ec861efc2ad166368578f42bde53956f` |
| `src/entry_k3_delsarte_mps_spectrum.py` | `27e3c15d302b6cb905a1934dbe2b5416b9ee55c6ab09bd472467b6fac22b7f28` |

（证明副本 `src/math_foundations/` 与主系统一致，未逐文件列哈希以控制清单体积。）
