# 霍奇实验 2–4 复现证书（H2 扩展）

**对象**：K3/Delsarte 实验 2、实验 3、C 线占据扫描、CY4 对称破缺实验 4
**日期**：2026-11-25
**方式**：主系统 `core/math_foundations` **只读复制**；入口脚本只改 `sys.path` 与报告输出路径；**计算逻辑零改动**；`core.math_foundations` 导入用目录联接（junction）解决，不复制两份逻辑。
**结论**：**四份实验全部复现，核心数字与原文一致；原报告的异常 p 值（>1）同样复现，确认是实现 bug，不影响判定。**

---

## 1. 目录

```
certs/hodge_replication/
├─ src/
│  ├─ math_foundations/                     # 只读复制（3.18 MB）
│  ├─ core/math_foundations -> ../math_foundations   # junction（cy4 的 core.* 导入）
│  ├─ k3_delsarte_occupancy_spectrum.py     # 实验 2
│  ├─ k3_delsarte_transc_projection_occupancy.py  # 实验 3
│  ├─ k3_delsarte_occupancy_scan.py         # C 线
│  ├─ cy4_symmetry_breaking_entanglement.py # 实验 4
│  ├─ report_exp2.md / report_exp3.md / report_cscan.md / report_exp4.md
│  └─ exp2_stdout.txt / exp3_stdout.txt / cscan_stdout.txt / exp4_stdout.txt
└─ hodge_replication_cert.md
```

主系统 `V7核心\reports\` 下的四份原始报告**未被写入**。

## 2. 实验 2（格点占据数 + FFT 谱）

| 组 | S_svd | S_fft | lofrac | eff_rank |
|---|---|---|---|---|
| A 代数格点 | **1.306 ± 0.049** | **6.635 ± 0.022** | 0.014 | 3.7 |
| AR 随机稀疏 | 2.477 ± 0.113 | 6.791 ± 0.008 | 0.009 | 12.0 |
| D 圆上连续 | 2.228 ± 0.069 | 6.698 ± 0.012 | 0.005 | 9.3 |

与原文逐位一致；判定（格结构隔离、离散性总对照）全部 SUPPORT。

## 3. 实验 3（超越投影占据结构）

| 组 | S_svd | S_fft | lofrac | eff_rank |
|---|---|---|---|---|
| G 代数格点 | **1.517 ± 0.313** | 6.763 ± 0.024 | 0.010 | 4.8 |
| T 超越方向 | **2.522 ± 0.110** | 6.788 ± 0.008 | 0.008 | 12.5 |
| R 随机连续 | 2.527 ± 0.135 | 6.789 ± 0.009 | 0.009 | 12.6 |

判定 1（G vs T）SUPPORT；判定 2（T vs R）NULL（无隐藏结构）。

**异常**：`T vs R` 的 p 值 = **1.7985 / 1.5214（>1）**——无 scipy 的不完全 beta 实现 bug；原报告同样如此。判定不受影响。

## 4. C 线（占据扫描，支撑维数 × 网格分辨率）

**支撑维数**（eff_rank）：

| k | 代数 | 超越 | 随机 20D |
|---|---|---|---|
| 2 | 1.87 | 1.00 | 1.91 |
| 6 | 1.87 | 3.44 | 4.76 |
| 18 | **1.87** | **8.70** | 9.14 |

代数饱和（Δ≈0），超越随 k 增长（Δ≈+7.7）→ SUPPORT。

**网格扫描**（S_fft）：8→3.94/3.85/3.93；64→8.09/8.18/8.17（代数/超越/随机），与原文一致。

## 5. 实验 4（CY4 对称破缺）

| ε | Level 1 R | Level 2 R |
|---|---|---|
| 0 | 172.27 | 172.27 |
| 1 | **1.82** | **1.82** |
| 2 | −43.64 | 24.55 |
| 11 | 172.27（周期回跳） | 172.27 |

突变检验：相间首跳 170.5，相内波动 45.5 / 22.7 → 阶跃比 **3.8 / 7.5**；S_angle=**1.6403**（0.39×均匀上界），Tate 峰 **0.4878**（31×均匀期望），类存活率 **0.0106 ≈ 1/101**。原报告 4/4 SUPPORT，全部重现。

**边界**：破缺相无逐特征值数据，"存活率 1/101"是 R 比的代理指标，不是严格 Tate 秩估计（原报告 §5 已声明）。

## 6. 结论与发现

1. **四份实验全部复现**，数字一致，说明原报告的数值链可独立重跑；
2. **p 值 bug**：实验 3 的 `T vs R` p=1.7985/1.5214（>1），原报告同样存在；建议原报告修订为"p 值实现异常，按 t/d 判 NULL"；
3. **全部是数值代理**：占据谱/角占据谱不是 MPS 张量纠缠熵，也不是 Hodge 证明；
4. **主系统零写入**：报告输出已改到本目录。

## 7. 复现命令

```powershell
cd D:\数学研究\certs\hodge_replication\src
python k3_delsarte_occupancy_spectrum.py
python k3_delsarte_transc_projection_occupancy.py
python k3_delsarte_occupancy_scan.py
python cy4_symmetry_breaking_entanglement.py
```

## 8. 校验

| 文件 | SHA256 |
|---|---|
| report_exp2.md | `47b6dd84…f50086` |
| report_exp3.md | `37cf34d1…cc14f` |
| report_cscan.md | `47737325…03721` |
| report_exp4.md | `b8dedfd3…c66c8f` |
| exp2_stdout.txt | `704b20e5…103c3e` |
| exp3_stdout.txt | `51ce02cc…46eaf3` |
| cscan_stdout.txt | `8b879cb4…cd5101` |
| exp4_stdout.txt | `74bb8c38…b4172f` |

（`src/math_foundations/` 与主系统一致，目录指纹见 `MANIFEST.md`。）
