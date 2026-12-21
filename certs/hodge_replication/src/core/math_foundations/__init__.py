# -*- coding: utf-8 -*-
"""
数学基础层 (Mathematical Foundations)
=====================================

元数学公理层的核心模块，存放系统性数学分析的严格证明与框架。

子模块：
- rh_geometric_framework: 黎曼猜想的紧致圆周几何等价框架
    · 圆周紧致刚性引理（严格证明）
    · 素数定理的纯几何证明
    · RH ⟺ 收缩弧密度偏差控制（定理5.1完整证明）
    · 计算验证工具

- extended_verification: 深度数值验证扩展
    · 显式公式桥梁（傅里叶系数⟷零点数值对应）
    · Montgomery 对关联函数
    · ψ(x) 误差项精细分析
    · 收缩弧常数 K(C) 的精确估计

- lattice_rh_bridge: 晶格-RH 桥接模块
    · 方案A: 用N维纠缠熵推导K常数（中心荷→几何因子）
    · 方案B: 用MPS张量网络验证Montgomery对关联
    · 方案C: 用混合推理搜索RH反例
    · 与系统时空纠缠工具深度整合

数值发现摘要（π(10⁸) 大规模验证）：
    · |μ̂_T(k)| ~ 1/k 衰减，跨4个数量级稳定（结构性低频偏好）
    · K(1.0) 渐近收敛至 0.25（推测精确值为 1/4）
      - T=7: 0.292 → T=18: 0.251，单调递减
      - 最后4值 [0.266, 0.258, 0.253, 0.251] 收敛趋势明确
    · |ψ(x)-x| / Schoenfeld界 → 0（x=10⁷时仅8%）
    · 结构因子 S(α) 呈指数型衰减（支持 GUE 对关联猜想）
    · 傅里叶系数在 x∈[10⁴, 10⁸] 上变化 <8%（内在结构，非有限尺寸效应）
    · sup k*|μ̂_T(k)| 有界 (~0.93), 增长率仅 0.063/ln(T)
    · 收缩弧 Fourier 绝对值界对 C≤1 已给出 ratio<0.5
    · 相位残差有强结构 (std~0.18 vs 均匀1.81), 非随机消去

证明攻击路线图（v3 修正策略）：
    Phase 1: 一致 O(1/k) 界 → Vaughan 恒等式 + 大筛法
    Phase 2: 绝对值 Fourier 界 → 覆盖 C≤1 (ratio<0.5)
    Phase 3: 相位消去机制 → 处理 C>1 的剩余范围
    Phase 4: 综合 → Delta(T,C)=O(lnT/T) → RH

独立分析模块（可直接运行）：
    - k_constant_analysis: K 常数深度分析 (π(10⁸) 验证)
    - large_scale_verification: 大规模数值验证
    - rh_proof_roadmap: 证明路线图 (12步追踪)
    - shrinking_window_analysis: 收缩窗口精细化分析
    - proof_attack_plan: 证明攻击计划 v1 (Weil 显式公式分解)
    - proof_attack_v2: 证明攻击 v2 (一致界验证)
    - proof_attack_v3: 证明攻击 v3 (完整分阶段策略)

设计原则：
- 所有证明严格基于 ZFC 公理体系
- 每个引理/定理标注依赖关系
- 提供计算验证代码辅助直觉
"""

from .rh_geometric_framework import (
    RHGeometricFramework,
    PrimePhaseMeasure,
    CircleRigidityLemma,
    ShrinkingArcDensity,
    RHGeometricEquivalence,
)

from .extended_verification import (
    ExplicitFormulaBridge,
    MontgomeryPairCorrelation,
    PsiErrorAnalysis,
    ShrinkingArcRefinement,
    ZeroVerification,
    run_full_verification,
)

from .lattice_rh_bridge import (
    EntropyToKBridge,
    PrimeMPSBridge,
    RHCounterexampleSearch,
    LatticeRHBridge,
    create_bridge,
    quick_verify,
)

__all__ = [
    "RHGeometricFramework",
    "PrimePhaseMeasure",
    "CircleRigidityLemma",
    "ShrinkingArcDensity",
    "RHGeometricEquivalence",
    "ExplicitFormulaBridge",
    "MontgomeryPairCorrelation",
    "PsiErrorAnalysis",
    "ShrinkingArcRefinement",
    "ZeroVerification",
    "run_full_verification",
    "EntropyToKBridge",
    "PrimeMPSBridge",
    "RHCounterexampleSearch",
    "LatticeRHBridge",
    "create_bridge",
    "quick_verify",
]
