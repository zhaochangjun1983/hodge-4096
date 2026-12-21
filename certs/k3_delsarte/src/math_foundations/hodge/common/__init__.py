# -*- coding: utf-8 -*-
"""
Hodge 猜想数值研究 — 公共模块
==============================

统一基类:
    DiscreteExteriorCalculus  — DEC 通用基类 (cy3/cy4 继承)
    FiniteFieldVariety        — 有限域引擎通用基类 (k3/cy3/cy4 继承)
    MPSBase                   — MPS 张量网络通用基类
    ExtField                  — 有限扩域算术
"""

from .dec_base import DiscreteExteriorCalculus
from .finite_field_base import FiniteFieldVariety
from .mps_base import MPSBase
from .ext_field import ExtField

__all__ = [
    'DiscreteExteriorCalculus',
    'FiniteFieldVariety',
    'MPSBase',
    'ExtField',
]
