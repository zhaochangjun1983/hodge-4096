# -*- coding: utf-8 -*-
"""
Picard-Fuchs 方程数值积分: K3 曲面周期计算
==========================================

作者: 元图V7 数学基础层

核心数学:
    K3 曲面的周期不能像环面直接写 Omega,
    需要数值求解 Picard-Fuchs 常微分方程。
    
    对 Fermat K3 x^4+y^4+z^4+w^4=0:
        全纯 2-形式 Omega = Res(dx^dy^dz / (x^4+y^4+z^4+w^4))
        周期: Omega_i = integral_{gamma_i} Omega
    
    Picard-Fuchs 方程:
        描述周期随模参数 t 的变化
        d Omega / dt = A(t) * Omega (矩阵 ODE)
    
    数值方法:
        1. 在模空间参数 t 处求解 PF 方程
        2. 沿周期环路 gamma_i 积分
        3. 得到周期矩阵 Omega(t)

参考文献:
    [Huy] Huybrechts, Lectures on K3 Surfaces, Ch. 6
    [Mor] Morrison, Picard-Fuchs equations for periods of K3 surfaces
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
import logging
import math
from scipy.integrate import solve_ivp

logger = logging.getLogger("MathFoundations.Hodge.K3.PicardFuchs")


class PicardFuchsSolver:
    """
    Picard-Fuchs 方程的数值求解器。
    
    对单参数 K3 族 X_t:
        PF 方程: d^2 y/dt^2 + p(t) dy/dt + q(t) y = 0
    
    对 Fermat K3 的四参数形变:
        x^4 + y^4 + z^4 + w^4 = t * x*y*z*w
    
    周期 Omega(t) 满足二阶线性 ODE。
    
    与 Abelian 簇的对比:
        Abelian: Omega = [I, tau], 直接计算
        K3: Omega(t) 需数值求解 PF 方程
    """
    
    def __init__(self, pf_coefficients: Optional[Tuple] = None):
        """
        Args:
            pf_coefficients: (p(t), q(t)) PF 方程系数函数
                            默认使用 Fermat K3 的简化 PF 方程
        """
        if pf_coefficients is None:
            # Fermat K3 简化 PF 方程:
            # t(1-t) y'' + (1-2t) y' - (1/4) y = 0
            # (超几何方程 2F1(1/2, 1/2; 1; t))
            self.p_func = lambda t: (1 - 2*t) / (t * (1 - t) + 1e-30)
            self.q_func = lambda t: -0.25 / (t * (1 - t) + 1e-30)
        else:
            self.p_func, self.q_func = pf_coefficients
    
    def solve_period(self, t_values: np.ndarray,
                      initial_conditions: Tuple[float, float] = (1.0, 0.0)
                      ) -> Tuple[np.ndarray, np.ndarray]:
        """
        求解 PF 方程, 得到周期 Omega(t)。
        
        方程: y'' + p(t) y' + q(t) y = 0
        化为系统: [y, y']' = [y', -p*y' - q*y]
        
        Args:
            t_values: 模参数值列表
            initial_conditions: (y(t0), y'(t0)) 初始条件
        
        Returns:
            (y_values, dy_values): 周期及其导数
        """
        def ode_system(t, state):
            y, dy = state
            ddy = -self.p_func(t) * dy - self.q_func(t) * y
            return [dy, ddy]
        
        t0 = t_values[0]
        result = solve_ivp(
            ode_system,
            [t0, t_values[-1]],
            list(initial_conditions),
            t_eval=t_values,
            method='RK45',
            rtol=1e-10,
            atol=1e-12,
        )
        
        y_values = result.y[0]
        dy_values = result.y[1]
        
        return y_values, dy_values
    
    def compute_period_matrix(self, t: float,
                                n_cycles: int = 2
                                ) -> np.ndarray:
        """
        在参数 t 处计算周期矩阵。
        
        对 K3: 需要 22 个周期 (b_2 = 22)
        简化: 计算前 n_cycles 个独立周期
        
        周期矩阵 Omega 的形状:
            对 K3: Omega in C^{22} (周期向量)
            Hodge 分解: Omega = Omega^{2,0} + Omega^{1,1} + Omega^{0,2}
        
        Args:
            t: 模参数
            n_cycles: 独立周期数
        
        Returns:
            周期矩阵 (n_cycles, 2)
        """
        # 从 t=0.01 积分到 t
        t_values = np.linspace(0.01, t, 100)
        
        periods = []
        for i in range(n_cycles):
            # 不同初始条件对应不同周期
            ic = (1.0 if i == 0 else 0.0,
                  0.0 if i == 0 else 1.0)
            y, dy = self.solve_period(t_values, ic)
            periods.append([y[-1], dy[-1]])
        
        return np.array(periods)
    
    def hodge_decomposition_at_t(self, t: float) -> Dict:
        """
        在参数 t 处计算 Hodge 分解。
        
        对 K3:
            H^{2,0}: 由全纯 2-形式 Omega(t) 生成 (dim=1)
            H^{1,1}: 20 维 (与 t 有关的具体表示)
            H^{0,2}: conj(H^{2,0}) (dim=1)
        
        数值方法:
            1. 求解 PF 方程得到 Omega(t)
            2. Omega(t) 张成 H^{2,0}
            3. H^{1,1} = Omega(t)^{perp} cap H^2
        
        Args:
            t: 模参数
        
        Returns:
            Hodge 分解结果
        """
        # 计算周期
        period_matrix = self.compute_period_matrix(t, n_cycles=2)
        
        # Omega^{2,0} = 第一个周期 (全纯 2-形式)
        omega_20 = period_matrix[0]
        
        # H^{1,1} 维度 = 20 (固定)
        # 但具体表示随 t 变化
        
        return {
            't': t,
            'omega_20': omega_20,
            'h20_dim': 1,
            'h11_dim': 20,
            'h02_dim': 1,
            'total': 22,
            'period_matrix': period_matrix,
        }


class K3ModuliSpace:
    """
    K3 曲面的模空间探索。
    
    K3 的模空间是 20 维 (h^{1,1} - 2 = 18 维, 加上 Kähler 和复结构参数)。
    
    单参数族: Fermat 形变
        x^4 + y^4 + z^4 + w^4 = t * xyzw
    
    多参数族: 一般四次曲面形变
    
    目标:
        在不同模参数下计算周期矩阵,
        观测 Hodge 分解的连续形变规律。
    """
    
    def __init__(self):
        self.pf_solver = PicardFuchsSolver()
    
    def scan_moduli_parameter(self, t_range: np.ndarray) -> List[Dict]:
        """
        扫描模参数 t, 计算各处的周期和 Hodge 分解。
        
        Args:
            t_range: 模参数范围
        
        Returns:
            各参数处的结果列表
        """
        results = []
        for t in t_range:
            decomp = self.pf_solver.hodge_decomposition_at_t(t)
            results.append(decomp)
        
        return results
    
    def period_variation(self, t_range: np.ndarray) -> Dict:
        """
        分析周期随模参数的变化。
        
        观测:
            |Omega(t)| 的变化率
            Hodge 角 (Omega^{2,0} 与 NS 格的夹角)
        
        Args:
            t_range: 模参数范围
        
        Returns:
            变化分析结果
        """
        results = self.scan_moduli_parameter(t_range)
        
        periods = np.array([r['omega_20'] for r in results])
        norms = np.linalg.norm(periods, axis=1)
        
        # 变化率
        if len(norms) > 1:
            dt = t_range[1:] - t_range[:-1]
            dnorm = norms[1:] - norms[:-1]
            rates = dnorm / (dt + 1e-30)
        else:
            rates = np.array([0.0])
        
        return {
            't_range': t_range,
            'period_norms': norms,
            'variation_rates': rates,
            'max_variation': float(np.max(np.abs(rates))),
            'min_norm': float(np.min(norms)),
            'max_norm': float(np.max(norms)),
        }


def test_picard_fuchs():
    """Picard-Fuchs 测试。"""
    print("=" * 60)
    print("Picard-Fuchs Equation Tests")
    print("=" * 60)
    
    # Test 1: PF solver
    print("\n[Test 1] PF Equation Solver")
    pf = PicardFuchsSolver()
    
    t_values = np.linspace(0.01, 0.5, 50)
    y, dy = pf.solve_period(t_values)
    print(f"  t range: [{t_values[0]:.3f}, {t_values[-1]:.3f}]")
    print(f"  y(0.01) = {y[0]:.6f}, y(0.5) = {y[-1]:.6f}")
    print(f"  y'(0.01) = {dy[0]:.6f}, y'(0.5) = {dy[-1]:.6f}")
    
    # Test 2: Period matrix
    print("\n[Test 2] Period Matrix at t=0.3")
    pm = pf.compute_period_matrix(0.3, n_cycles=2)
    print(f"  Period matrix shape: {pm.shape}")
    print(f"  Period 1: {pm[0]}")
    print(f"  Period 2: {pm[1]}")
    
    # Test 3: Hodge decomposition
    print("\n[Test 3] Hodge Decomposition at t=0.3")
    decomp = pf.hodge_decomposition_at_t(0.3)
    print(f"  h^{{2,0}}={decomp['h20_dim']}, "
          f"h^{{1,1}}={decomp['h11_dim']}, "
          f"h^{{0,2}}={decomp['h02_dim']}")
    print(f"  Omega^{{2,0}} = {decomp['omega_20']}")
    
    # Test 4: Moduli space scan
    print("\n[Test 4] Moduli Space Scan")
    moduli = K3ModuliSpace()
    t_scan = np.linspace(0.05, 0.8, 10)
    variation = moduli.period_variation(t_scan)
    print(f"  Period norms range: [{variation['min_norm']:.4f}, {variation['max_norm']:.4f}]")
    print(f"  Max variation rate: {variation['max_variation']:.6f}")
    
    print("\n" + "=" * 60)
    print("All PF tests completed")
    print("=" * 60)


if __name__ == "__main__":
    test_picard_fuchs()
