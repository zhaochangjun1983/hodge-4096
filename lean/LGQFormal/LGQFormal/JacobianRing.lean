import Std

/-!
  G3 · Jacobian 环维数（PROOF_DEBT G3 的最小可证版本，不依赖 mathlib）

  R = ℂ[x₀,…,x₅] / (x₀⁴,…,x₅⁴)，每个变量次数 0..3。
  dim R_k = 把 k 拆成 6 个 0..3 的整数之和的方案数。
  目标：dim R₄ = 120，dim R₉ = 580，dim R₁₄ = 120，Σ_k dim R_k = 4⁶ = 4096。

  实测（2026-12-21，云主机 Linux，Lean 4.38.0-rc2）：
    lake build 通过；`#print axioms` 对 dim_R4 / sum_dims 均返回
    "does not depend on any axioms"（纯内核判定，未使用 native_decide）。
-/

namespace LGQFormal

/-- `ways v k`：把 k 分成 v 个 0..3 的和的方案数（即 v 个变量、总次数 k 的单项式个数）。 -/
def ways : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | v + 1, k => ((List.range 4).map (fun d => if d ≤ k then ways v (k - d) else 0)).sum

/-- dim R_k（六个变量）。 -/
def dimR (k : Nat) : Nat := ways 6 k

theorem dim_R4  : dimR 4  = 120 := by decide
theorem dim_R9  : dimR 9  = 580 := by decide
theorem dim_R14 : dimR 14 = 120 := by decide

/-- 各次数维数之和 = 4⁶ = 4096（次数最大 18）。 -/
theorem sum_dims : ((List.range 19).map dimR).sum = 4096 := by decide

/-- 0 次分量平凡为 1（常数多项式）。 -/
theorem dim_R0 : dimR 0 = 1 := by decide

end LGQFormal
