# Optimality of the L1 scheme for the Caputo derivative in Sobolev spaces

Code and data for

> S. S. Babaev and S. O. Mirzoeva, "Optimality of the L1 Scheme for the Caputo
> Derivative in Sobolev Spaces: Sharp Error Constants and Nonuniform Mesh
> Generalization," submitted to *IEEE Access*, 2026.

Every table and figure of the paper is produced by the scripts below; the raw
numbers are stored as CSV files in `results/`.

## Quick start

```bash
python -m pip install -r requirements.txt
python run_all.py          # about 2 minutes on a laptop
```

## Files

| Script | Produces | Paper |
|---|---|---|
| `l1core.py` | L1 weights (uniform, nonuniform), closed-form error norm, Sobolev's Wiener–Hopf system, constants κ | Thms 1–4, Sec. IV |
| `verify_norm.py` | `results/table1_norm_verification.csv`, `results/table1_extra.txt` | Table 1 |
| `kappa_constants.py` | `results/table2_kappa.csv`, `results/kappa_gaps_dense.csv`, `results/kappa_limits.txt` | Table 2, Thm 4(d,e), Sec. VI-B |
| `lowreg.py` | `results/table_lowreg.csv`, `results/lowreg_curves.npz` | Table 3 |
| `fide.py` | `results/table_fide.csv` | Tables 4–5 |
| `mk_tables.py` | LaTeX bodies `results/tab_*_body.tex` | Tables 1, 3–5 |
| `figures.py` | `figures/fig_peano.pdf`, `fig_kappa.pdf`, `fig_lowreg.pdf`, `fig_ide.pdf` | Figs. 1–4 |

## Independence of the verification (Table 1)

* **(A)** exact worst-case error from the closed form of Theorem 2, with exact
  cell integrals in 40-digit arithmetic;
* **(B)** coefficients from the dense discrete Wiener–Hopf system of Sobolev's
  method (Section IV), solved in double precision, with its condition number;
* **(C)** error of the extremal function computed **from the definitions only**:
  the Caputo integral at `t_n`, the nodal values and the seminorm are evaluated
  by adaptive tanh-sinh quadrature (mpmath, 40 digits) after the substitution
  `t_n - y = v^(1/(1-2α))`, which removes the endpoint singularity. No variance
  formula or closed-form cell integral is used.

(C) shares only the coefficients with (A), so their agreement (to about 29
digits) checks both the closed form and the attainment of the bound.

## Numerical details

* Constants κ₁(α): series tail summed by the Levin transformation
  (`mpmath.nsum(method="levin")`), cross-checked against direct summation of
  10⁵ terms plus the asymptotic tail α²/12·ζ(2α+2, M+½) (12-digit agreement).
* Nonuniform L1 weights use the cancellation-free form
  `a^(1-α)·(-expm1((1-α)·log1p(-h/a)))`.
* FIDE solver: L1 + composite trapezoidal rule, Newton with initial guess
  `y_{n-1}`, stop when `|Δy| < 1e-15 (1 + |y|)`, at most 30 iterations.
  Mittag-Leffler functions by their power series (120 terms, |z| ≤ 1).

* Table 1, column "cond": spectral condition number of the Wiener–Hopf
  system, computed in 60-digit arithmetic (`l1core.wiener_hopf_mp`). The
  same routine solves the system in 60 digits; for the strongly graded case
  α = 0.1, r = 19 (condition number 7.7·10²³) this reproduces the closed-form
  weights to about 2·10⁻⁴⁰, while the double-precision solve has no correct
  digits.
* `revision_checks.py` reproduces the numbers added in the final revision:
  the last-cell share of the squared error norm, the truncation bound for
  κ₁(α), the tail-sum identity behind the nonsingularity of the Wiener–Hopf
  system, and the growth of E_N(γ, α) below, at and above γ = 2 + α.

## Software versions used for the paper

Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1, Matplotlib 3.11.2.

## License

MIT (see `LICENSE`).
