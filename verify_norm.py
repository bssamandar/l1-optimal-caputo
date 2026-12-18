"""Table 1 of the revised manuscript: independent verification of the exact
worst-case error (norm of the error functional) on uniform, graded and random
meshes.

For each case three independent quantities are computed:
 (A) ||l||  from the closed-form expression (nonunif_norm) of Theorem 2,
     evaluated with exact cell integrals in 40-digit arithmetic;
 (B) the coefficients obtained by solving the dense discrete Wiener-Hopf
     system (WH1)-(WH2) of Sobolev's method in double precision, compared with
     the closed-form L1 weights, and the norm from the quadratic form
     (quadform) evaluated with these coefficients;
 (C) the extremal function phi_ext(t) = int_0^t K(y) dy is built and the ratio
     (l, phi_ext) / ||phi_ext'||_{L2} is evaluated directly from the
     definitions: the Caputo integral (caputo) at t_n, the nodal sum
     sum_b C_b phi_ext(t_b) and ||phi_ext'|| are all computed by adaptive
     tanh-sinh quadrature (mpmath) after the change of variables u = v^p,
     p = 1/(1-2 alpha), which removes the endpoint singularity, without using the variance formula or any
     closed-form cell integral.
(C) shares with (A) only the coefficients C_b; it therefore checks that the
closed form equals the worst-case error and that this error is attained.
"""
import csv
import numpy as np
import mpmath as mp
import l1core as L

mp.mp.dps = 40


def extremal_ratio(t, a, C):
    a = mp.mpf(a)
    t = [mp.mpf(repr(float(x))) for x in t]
    n = len(t) - 1
    tn = t[-1]
    g = mp.gamma(1 - a)
    c = [mp.fsum(mp.mpf(repr(float(x))) for x in C[j:]) for j in range(1, n + 1)]
    # integrate in u = t_n - y so that the singularity sits at u = 0 exactly
    def K(u, j):                       # Peano kernel on cell I_j as function of u
        return u ** (-a) / g - c[j - 1]
    p = 1 / (1 - 2 * a)                # u = v^p removes the endpoint singularity

    def cell(f, j):                    # int over I_j of f(u) du, u in [tn-t_j, tn-t_{j-1}]
        lo, hi = (tn - t[j]) ** (1 / p), (tn - t[j - 1]) ** (1 / p)
        return mp.quad(lambda v: f(v ** p, j) * p * v ** (p - 1), [lo, hi])
    IK = [cell(K, j) for j in range(1, n + 1)]            # int_{I_j} K
    IK2 = [cell(lambda u, j: K(u, j) ** 2, j) for j in range(1, n + 1)]
    IwK = [cell(lambda u, j: u ** (-a) / g * K(u, j), j) for j in range(1, n + 1)]
    phi = [mp.mpf(0)]
    for j in range(n):
        phi.append(phi[-1] + IK[j])                         # phi_ext(t_beta)
    caputo = mp.fsum(IwK)                                   # CD phi_ext(t_n)
    nodal = mp.fsum(mp.mpf(repr(float(C[b]))) * phi[b] for b in range(n + 1))
    nrm = mp.sqrt(mp.fsum(IK2))
    return (caputo - nodal) / nrm


cases = []
for a in [0.1, 0.3, 0.45]:
    for name, t in [("uniform", L.uniform_mesh(8)), ("uniform", L.uniform_mesh(64)),
                    ("graded r=2", L.graded_mesh(8, 2.0)), ("graded r=2", L.graded_mesh(64, 2.0)),
                    ("graded r=(2-a)/a", L.graded_mesh(16, (2 - a) / a)),
                    ("random", L.random_mesh(16, seed=2026))]:
        cases.append((name, len(t) - 1, a, t))

rows = []
for name, n, a, t in cases:
    C = L.L1_coeffs_nonuniform(t, a)
    nA = mp.sqrt(L.norm2_closed_form(t, a))
    Cwh, p0, cond_double = L.wiener_hopf_solve(t, a)
    dWH = np.max(np.abs(Cwh - C)) / np.max(np.abs(C))
    # high-precision check: 60-digit solve and spectral condition number
    Cmp, cond = L.wiener_hopf_mp(t, a, dps=60)
    Cex = L.L1_coeffs_nonuniform_mp(t, a, dps=60)
    with mp.workdps(60):
        dWH_mp = float(max(abs(x - y) for x, y in zip(Cmp, Cex)) / max(abs(y) for y in Cex))
    cond = float(cond)
    nB = np.sqrt(L.norm2_quadform(t, a, Cwh))
    nC = extremal_ratio(t, a, C)
    rB = abs(nB - float(nA)) / float(nA)
    rC = float(abs(nC - nA) / nA)
    rows.append(dict(mesh=name, n=n, alpha=a, norm=float(nA), coef_WH_reldiff=dWH,
                     cond_WH=cond, cond_WH_double=float(cond_double), coef_WH_mp_reldiff=dWH_mp, norm_quadform_reldiff=rB, extremal_ratio=float(nC),
                     extremal_reldiff=rC))
    print(f"{name:18s} n={n:3d} a={a:4.2f} ||l||={float(nA):.10e}  WHcoef {dWH:.1e} "
          f"(cond {cond:.1e}, 60-digit solve {dWH_mp:.1e})  quadform {rB:.1e}  extremal {rC:.1e}")

# Uniform-mesh check of Theorem 3: kappa_{1,n} h^{1-2a} vs closed form
worst = 0.0
for a in [0.1, 0.25, 0.4, 0.49]:
    for n in [1, 2, 5, 10, 50, 100]:
        t = L.uniform_mesh(n)
        h = 1.0 / n
        v = L.kappa_1n(n, a) * mp.mpf(h) ** (1 - 2 * a)
        worst = max(worst, float(abs(v - L.norm2_closed_form(t, a)) / v))
print("Theorem 3 variance formula vs closed form (Thm 2), max rel diff:", worst)

# perturbation test: no admissible coefficient vector does better
rng = np.random.default_rng(7)
mind = np.inf
for a in [0.1, 0.3, 0.45]:
    for t in [L.uniform_mesh(16), L.graded_mesh(16, 2.0)]:
        C = L.L1_coeffs_nonuniform(t, a)
        n0 = L.norm2_closed_form(t, a)
        for _ in range(200):
            dC = rng.standard_normal(len(C)); dC -= dC.mean()
            dC *= 1e-3 * np.max(np.abs(C)) * rng.uniform(0.01, 1)
            mind = min(mind, float(L.norm2_closed_form(t, a, C + dC) - n0))
print("min increase of ||l||^2 over 1200 random admissible perturbations:", mind)

with open("results/table1_norm_verification.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
with open("results/table1_extra.txt", "w") as f:
    f.write(f"theorem3_vs_closed_form_max_reldiff {worst:.3e}\n")
    f.write(f"perturbation_min_increase {mind:.3e}\n")
