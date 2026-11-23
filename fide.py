"""Fractional Volterra integro-differential equations, Section VI-D:
    CD^alpha y(t) = F(y(t)) + int_0^t K(t,s) y(s) ds + g(t),  y(0) = y0,  t in [0,1].
Discretization (scheme): L1 for CD^alpha (uniform or nonuniform mesh), composite
trapezoidal rule for the Volterra term, scalar Newton iteration for y_n with
initial guess y_{n-1} and stopping rule |dY| < 1e-15 (1 + |Y|), at most 30
iterations. Manufactured forcing terms g(t) are listed in PROBLEMS (eqs. in the
manuscript); E_{a,b} is the two-parameter Mittag-Leffler function.
"""
import csv, json
from math import gamma
import numpy as np
import l1core as L

TOL, MAXIT = 1e-15, 30
ml = L.ml


def problem(p, a):
    """Returns y_exact(t), F, dF, K (or None), g(t), CDy_exact(t), Int_exact(t)."""
    if p == "P1":
        y = lambda t: np.exp(t) - 1.0
        cap = lambda t: t ** (1 - a) * ml(1.0, 2 - a, t)
        intg = lambda t: np.exp(t) - 1.0 - t - 0.5 * t ** 2
        F, dF, K = (lambda v: -v), (lambda v: -1.0), (lambda tn, s: tn - s)
    elif p == "P2":
        y = lambda t: np.exp(-t)
        cap = lambda t: -t ** (1 - a) * ml(1.0, 2 - a, -t)
        intg = lambda t: t * np.exp(-t)
        F, dF, K = (lambda v: -v), (lambda v: -1.0), (lambda tn, s: np.exp(-(tn - s)))
    elif p == "P3":
        y = lambda t: np.exp(-t) + 0.5 * t ** 2
        cap = lambda t: -t ** (1 - a) * ml(1.0, 2 - a, -t) + t ** (2 - a) / gamma(3 - a)
        intg = lambda t: t * np.exp(-t) + 0.5 * t ** 2 - t + 1.0 - np.exp(-t)
        F, dF, K = (lambda v: -v ** 2), (lambda v: -2.0 * v), (lambda tn, s: np.exp(-(tn - s)))
    elif p == "P4":
        y = lambda t: ml(a, 1.0, -np.power(t, a))
        cap = lambda t: -ml(a, 1.0, -np.power(t, a))
        intg = lambda t: 0.0 * t
        F, dF, K = (lambda v: -v), (lambda v: -1.0), None
    g = lambda t: cap(t) - F(y(t)) - intg(t)
    return y, F, dF, K, g, cap, intg


def solve(p, a, t):
    """Solve on mesh t (uniform or not). Returns errors and Newton statistics."""
    y_ex, F, dF, K, g, cap, intg = problem(p, a)
    t = np.asarray(t, dtype=float)
    N = len(t) - 1
    uniform = np.allclose(np.diff(t), t[1] - t[0], rtol=1e-12, atol=0)
    yv = np.zeros(N + 1); yv[0] = y_ex(np.array([0.0]))[0]
    gv = g(t); gv[0] = 0.0
    its, dmin = [], np.inf
    for n in range(1, N + 1):
        C = (L.L1_coeffs_uniform(n, t[1] - t[0], a) if uniform
             else L.L1_coeffs_nonuniform(t[:n + 1], a))
        rhs = gv[n] - C[:n] @ yv[:n]
        kk = 0.0
        if K is not None:
            hj = np.diff(t[:n + 1])
            q = np.zeros(n + 1); q[:-1] += 0.5 * hj; q[1:] += 0.5 * hj   # trapezoid weights
            Kv = K(t[n], t[:n + 1])
            rhs += q[:n] @ (Kv[:n] * yv[:n])
            kk = q[n] * Kv[n]
        Y, k = yv[n - 1], 0
        for k in range(1, MAXIT + 1):
            R = C[n] * Y - F(Y) - kk * Y - rhs
            dR = C[n] - dF(Y) - kk
            dmin = min(dmin, abs(dR))
            dY = R / dR
            Y -= dY
            if abs(dY) < TOL * (1.0 + abs(Y)):
                break
        its.append(k)
        yv[n] = Y
    err = np.abs(yv - y_ex(t))
    return dict(maxerr=float(err[1:].max()), its_max=int(max(its)), its_mean=float(np.mean(its)),
                min_newton_deriv=float(dmin))


def consistency(p, a, t):
    """Truncation errors of the two discretizations at the exact solution:
    tau_L1 = max_n |CD y(t_n) - sum_b C_b y(t_b)|,
    tau_Q  = max_n |int_0^{t_n} K y - trapezoid|."""
    y_ex, F, dF, K, g, cap, intg = problem(p, a)
    t = np.asarray(t, float); N = len(t) - 1; yv = y_ex(t)
    tl, tq = 0.0, 0.0
    for n in range(1, N + 1):
        C = L.L1_coeffs_nonuniform(t[:n + 1], a)
        tl = max(tl, abs(C @ yv[:n + 1] - cap(t[n:n + 1])[0]))
        if K is not None:
            hj = np.diff(t[:n + 1]); q = np.zeros(n + 1); q[:-1] += 0.5 * hj; q[1:] += 0.5 * hj
            tq = max(tq, abs(q @ (K(t[n], t[:n + 1]) * yv[:n + 1]) - intg(t[n:n + 1])[0]))
    return tl, tq


if __name__ == "__main__":
    Ns = [16, 64, 256, 1024, 4096]
    out = []
    for p in ["P1", "P2", "P3", "P4"]:
        for a in [0.2, 0.4]:
            prev = None
            for N in Ns:
                r = solve(p, a, L.uniform_mesh(N))
                eoc = None if prev is None else np.log(prev / r["maxerr"]) / np.log(4)
                tl, tq = consistency(p, a, L.uniform_mesh(N)) if N <= 1024 else (np.nan, np.nan)
                out.append(dict(problem=p, mesh="uniform", alpha=a, N=N, **r, eoc=eoc,
                                tau_L1=tl, tau_Q=tq))
                print(p, "uniform", a, N, f"{r['maxerr']:.3e}", eoc and f"{eoc:.3f}",
                      f"its max {r['its_max']} mean {r['its_mean']:.2f}", f"tauL1 {tl:.2e} tauQ {tq:.2e}")
                prev = r["maxerr"]
    # P4 on graded meshes t_j = (j/N)^r, r = (2-alpha)/alpha
    for a in [0.2, 0.4]:
        prev = None
        rr = (2 - a) / a
        for N in Ns:
            r = solve("P4", a, L.graded_mesh(N, rr))
            eoc = None if prev is None else np.log(prev / r["maxerr"]) / np.log(4)
            out.append(dict(problem="P4", mesh=f"graded r={rr:g}", alpha=a, N=N, **r, eoc=eoc,
                            tau_L1=np.nan, tau_Q=np.nan))
            print("P4 graded", a, N, f"{r['maxerr']:.3e}", eoc and f"{eoc:.3f}")
            prev = r["maxerr"]
    with open("results/table_fide.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
