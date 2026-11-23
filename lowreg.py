"""Table (low regularity) and Fig. fig_lowreg: L1 error at t=1 for
phi_gamma(t) = (1-t)^gamma, gamma > 1/2, with
  exact value  CD phi_gamma(1) = -gamma / (Gamma(1-alpha) (gamma-alpha)),
  ||phi_gamma'||_{L2(0,1)} = gamma / sqrt(2 gamma - 1).
Reported: least-squares slope of log(err) vs log(h) on a fitting window,
its standard error, the range of local slopes in the window, the predicted
rate gamma-alpha, and max over all N of err / (sqrt(kappa_{1,N}) h^{1/2-alpha}
||phi'||), the ratio of the error to the guaranteed bound (Corollary 2)."""
import csv
from math import gamma, sqrt
import numpy as np
import l1core as L

Ns = 2 ** np.arange(4, 17)            # 16 ... 65536
window = Ns >= 2 ** 10                 # fitting window N = 1024 ... 65536
rows, curves = [], {}
import mpmath as mp


def kappa_table(a, Nmax):
    # cumulative kappa_{1,n}, n = 1..Nmax, in 40-digit arithmetic
    mp.mp.dps = 40
    am = mp.mpf(a)
    g2 = mp.gamma(1 - am) ** 2
    out, s = [0.0], mp.mpf(0)
    for k in range(Nmax):
        s += L.V_k(k, am)
        out.append(float(s / g2))
    return out


for a in [0.2, 0.3, 0.4]:
    KT = kappa_table(a, int(Ns[-1]))
    for g in [0.55, 0.6, 0.75, 0.9, 1.25]:
        exact = -g / (gamma(1 - a) * (g - a))
        nphi = g / sqrt(2 * g - 1)
        err, ratio = [], []
        for N in Ns:
            h = 1.0 / N
            t = h * np.arange(N + 1)
            C = L.L1_coeffs_uniform(N, h, a)
            e = abs(C @ (1 - t) ** g - exact)
            err.append(e)
            bound = sqrt(KT[N]) * h ** (0.5 - a) * nphi
            ratio.append(e / bound)
        err = np.array(err)
        x, y = np.log(1.0 / Ns[window]), np.log(err[window])
        A = np.vstack([x, np.ones_like(x)]).T
        coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        se = sqrt(resid @ resid / (len(x) - 2) / ((x - x.mean()) @ (x - x.mean())))
        loc = np.log2(err[:-1] / err[1:])[window[1:]]
        rows.append(dict(alpha=a, gamma=g, predicted=g - a, fitted=coef[0], stderr=se,
                         local_min=loc.min(), local_max=loc.max(), max_ratio=max(ratio),
                         err_N65536=err[-1]))
        curves[(a, g)] = err
        print(f"a={a} g={g}: pred {g-a:.2f} fit {coef[0]:.5f}+-{se:.1e} "
              f"local [{loc.min():.5f},{loc.max():.5f}] max err/bound {max(ratio):.3f} at N={Ns[int(np.argmax(ratio))]}")
with open("results/table_lowreg.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
np.savez("results/lowreg_curves.npz", Ns=Ns, **{f"a{a}_g{g}": v for (a, g), v in curves.items()})

# smooth functions: observed order at N = 2048 (from N = 1024)
for a in [0.3]:
    for name, f, df in [("(1-t)^3", lambda t: (1 - t) ** 3, None), ("(1-t)^2", lambda t: (1 - t) ** 2, None),
                        ("exp(t)", np.exp, None)]:
        ex = {"(1-t)^3": -3 / (gamma(1 - a) * (3 - a)), "(1-t)^2": -2 / (gamma(1 - a) * (2 - a)),
              "exp(t)": float(mp.exp(1) * mp.gammainc(1 - a, 0, 1) / mp.gamma(1 - a))}[name]
        e = []
        for N in [1024, 2048]:
            h = 1.0 / N; t = h * np.arange(N + 1)
            e.append(abs(L.L1_coeffs_uniform(N, h, a) @ f(t) - ex))
        print(f"smooth {name}: order at N=2048: {np.log2(e[0]/e[1]):.3f}")
