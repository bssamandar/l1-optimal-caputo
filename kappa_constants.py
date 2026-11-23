"""Table 2 and the dense-grid study of Section VI-B / Theorem 4(e):
kappa_{1,1}, kappa_1 (exact series (28), 40 digits, Levin-type acceleration via
mpmath.nsum) and the upper bound (29); relative gaps eps_+ and eps_- on 228
values of alpha; the alpha -> 0+ constant S and the limits of the gaps."""
import csv
import numpy as np
import mpmath as mp
import l1core as L

mp.mp.dps = 40

with open("results/table2_kappa.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["alpha", "kappa11_lower", "kappa1_exact", "upper_bound"])
    for a in ["0.05", "0.10", "0.20", "0.30", "0.40", "0.45", "0.49"]:
        k11, k1, up = L.kappa_1_and_bounds(mp.mpf(a))
        w.writerow([a, mp.nstr(k11, 8), mp.nstr(k1, 8), mp.nstr(up, 8)])
        print(a, mp.nstr(k11, 7), mp.nstr(k1, 7), mp.nstr(up, 7),
              " n=10 ratio:", mp.nstr(L.kappa_1n(10, mp.mpf(a)) / k1, 6))


def varlog(k):           # Var_[k,k+1](ln s), closed forms of int ln s and int ln^2 s
    k = mp.mpf(k)
    E1 = ((k + 1) * mp.log(k + 1) - (k * mp.log(k) if k > 0 else 0)) - 1
    A = (k + 1) * mp.log(k + 1) ** 2 - (k * mp.log(k) ** 2 if k > 0 else 0)
    return (A - 2 * E1) - E1 ** 2


S = mp.nsum(varlog, [0, mp.inf])
lim_up, lim_low = (1 + mp.zeta(2) / 12) / S - 1, 1 - 1 / S
print("S =", mp.nstr(S, 12), " eps+(0+) =", mp.nstr(lim_up, 8), " eps-(0+) =", mp.nstr(lim_low, 8))

al = np.unique(np.concatenate([np.geomspace(1e-4, 0.01, 30)[:-1],
                               np.arange(0.01, 0.4995, 0.0025), [0.499, 0.4999]]))
rows = []
for a in al:
    k11, k1, up = L.kappa_1_and_bounds(mp.mpf(repr(float(a))))
    rows.append((float(a), float(up / k1 - 1), float(1 - k11 / k1)))
r = np.array(rows)
np.savetxt("results/kappa_gaps_dense.csv", r, delimiter=",", header="alpha,eps_plus,eps_minus", fmt="%.12g")
m = r[:, 0] >= 0.05
print(f"{len(r)} alpha values; max eps+ = {r[:,1].max():.6f} at {r[r[:,1].argmax(),0]:.4g}; "
      f"max eps+ (alpha>=0.05) = {r[m,1].max():.6f}; max eps- = {r[:,2].max():.6f}; "
      f"monotone decreasing: {bool(np.all(np.diff(r[:,1])<0))}, {bool(np.all(np.diff(r[:,2])<0))}")
with open("results/kappa_limits.txt", "w") as f:
    f.write(f"S {mp.nstr(S, 20)}\neps_plus_0 {mp.nstr(lim_up, 12)}\neps_minus_0 {mp.nstr(lim_low, 12)}\n")
