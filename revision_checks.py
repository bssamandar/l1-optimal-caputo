"""Checks for the statements added in the final (post-acceptance) revision.

1. Last-cell lower bound: share of kappa_{1,1}(alpha) h_n^{1-2alpha} in ||l||^2
   for all meshes of Table 1 (Section III).
2. Truncation bound for kappa_1 (proof of Theorem 4(b)): maximum over alpha of
   alpha^2 M^{-2alpha-1} / (12 (2alpha+1) Gamma(1-alpha)^2) for M = 1e5.
3. Identity used for the nonsingularity of the Wiener-Hopf system (Section IV):
   -1/2 sum C_b C_g |t_b - t_g| = sum_j h_j c_j^2 for zero-sum coefficients.
4. Growth of the scaled error E_N(gamma, alpha) of Section VI-C for
   gamma below, at and above 2 + alpha.
"""
import random
import mpmath as mp
import l1core as L

mp.mp.dps = 40


def kappa11(a):
    return a ** 2 / ((1 - 2 * a) * mp.gamma(2 - a) ** 2)


def main():
    # 1
    shares = []
    for a in (0.1, 0.3, 0.45):
        meshes = [L.uniform_mesh(8), L.uniform_mesh(64), L.graded_mesh(8, 2.0),
                  L.graded_mesh(64, 2.0), L.graded_mesh(16, (2 - a) / a), L.random_mesh(16, seed=2026)]
        for t in meshes:
            am = mp.mpf(a)
            hn = mp.mpf(t[-1]) - mp.mpf(t[-2])
            shares.append(float(kappa11(am) * hn ** (1 - 2 * am) / L.norm2_closed_form(t, a)))
    print(f"1. last-cell share of ||l||^2 over Table 1 meshes: min {min(shares):.4f}, max {max(shares):.4f}")

    # 2
    M = mp.mpf(10) ** 5
    best = max((a ** 2 * M ** (-2 * a - 1) / (12 * (2 * a + 1) * mp.gamma(1 - a) ** 2), a)
               for a in [mp.mpf(i) / 10000 for i in range(1, 5000)])
    print(f"2. max truncation bound for M=1e5: {mp.nstr(best[0], 3)} (at alpha={float(best[1]):.4f})")

    # 3
    random.seed(1)
    n = 7
    t = sorted([mp.mpf(0)] + [mp.mpf(random.random()) for _ in range(n)])
    C = [mp.mpf(random.uniform(-1, 1)) for _ in range(n)]
    C.append(-mp.fsum(C))
    lhs = -mp.fsum(C[b] * C[g] * abs(t[b] - t[g]) for b in range(n + 1) for g in range(n + 1)) / 2
    c = [mp.fsum(C[j:]) for j in range(n + 1)]
    rhs = mp.fsum((t[j] - t[j - 1]) * c[j] ** 2 for j in range(1, n + 1))
    print(f"3. tail-sum identity, difference: {mp.nstr(lhs - rhs, 3)}")

    # 4
    def EN(g, a, N):
        g, a = mp.mpf(g), mp.mpf(a)
        s = 0
        for k in range(N):
            ck = ((k + 1) ** (1 - a) - mp.mpf(k) ** (1 - a)) / mp.gamma(2 - a)
            s += ((k + 1) ** (g - a) - mp.mpf(k) ** (g - a)) / (g - a) / mp.gamma(1 - a) \
                - ck * ((k + 1) ** g - mp.mpf(k) ** g) / g
        return -g * s
    a = 0.3
    print("4. E_N(gamma, 0.3) for N = 256, 1024, 4096:")
    for g in (0.75, 1.25, 2.0, 2.3, 3.0):
        v = [EN(g, a, N) for N in (256, 1024, 4096)]
        print(f"   gamma={g}: " + ", ".join(mp.nstr(x, 8) for x in v))


if __name__ == "__main__":
    main()
