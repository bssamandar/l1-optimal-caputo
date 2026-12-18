"""Core routines for: Babaev & Mirzoeva, "Optimality of the L1 Scheme for the
Caputo Derivative in Sobolev Spaces" (IEEE Access, revised version).

All formulas refer to the equation numbers of the revised manuscript.
Double precision (NumPy) is used for time stepping; mpmath is used for
reference values that must not suffer from cancellation.
"""
from math import gamma, lgamma
import numpy as np
import mpmath as mp


# ---------------------------------------------------------------- meshes
def uniform_mesh(n, tn=1.0):
    return tn * np.arange(n + 1, dtype=float) / n


def graded_mesh(n, r, tn=1.0):
    """t_j = tn (j/n)^r."""
    return tn * (np.arange(n + 1, dtype=float) / n) ** r


def random_mesh(n, seed, tn=1.0):
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.2, 1.0, n)
    t = np.concatenate([[0.0], np.cumsum(h)])
    return tn * t / t[-1]


# ------------------------------------------------- L1 coefficients (Thm 1, 2)
def tail_sums_nonuniform(t, a):
    """Cell averages c_j of w on I_j, eq. (nonunif_c), j=1..n, evaluated in the
    cancellation-free form a^(1-al) * (-expm1((1-al) log1p(-h/a)))."""
    t = np.asarray(t, dtype=float)
    tn = t[-1]
    h = np.diff(t)
    A = tn - t[:-1]                      # a_j = t_n - t_{j-1} > 0
    with np.errstate(divide="ignore"):      # last cell: log1p(-1) = -inf, expm1 -> -1
        num = -np.power(A, 1.0 - a) * np.expm1((1.0 - a) * np.log1p(-h / A))
    return num / (gamma(2.0 - a) * h)


def coeffs_from_tails(c):
    n = len(c)
    C = np.zeros(n + 1)
    C[0] = -c[0]
    C[n] = c[-1]
    C[1:n] = c[:-1] - c[1:]
    return C


def L1_coeffs_nonuniform(t, a):
    return coeffs_from_tails(tail_sums_nonuniform(t, a))


def L1_coeffs_uniform(n, h, a):
    """Eq. (L1)."""
    k = np.arange(n, dtype=float)
    d = np.power(k + 1.0, 1.0 - a) - np.power(k, 1.0 - a)
    C = np.zeros(n + 1)
    C[n] = d[0]
    C[0] = -d[n - 1]
    if n > 1:
        j = np.arange(1, n)
        C[j] = d[n - j] - d[n - j - 1]
    return C * h ** (-a) / gamma(2.0 - a)


# ---------------------------------------------------- exact norms (mpmath)
def norm2_closed_form(t, a, C=None):
    """||l||^2 = sum_j int_{I_j} (w - c_j)^2 dy evaluated with exact cell
    integrals in mpmath. With C=None the optimal (L1) tails are used, which
    gives eq. (nonunif_norm)."""
    a = mp.mpf(a)
    t = [mp.mpf(repr(float(x))) for x in t]
    tn, n = t[-1], len(t) - 1
    g1 = mp.gamma(1 - a)
    if C is not None:
        c = [mp.fsum(mp.mpf(repr(float(x))) for x in C[j:]) for j in range(1, n + 1)]
    s = mp.mpf(0)
    for j in range(1, n + 1):
        A, B = tn - t[j - 1], tn - t[j]
        h = t[j] - t[j - 1]
        Iw2 = (A ** (1 - 2 * a) - B ** (1 - 2 * a)) / ((1 - 2 * a) * g1 ** 2)
        Iw = (A ** (1 - a) - B ** (1 - a)) / ((1 - a) * g1)
        cj = Iw / h if C is None else c[j - 1]
        s += Iw2 - 2 * cj * Iw + cj ** 2 * h
    return s


# --------------------------------------------- Sobolev's method (Sec. IV)
def A1(x, tn, a):
    """Eq. (A1)."""
    return (2.0 * np.power(np.maximum(tn - x, 0.0), 1.0 - a) - tn ** (1.0 - a)) / (2.0 * gamma(2.0 - a))


def wiener_hopf_solve(t, a):
    """Assemble and solve the dense system (WH1)-(WH2) on an arbitrary mesh."""
    t = np.asarray(t, dtype=float)
    n = len(t) - 1
    M = np.zeros((n + 2, n + 2))
    M[:n + 1, :n + 1] = 0.5 * np.abs(t[:, None] - t[None, :])
    M[:n + 1, n + 1] = 1.0
    M[n + 1, :n + 1] = 1.0
    rhs = np.zeros(n + 2)
    rhs[:n + 1] = A1(t, t[-1], a)
    sol = np.linalg.solve(M, rhs)
    return sol[:n + 1], sol[n + 1], np.linalg.cond(M)

def L1_coeffs_nonuniform_mp(t, a, dps=60):
    """Closed-form optimal (nonuniform L1) coefficients, Theorem 2, in mpmath."""
    with mp.workdps(dps):
        t = [mp.mpf(x) for x in t]
        a = mp.mpf(a)
        n = len(t) - 1
        tn = t[-1]
        g = mp.gamma(2 - a)
        c = [None] + [((tn - t[j - 1]) ** (1 - a) - (tn - t[j]) ** (1 - a)) / (g * (t[j] - t[j - 1]))
                      for j in range(1, n + 1)] + [mp.mpf(0)]
        return [-c[1]] + [c[j] - c[j + 1] for j in range(1, n + 1)]


def wiener_hopf_mp(t, a, dps=60):
    """Solve (WH1)-(WH2) in `dps`-digit arithmetic; return coefficients and the
    spectral (2-norm) condition number of the system matrix."""
    with mp.workdps(dps):
        t = [mp.mpf(x) for x in t]
        a = mp.mpf(a)
        n = len(t) - 1
        M = mp.matrix(n + 2, n + 2)
        rhs = mp.matrix(n + 2, 1)
        g = mp.gamma(2 - a)
        for i in range(n + 1):
            for j in range(n + 1):
                M[i, j] = abs(t[i] - t[j]) / 2
            M[i, n + 1] = 1
            M[n + 1, i] = 1
            rhs[i] = (2 * (t[-1] - t[i]) ** (1 - a) - t[-1] ** (1 - a)) / (2 * g)
        sol = mp.lu_solve(M, rhs)
        S = mp.svd_r(M, compute_uv=False)
        cond = max(S) / min(S)
        return [sol[i] for i in range(n + 1)], cond


def norm2_quadform(t, a, C):
    """Eq. (quadform)."""
    t = np.asarray(t, dtype=float)
    tn = t[-1]
    B1 = -tn ** (1 - 2 * a) / ((1 - 2 * a) * gamma(1 - a) ** 2)
    G = 0.5 * np.abs(t[:, None] - t[None, :])
    return -B1 + 2.0 * C @ A1(t, tn, a) - C @ G @ C


# --------------------------------------- kappa constants (Sec. V), mpmath
def V_k(k, a):
    k = mp.mpf(k)
    I2 = ((k + 1) ** (1 - 2 * a) - (k ** (1 - 2 * a) if k > 0 else 0)) / (1 - 2 * a)
    I1 = ((k + 1) ** (1 - a) - (k ** (1 - a) if k > 0 else 0)) / (1 - a)
    return I2 - I1 ** 2


def kappa_1n(n, a):
    a = mp.mpf(a)
    return mp.fsum(V_k(k, a) for k in range(n)) / mp.gamma(1 - a) ** 2


def kappa_1_and_bounds(a):
    """Returns (kappa_{1,1}, kappa_1, upper bound (kbounds))."""
    a = mp.mpf(a)
    g = mp.gamma(1 - a)
    V0 = V_k(0, a)
    # Levin transformation; agrees with direct summation (10^5 terms + zeta tail)
    # to 12 digits, whereas the default nsum method loses accuracy for small alpha
    tail = mp.nsum(lambda k: V_k(k, a), [1, mp.inf], method="levin")
    k11 = V0 / g ** 2
    return k11, (V0 + tail) / g ** 2, k11 + a ** 2 * mp.zeta(2 * a + 2) / (12 * g ** 2)


# ------------------------------------------------------ Mittag-Leffler
def ml(a_, b_, z, K=120):
    """Two-parameter Mittag-Leffler function by its power series (|z|<=1)."""
    z = np.asarray(z, dtype=float)
    s = np.zeros_like(z)
    for k in range(K):
        s += np.power(z, k) / np.exp(lgamma(a_ * k + b_))
    return s
