"""Figures of the manuscript (fig_peano, fig_kappa, fig_lowreg, fig_ide).
Original plotting code by the authors; the FIDE solver is shared with fide.py."""
import os
from math import gamma, lgamma, sqrt
import numpy as np
import scipy.linalg as sla
from scipy.integrate import quad
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import fide as FIDE
import l1core as L
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a897f",
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
})

mp.mp.dps = 40


def L1_coeffs(n, h, a):
    k = np.arange(n, dtype=float)
    dk = np.power(k + 1.0, 1.0 - a) - np.power(k, 1.0 - a)
    C = np.zeros(n + 1, dtype=float)
    C[n] = dk[0]
    C[0] = -dk[n - 1]
    if n > 1:
        j = np.arange(1, n)
        C[j] = dk[n - j] - dk[n - j - 1]
    return C * np.power(h, -a) / gamma(2.0 - a)


def L1_nonuniform_coeffs(t_nodes, a):
    n = len(t_nodes) - 1
    tn = t_nodes[-1]
    h_cells = np.diff(t_nodes)
    num = np.power(tn - t_nodes[:-1], 1.0 - a) - np.power(tn - t_nodes[1:], 1.0 - a)
    c_tail = num / (gamma(2.0 - a) * h_cells)
    C = np.zeros(n + 1, dtype=float)
    C[0] = -c_tail[0]
    C[n] = c_tail[-1]
    if n > 1:
        C[1:n] = c_tail[:-1] - c_tail[1:]
    return C, c_tail


def solve_sobolev_L1(n, h, a):
    tn = n * h
    t = h * np.arange(n + 1, dtype=float)
    M = np.zeros((n + 2, n + 2), dtype=float)
    M[:n+1, :n+1] = 0.5 * np.abs(t[:, None] - t[None, :])
    M[:n+1, n+1] = 1.0
    M[n+1, :n+1] = 1.0
    A1 = (2.0 * np.power(np.maximum(tn - t, 0.0), 1.0 - a) - np.power(tn, 1.0 - a)) / (2.0 * gamma(2.0 - a))
    rhs = np.zeros(n + 2, dtype=float)
    rhs[:n+1] = A1
    sol = sla.solve(M, rhs)
    return sol[:n+1]


def kappa_1n(n, a):
    a_mp = mp.mpf(str(a))
    g1 = mp.gamma(1 - a_mp)
    total = mp.mpf(0)
    for k in range(n):
        k_mp = mp.mpf(k)
        I2 = (mp.power(k_mp + 1, 1 - 2*a_mp) - (mp.power(k_mp, 1 - 2*a_mp) if k > 0 else 0)) / (1 - 2*a_mp)
        I1 = (mp.power(k_mp + 1, 1 - a_mp) - (mp.power(k_mp, 1 - a_mp) if k > 0 else 0)) / (1 - a_mp)
        total += I2 - I1**2
    return float(total / (g1**2))


def kappa_1_limit(a):
    """(kappa_{1,1}, kappa_1, upper bound) from l1core (Levin-summed series)."""
    k11, k1, up = L.kappa_1_and_bounds(mp.mpf(str(a)))
    return float(k11), float(k1), float(up)


def make_fig_peano():
    a = 0.3
    n = 6
    tn = 1.0
    y_fine = np.linspace(0.0, tn - 1e-4, 2000)
    w_fine = np.power(tn - y_fine, -a) / gamma(1.0 - a)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))

    t_unif = np.linspace(0.0, tn, n + 1)
    _, c_unif = L1_nonuniform_coeffs(t_unif, a)
    axs[0].plot(y_fine, w_fine, color="#1f77b4", label=r"weight $w(y)=(t_n-y)^{-\alpha}/\Gamma(1-\alpha)$")
    for j in range(n):
        lbl = r"cell averages $\mathring{c}_j$ (L1 in $L_2^{(1)}$)" if j == 0 else None
        axs[0].hlines(c_unif[j], t_unif[j], t_unif[j+1], colors="#d62728", linestyles="--", lw=1.8, label=lbl)
        if j < n - 1:
            axs[0].vlines(t_unif[j+1], c_unif[j], c_unif[j+1], colors="#d62728", linestyles="--", lw=1.2)
    for tj in t_unif:
        axs[0].axvline(tj, color="#cccccc", lw=0.6, zorder=0)
    axs[0].set_ylim(0, 3.2)
    axs[0].set_xlabel(r"$y$")
    axs[0].set_title(r"(a) $L_2^{(1)}$ projection: $w(y)$ vs. cell averages", fontsize=9.5)
    axs[0].legend(fontsize=8, loc="upper left")

    t_grad = np.power(np.arange(n + 1, dtype=float) / float(n), 2.0) * tn
    _, c_grad = L1_nonuniform_coeffs(t_grad, a)

    K_unif = np.zeros_like(y_fine)
    K_grad = np.zeros_like(y_fine)
    for j in range(n):
        m_u = (y_fine >= t_unif[j]) & (y_fine <= t_unif[j+1])
        K_unif[m_u] = w_fine[m_u] - c_unif[j]
        m_g = (y_fine >= t_grad[j]) & (y_fine <= t_grad[j+1])
        K_grad[m_g] = w_fine[m_g] - c_grad[j]

    axs[1].plot(y_fine, K_unif, color="#ff7f0e", label=r"$K_{\mathring{\ell}}$, uniform L1 ($r=1$)")
    axs[1].plot(y_fine, K_grad, color="#2ca02c", ls="--", label=r"$K_{\mathring{\ell}}$, graded L1 ($r=2$)")
    axs[1].set_ylim(-0.6, 1.6)
    axs[1].set_xlabel(r"$y$")
    axs[1].set_title(r"(b) Peano kernels $K_{\mathring{\ell}}(y)$, $\alpha=0.3,\ n=6$", fontsize=9.5)
    axs[1].legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig("figures/fig_peano.pdf")
    plt.close(fig)
    print("Saved fig_peano.pdf")


def make_fig_kappa():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))

    ns = [1, 2, 3, 5, 10, 20, 50, 100, 200]
    alphas_a = [0.1, 0.2, 0.3, 0.4, 0.45]
    markers = ["o", "s", "^", "D", "v"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#e3a000", "#d62728"]

    for a, mk, col in zip(alphas_a, markers, colors):
        _, k1_inf, _ = kappa_1_limit(a)
        ratios = [kappa_1n(n, a) / k1_inf for n in ns]
        axs[0].semilogx(ns, ratios, marker=mk, color=col, label=rf"$\alpha={a}$", ms=4.5)
    axs[0].set_xlabel(r"$n$")
    axs[0].set_ylabel(r"$\kappa_{1,n}(\alpha)/\kappa_1(\alpha)$")
    axs[0].set_title(r"(a) monotone convergence in $n$", fontsize=9.5)
    axs[0].legend(fontsize=8, ncol=2, loc="lower right")

    alphas_b = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.49]
    low_rat, up_rat = [], []
    for a in alphas_b:
        k11, k1, up = kappa_1_limit(a)
        low_rat.append(k11 / k1)
        up_rat.append(up / k1)
    axs[1].axhline(1.0, color="#333333", lw=0.9)
    axs[1].plot(alphas_b, up_rat, marker="^", color="#1b9e77", label=r"upper bound / $\kappa_1$")
    axs[1].plot(alphas_b, low_rat, marker="s", color="#d95f02", label=r"lower bound $\kappa_{1,1}/\kappa_1$")
    axs[1].set_xlabel(r"$\alpha$")
    axs[1].set_title(r"(b) tightness of the two-sided bounds", fontsize=9.5)
    axs[1].legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig("figures/fig_kappa.pdf")
    plt.close(fig)
    print("Saved fig_kappa.pdf")


def make_fig_lowreg():
    a = 0.3
    Ns = [16, 32, 64, 128, 256, 512, 1024, 2048]
    gammas = [0.55, 0.75, 1.25, 3.0]
    markers = ["o", "s", "^", "D"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#e3a000"]

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    _, k1_03, _ = kappa_1_limit(a)

    for gam, mk, col in zip(gammas, markers, colors):
        exact_val = -gam / (gamma(1.0 - a) * (gam - a))
        errs = []
        for N in Ns:
            h = 1.0 / N
            t = h * np.arange(N + 1, dtype=float)
            phi = np.power(np.maximum(1.0 - t, 0.0), gam)
            C = L1_coeffs(N, h, a)
            errs.append(abs(C @ phi - exact_val))
        slope = np.log2(errs[-2] / errs[-1])
        ax.loglog(Ns, errs, marker=mk, color=col, label=rf"$\gamma={gam}$, observed slope {slope:.2f}")

    gam0 = 0.55
    norm_phi_prime = gam0 / sqrt(2.0 * gam0 - 1.0)
    bound_vals = [sqrt(k1_03) * np.power(1.0 / N, 0.5 - a) * norm_phi_prime for N in Ns]
    ax.loglog(Ns, bound_vals, ls=":", color="#444444", lw=1.4, label=rf"guaranteed bound, $\gamma={gam0}$")

    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"error at $t=1$")
    ax.set_title(r"L1 error for $\varphi=(1-t)^\gamma,\ \alpha=0.3$", fontsize=9.5)
    ax.legend(fontsize=7.8, loc="lower left")
    fig.tight_layout()
    fig.savefig("figures/fig_lowreg.pdf")
    plt.close(fig)
    print("Saved fig_lowreg.pdf")


def solve_fide_L1(prob, a, N):
    return FIDE.solve(prob, a, L.uniform_mesh(N))["maxerr"]


def make_fig_ide():
    Ns = [16, 32, 64, 128, 256, 512, 1024]
    probs = [("P1", r"(a) P1: $y=e^t-1$"), ("P2", r"(b) P2: $y=e^{-t}$"), ("P3", r"(c) P3 (nonlinear)")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))

    for ax, (p, title) in zip(axs, probs):
        for a, mk, ls, col in [(0.2, "o", "-", "#1f77b4"), (0.4, "s", "--", "#2ca02c")]:
            errs = [solve_fide_L1(p, a, N) for N in Ns]
            ax.loglog(Ns, errs, marker=mk, ls=ls, color=col, label=rf"L1, $\alpha={a}$")
        ax.set_xlabel(r"$N$")
        ax.set_title(title, fontsize=9.5)
    axs[0].set_ylabel(r"$\max_n |y_n - y(t_n)|$")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("figures/fig_ide.pdf")
    plt.close(fig)
    print("Saved fig_ide.pdf")


if __name__ == "__main__":
    make_fig_peano()
    make_fig_kappa()
    make_fig_lowreg()
    make_fig_ide()

