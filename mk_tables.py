"""Write the LaTeX bodies of the tables of Section VI from results/*.csv."""
import csv, math

def sci(x, d=2):
    x = float(x)
    if x == 0: return "$0$"
    e = int(math.floor(math.log10(abs(x)))); m = x / 10 ** e
    return f"${m:.{d}f}\\!\\times\\!10^{{{e}}}$"

# Table 1
R = list(csv.DictReader(open("results/table1_norm_verification.csv")))
lab = {"uniform": "uniform", "graded r=2": "graded, $r=2$", "graded r=(2-a)/a": "graded, $r=\\frac{2-\\alpha}{\\alpha}$", "random": "random"}
L = []
for r in R:
    cond = float(r["cond_WH"])
    wh = sci(r["coef_WH_reldiff"], 1) if cond < 1e15 else "no digits$^{\\dagger}$"
    L.append(f"{lab[r['mesh']]} & {r['n']} & {float(r['alpha']):.2f} & {float(r['norm']):.10f} & "
             f"{sci(max(float(r['extremal_reldiff']),1e-40),1)} & {wh} & {sci(cond,1)}\\\\")
open("results/tab_verif_body.tex", "w").write("\n".join(L) + "\n")

# Table low regularity
R = list(csv.DictReader(open("results/table_lowreg.csv")))
L = []
for r in R:
    L.append(f"{float(r['alpha']):.1f} & {float(r['gamma']):.2f} & {float(r['predicted']):.2f} & "
             f"{float(r['fitted']):.5f} & {sci(max(float(r['stderr']),1e-12),0)} & "
             f"[{float(r['local_min']):.5f}, {float(r['local_max']):.5f}] & {float(r['max_ratio']):.3f}\\\\")
open("results/tab_lowreg_body.tex", "w").write("\n".join(L) + "\n")

# Table FIDE (uniform)
R = list(csv.DictReader(open("results/table_fide.csv")))
name = {"P1": "P1", "P2": "P2", "P3": "P3", "P4": "P4"}
L = []; last = None
for r in [x for x in R if x["mesh"] == "uniform"]:
    p, a, N = r["problem"], float(r["alpha"]), int(r["N"])
    if last is not None and p != last: L.append("\\midrule")
    first_p = (p != last); last = p
    first_a = N == 16
    eoc = "--" if r["eoc"] in ("", "None") else f"{float(r['eoc']):.2f}"
    tl = "--" if r["tau_L1"] == "nan" else sci(r["tau_L1"])
    tq = "--" if r["tau_Q"] == "nan" else (sci(r["tau_Q"]) if float(r["tau_Q"]) > 1e-14 else "$<10^{-15}$")
    if p == "P4": tq = "--"
    L.append(f"{name[p] if (first_p and first_a) else ''} & {a if first_a else ''} & {N} & {sci(r['maxerr'])} & {eoc} & {tl} & {tq}\\\\")
open("results/tab_ide_body.tex", "w").write("\n".join(L) + "\n")

# Table P4 graded vs uniform
U = {(float(r["alpha"]), int(r["N"])): r for r in R if r["problem"] == "P4" and r["mesh"] == "uniform"}
L = []
for r in [x for x in R if x["problem"] == "P4" and x["mesh"] != "uniform"]:
    a, N = float(r["alpha"]), int(r["N"])
    eoc = "--" if r["eoc"] in ("", "None") else f"{float(r['eoc']):.2f}"
    ue = U[(a, N)]
    ueoc = "--" if ue["eoc"] in ("", "None") else f"{float(ue['eoc']):.2f}"
    L.append(f"{a if N == 16 else ''} & {int(round((2-a)/a)) if N == 16 else ''} & {N} & {sci(ue['maxerr'])} & {ueoc} & {sci(r['maxerr'])} & {eoc}\\\\")
    if a == 0.2 and N == 4096: L.append("\\midrule")
open("results/tab_p4graded_body.tex", "w").write("\n".join(L) + "\n")
print("tables written")
