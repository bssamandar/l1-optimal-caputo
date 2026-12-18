"""Regenerate every table and figure of the manuscript.  Usage:  python run_all.py"""
import subprocess, sys, time
steps = ["verify_norm.py", "kappa_constants.py", "lowreg.py", "fide.py", "mk_tables.py", "figures.py", "revision_checks.py"]
for s in steps:
    t0 = time.time()
    print(f"=== {s}", flush=True)
    subprocess.run([sys.executable, s], check=True)
    print(f"=== {s} done in {time.time() - t0:.0f} s\n", flush=True)
