"""Run the article's eleven checks, with the bundled integer certificate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


def run(cmd):
    base = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    args = cmd.split()
    print("Starting", cmd, flush=True)
    check = subprocess.run([sys.executable, "-B", *args], cwd=base, env=env,
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(check.stdout, end="", flush=True)
    check.check_returncode()
    print("Passed", cmd, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1,
                        help="Number of concurrent checks (default 1)")
    args = parser.parse_args()
    tasks = ["variation.py --centers", "half_rank.py", "threshold.py",
             "depolarization.py", "hierarchy.py", "trine.py", "apparatus.py", "leakage.py",
             "gap5.py", "dimensions.py", "normal_bound.py"]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, tasks))
    print("All eleven checks passed.")

