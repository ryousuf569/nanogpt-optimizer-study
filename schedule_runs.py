import os, shlex, subprocess, sys

# one string per run, written exactly as you'd type it after `python train.py`
RUNS = [
    "--opt adamw --lr 3e-4 --wd 0.1 --max_iters 5000 --warmup_steps 250 --seed 0",
    "--opt adamw --lr 6e-4 --wd 0.1 --max_iters 5000 --warmup_steps 250 --seed 0",
    "--opt adamw --lr 1e-3 --wd 0.1 --max_iters 5000 --warmup_steps 250 --seed 0",
    "--opt adamw --lr 2e-3 --wd 0.1 --max_iters 5000 --warmup_steps 250 --seed 0",
]

here = os.path.dirname(os.path.abspath(__file__))
failed = []

for i, run in enumerate(RUNS, 1):
    print(f"\n=== run {i}/{len(RUNS)}: {run} ===", flush=True)
    # blocks until train.py exits, so only one run is ever on the GPU
    result = subprocess.run([sys.executable, "train.py", *shlex.split(run)], cwd=here)
    if result.returncode != 0:
        print(f"run {i} failed with exit code {result.returncode}, moving on")
        failed.append(run)

print(f"\n{len(RUNS) - len(failed)}/{len(RUNS)} runs succeeded")
for run in failed:
    print(f"failed: {run}")
