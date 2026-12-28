import csv, json, math, os, shlex, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here) # finetune.py's run_dir is relative
from finetune import run_name, run_dir

CKPT = "finetuning_runs/opt=adamw_lr=0.001_wd=0.1_warmup_steps=1000_max_iters=52000_seed=0.pt"
WARMUP_STEPS = 22 # lr warmup, about 5% of one epoch (437 steps)

def parse(run):
    # "--arm adamw --lr 1e-5 ..." -> the same config finetune.py builds from it
    args = shlex.split(run)
    config = {k.removeprefix("--"): v for k, v in zip(args[::2], args[1::2])}
    for k in ["lr", "muon_lr", "wd"]:
        config[k] = float(config[k]) if k in config else None
    for k in ["switch_steps", "warmup_steps", "seed"]:
        config[k] = int(config[k]) if k in config else None
    return config

def result(run):
    # (final wiki val loss, max_iters) of a finished run, None if it hasn't finished
    config = parse(run)
    path = os.path.join(run_dir, run_name(config))
    if not os.path.exists(path + ".pt"): # only written once training completes
        return None
    with open(path + ".json") as f:
        saved = json.load(f)
    if saved["ckpt"] != config["ckpt"]: # left over from a different base model
        return None
    with open(path + ".csv", newline="") as f:
        loss = float(list(csv.DictReader(f))[-1]["wiki_val_loss"])
    return loss, saved["max_iters"]

def run_stage(name, runs):
    failed = []
    for i, run in enumerate(runs, 1):
        run = f"{run} --warmup_steps {WARMUP_STEPS} --ckpt {CKPT}"
        print(f"\n=== {name} {i}/{len(runs)}: {run} ===", flush=True)
        if result(run):
            print("already done, skipping")
            continue
        # blocks until finetune.py exits, so only one run is ever on the GPU
        if subprocess.run([sys.executable, "finetune.py", *shlex.split(run)]).returncode != 0 or not result(run):
            print("run failed, moving on")
            failed.append(run)
    # a winner picked from a partial sweep could be wrong, so stop here
    if failed:
        sys.exit(f"\n{name}: {len(failed)} run(s) failed:\n" + "\n".join(failed))

# note for stage 3: best switch_steps is at the edge of the sweep, the true optimum may lie outside it
def best(name, key, runs):
    # the value of `key` in the run with the lowest final wiki val loss
    losses = {}
    for run in runs:
        full = f"{run} --warmup_steps {WARMUP_STEPS} --ckpt {CKPT}"
        loss = result(full)[0]
        losses[parse(full)[key]] = math.inf if math.isnan(loss) else loss # diverged runs never win
    winner = min(losses, key=losses.get)
    print(f"\n{name} results ({key}: wiki val loss)")
    for value, loss in losses.items():
        print(f"  {value}: {loss:.4f}{'  <- best' if value == winner else ''}")
    if winner in (min(losses), max(losses)):
        print(f"  note: best {key} is at the edge of the sweep, the true optimum may lie outside it")
    return winner

# Stage 1: AdamW fine-tune LR sweep (wide, log-spaced, like Qu et al.)
adamw_sweep = [f"--arm adamw --lr {lr} --wd 0.1 --seed 0" for lr in ["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"]]
run_stage("stage 1 adamw sweep", adamw_sweep)
BEST_A = best("stage 1", "lr", adamw_sweep)

# Stage 2: abrupt Muon. AdamW group fixed at the stage 1 winner, sweep muon_lr
muon_sweep = [f"--arm muon --lr {BEST_A} --muon_lr {muon_lr} --wd 0.1 --seed 0" for muon_lr in ["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"]]
run_stage("stage 2 muon sweep", muon_sweep)
BEST_M = best("stage 2", "muon_lr", muon_sweep)

# Stage 3: linear-blend warmup, sweep the switch length: 10% / 25% / 50% of one epoch's steps
epoch_steps = result(f"{adamw_sweep[0]} --warmup_steps {WARMUP_STEPS} --ckpt {CKPT}")[1]
warmup_sweep = [f"--arm warmup --lr {BEST_A} --muon_lr {BEST_M} --switch_steps {round(frac * epoch_steps)} --wd 0.1 --seed 0" for frac in [0.10, 0.25, 0.50]]
run_stage("stage 3 warmup sweep", warmup_sweep)
BEST_S = best("stage 3", "switch_steps", warmup_sweep)

# Stage 4: finals, 3 seeds per arm (seed 0 already exists from the sweeps)
final = [
    f"{arm} --wd 0.1 --seed {seed}"
    for arm in [
        f"--arm adamw --lr {BEST_A}",
        f"--arm muon --lr {BEST_A} --muon_lr {BEST_M}",
        f"--arm warmup --lr {BEST_A} --muon_lr {BEST_M} --switch_steps {BEST_S}",
    ]
    for seed in [1, 2]
]
run_stage("stage 4 finals", final)

print(f"\nall done | BEST_A={BEST_A} BEST_M={BEST_M} BEST_S={BEST_S}")
