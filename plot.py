import matplotlib.pyplot as plt
import pandas as pd

runs = {
    "AdamW (lr=0.004)": "runs/opt=adamw_lr=0.004_wd=0.1_warmup_steps=250_max_iters=5000_seed={}.csv",
    "Muon (lr=0.008, muon_lr=0.008)": "runs/opt=muon_lr=0.008_muon_lr=0.008_wd=0.1_warmup_steps=250_max_iters=5000_seed={}.csv",
}

plt.figure(figsize=(8, 5))

for label, path in runs.items():
    seeds = [pd.read_csv(path.format(s), index_col="step") for s in range(3)]
    df = pd.concat([run["val_loss"] for run in seeds], axis=1)
    time = pd.concat([run["train_time"] for run in seeds], axis=1).mean(axis=1)

    (line,) = plt.plot(time, df.mean(axis=1), label=label)
    plt.fill_between(
        time, df.min(axis=1), df.max(axis=1), color=line.get_color(), alpha=0.25
    )

plt.ylim(1.45, 2)
plt.title("Validation Loss: AdamW vs. Muon (mean of 3 seeds, min-max band)")
plt.xlabel("Training Time (s)")
plt.ylabel("Validation Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

plt.tight_layout()
plt.savefig("figs/seedsweep_time_vs_val.png", dpi=300, bbox_inches="tight")
plt.show()

# Val loss vs. step (3 seeds)
plt.figure(figsize=(8, 5))

for label, path in runs.items():
    seeds = [pd.read_csv(path.format(s), index_col="step") for s in range(3)]
    df = pd.concat([run["val_loss"] for run in seeds], axis=1)

    (line,) = plt.plot(df.index, df.mean(axis=1), label=label)
    plt.fill_between(
        df.index, df.min(axis=1), df.max(axis=1), color=line.get_color(), alpha=0.25
    )

plt.ylim(1.45, 2)
plt.title("Validation Loss: AdamW vs. Muon (mean of 3 seeds, min-max band)")
plt.xlabel("Training Step")
plt.ylabel("Validation Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

plt.tight_layout()
plt.savefig("figs/seedsweep_step_vs_val.png", dpi=300, bbox_inches="tight")
plt.show()

# Best val loss vs. LR (seed 0 sweep)
sweeps = {
    "AdamW": (
        [3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3],
        "runs/opt=adamw_lr={lr}_wd=0.1_warmup_steps=250_max_iters=5000_seed=0.csv",
    ),
    "Muon (tied: lr = muon_lr)": (
        [3e-4, 6e-4, 1e-3, 2e-3, 4e-3, 8e-3],
        "runs/opt=muon_lr={lr}_muon_lr={lr}_wd=0.1_warmup_steps=250_max_iters=5000_seed=0.csv",
    ),
}

plt.figure(figsize=(8, 5))

for label, (lrs, path) in sweeps.items():
    best = [pd.read_csv(path.format(lr=lr))["val_loss"].min() for lr in lrs]
    plt.plot(lrs, best, marker="o", label=label)
    print(label, dict(zip(lrs, best)))

plt.xscale("log")
plt.xticks(sweeps["Muon (tied: lr = muon_lr)"][0], ["3e-4", "6e-4", "1e-3", "2e-3", "4e-3", "8e-3"])
plt.minorticks_off()
plt.title("Best Validation Loss vs. Learning Rate (seed 0)")
plt.xlabel("Learning Rate")
plt.ylabel("Best Validation Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

plt.tight_layout()
plt.savefig("figs/lr_sweep_best_val.png", dpi=300, bbox_inches="tight")
plt.show()

# Muon's two learning rates (seed 0)
muon_path = "runs/opt=muon_lr={lr}_muon_lr={muon_lr}_wd=0.1_warmup_steps=250_max_iters=5000_seed=0.csv"
grid = [3e-4, 6e-4, 1e-3, 2e-3, 8e-3]
ticks = ["3e-4", "6e-4", "1e-3", "2e-3", "8e-3"]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

for lr in [2e-3, 8e-3]:
    best = [pd.read_csv(muon_path.format(lr=lr, muon_lr=m))["val_loss"].min() for m in grid]
    left.plot(grid, best, marker="o", label=f"lr={lr}")

best = [pd.read_csv(muon_path.format(lr=lr, muon_lr=8e-3))["val_loss"].min() for lr in grid]
right.plot(grid, best, marker="o", color="C2", label="muon_lr=0.008")

left.set_title("Varying --muon_lr")
left.set_xlabel("muon_lr")
left.set_ylabel("Best Validation Loss")
right.set_title("Varying --lr")
right.set_xlabel("lr")

for ax in (left, right):
    ax.set_xscale("log")
    ax.set_xticks(grid, ticks)
    ax.minorticks_off()
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

plt.tight_layout()
plt.savefig("figs/muon_two_lrs.png", dpi=300, bbox_inches="tight")
plt.show()

# Train vs. val loss (seed 0 final runs)
plt.figure(figsize=(8, 5))

for i, (label, path) in enumerate(runs.items()):
    df = pd.read_csv(path.format(0))
    plt.plot(df["step"], df["train_loss"], color=f"C{i}", linestyle="--", label=f"{label} train")
    plt.plot(df["step"], df["val_loss"], color=f"C{i}", label=f"{label} val")

plt.ylim(1.2, 2)
plt.title("Train vs. Validation Loss (seed 0)")
plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

plt.tight_layout()
plt.savefig("figs/train_vs_val.png", dpi=300, bbox_inches="tight")
plt.show()
