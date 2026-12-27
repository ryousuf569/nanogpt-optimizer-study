import matplotlib.pyplot as plt
import pandas as pd

run1 = pd.read_csv(
    "runs/opt=adamw_lr=0.002_wd=0.1_warmup_steps=250_max_iters=5000_seed=1.csv"
)
run2 = pd.read_csv(
    "runs/opt=muon_lr=0.002_muon_lr=0.008_wd=0.1_warmup_steps=250_max_iters=5000_seed=1.csv"
)

ax = run1.plot(
    x="step",
    y="val_loss",
    kind="line",
    label="AdamW (lr=0.002)",
    figsize=(8, 5),
)
run2.plot(
    x="step",
    y="val_loss",
    kind="line",
    label="Muon (lr=0.002, muon_lr=0.008)",
    ax=ax,
)

ax.set_ylim(1.45, 2.0)
ax.set_title("Validation Loss: AdamW vs. Muon")
ax.set_xlabel("Training Step")
ax.set_ylabel("Validation Loss")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()

plt.tight_layout()
plt.show()
