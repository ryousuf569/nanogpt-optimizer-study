import matplotlib.pyplot as plt
import pandas as pd

path = "finetuning_runs/arm={}_wd=0.1_warmup_steps=22_seed={}.csv"
seeds = [0, 1, 2]
switch = 218 # step where the warmup arm has fully handed over to Muon

# chosen configs, picked on wiki val. same colors as the pretraining figures (AdamW C0, Muon C1)
chosen = {
    "AdamW": ("adamw_lr=0.0003", "C0"),
    "Muon": ("muon_lr=0.0003_muon_lr=0.0003", "C1"),
    "Warmup": (f"warmup_lr=0.0003_muon_lr=0.0003_switch_steps={switch}", "C2"),
}

def load(name, seed=0):
    return pd.read_csv(path.format(name, seed), index_col="step")

def by_seed(name, column):
    # one column per seed, indexed by step
    return pd.concat([load(name, s)[column] for s in seeds], axis=1, keys=seeds)

def band(ax, df, **kwargs):
    # mean over seeds with a min-max band
    (line,) = ax.plot(df.index, df.mean(axis=1), **kwargs)
    ax.fill_between(df.index, df.min(axis=1), df.max(axis=1), color=line.get_color(), alpha=0.25)

def style(ax):
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

# Plot 1: val PPL vs. step, and the seed-matched difference from AdamW
ppl = {label: by_seed(name, "wiki_val_ppl") for label, (name, _) in chosen.items()}
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

for label, (_, color) in chosen.items():
    band(left, ppl[label], color=color, label=label)
    if label != "AdamW":
        band(right, ppl[label] - ppl["AdamW"], color=color, label=f"{label} − AdamW")
right.axhline(0, color="C0", label="AdamW")

for ax in (left, right):
    ax.axvline(switch, color="gray", linestyle=":", label=f"blend ends (step {switch})")
    ax.set_xlabel("Fine-tuning Step")
    style(ax)
left.set_title("WikiText-2 Validation Perplexity")
left.set_ylabel("Perplexity")
right.set_title("Difference from AdamW, same seed")
right.set_ylabel("Perplexity Difference")

fig.suptitle("Fine-tuning: AdamW vs. Muon vs. Warmup (mean of 3 seeds, min-max band)")
plt.tight_layout()
plt.savefig("figs/ft_val_ppl.png", dpi=300, bbox_inches="tight")
plt.show()

# Plot 2: WikiText-2 PPL vs. FineWeb loss, final step of every run
def final(name, seed=0):
    row = load(name, seed).iloc[-1]
    return row["fineweb_val_loss"], row["wiki_val_ppl"]

lrs = ["1e-05", "3e-05", "0.0001", "0.0003", "0.001"]
ticks = ["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"]
curves = {
    "AdamW (label: lr)": ([f"adamw_lr={lr}" for lr in lrs], ticks, "C0", "-", (6, 4)),
    "Muon (label: muon_lr, AdamW-group lr fixed at 3e-4)": ([f"muon_lr=0.0003_muon_lr={lr}" for lr in lrs], ticks, "C1", "-", (-28, -10)),
    "Warmup (3 switch lengths)": ([f"warmup_lr=0.0003_muon_lr=0.0003_switch_steps={s}" for s in [44, 109, 218]], None, "C2", "none", None),
}

fig, ax = plt.subplots(figsize=(9, 6))
zoom = ax.inset_axes([0.48, 0.36, 0.49, 0.38]) # the chosen configs sit on top of each other at full scale

for label, (names, labels, color, linestyle, offset) in curves.items():
    x, y = zip(*[final(n) for n in names])
    ax.plot(x, y, marker="o", markersize=5, linestyle=linestyle, color=color, label=label)
    for i, text in enumerate(labels or []):
        xytext = offset
        if text == "3e-4": # moved clear of the stars
            xytext = (8, 12) if color == "C0" else (-34, -18)
        ax.annotate(text, (x[i], y[i]), textcoords="offset points", xytext=xytext, color=color, fontsize=8)

for label, (name, color) in chosen.items():
    points = pd.DataFrame([final(name, s) for s in seeds], columns=["loss", "ppl"])
    mean, lo, hi = points.mean(), points.min(), points.max()
    for a, size in ((ax, 11), (zoom, 9)):
        a.errorbar(mean["loss"], mean["ppl"],
                   xerr=[[mean["loss"] - lo["loss"]], [hi["loss"] - mean["loss"]]],
                   yerr=[[mean["ppl"] - lo["ppl"]], [hi["ppl"] - mean["ppl"]]],
                   marker="*" if a is ax else "o", markersize=size, color=color, capsize=3, linestyle="none")

zoom.set_xlim(3.268, 3.292)
zoom.set_ylim(15.29, 15.37)
zoom.set_title("chosen configs (3-seed mean, min-max)", fontsize=9)
zoom.tick_params(labelsize=8)
zoom.grid(True, linestyle="--", alpha=0.6)
ax.indicate_inset_zoom(zoom, edgecolor="gray")

ax.set_title("WikiText-2 PPL vs. FineWeb Loss (seed 0 sweeps, stars = chosen configs)")
ax.set_xlabel("FineWeb Validation Loss")
ax.set_ylabel("WikiText-2 Validation Perplexity")
style(ax)

plt.tight_layout()
plt.savefig("figs/ft_frontier.png", dpi=300, bbox_inches="tight")
plt.show()

# Plot 3: warmup length sensitivity. switch 0 is hard Muon
steps = [0, 44, 109, 218]
names = [chosen["Muon"][0]] + [f"warmup_lr=0.0003_muon_lr=0.0003_switch_steps={s}" for s in steps[1:]]
adamw = [final(chosen["AdamW"][0], s)[1] for s in seeds]
mean, sd = pd.Series(adamw).mean(), pd.Series(adamw).std()

plt.figure(figsize=(8, 5))
plt.plot(steps, [final(n)[1] for n in names], marker="o", color="C2", label="Warmup (seed 0; 0 = hard Muon)")
plt.axhline(mean, color="C0", linestyle="--", label="AdamW (3-seed mean ± sd)")
plt.axhspan(mean - sd, mean + sd, color="C0", alpha=0.15)
plt.xticks(steps)
plt.title("Final Validation Perplexity vs. Warmup Length")
plt.xlabel("switch_steps")
plt.ylabel("WikiText-2 Validation Perplexity")
style(plt.gca())

plt.tight_layout()
plt.savefig("figs/ft_switch_steps.png", dpi=300, bbox_inches="tight")
plt.show()

# Table: final test numbers, 3 seeds per arm (test_results.csv comes from eval_test.py)
test = pd.read_csv("finetuning_runs/test_results.csv")
table = [
    "| Arm | WikiText-2 test PPL | FineWeb val loss | Training time (s) |",
    "|---|---|---|---|",
]
for label, (name, _) in chosen.items():
    runs = pd.DataFrame([load(name, s).iloc[-1] for s in seeds])
    cells = [test.loc[test["arm"] == label.lower(), "test_ppl"], runs["fineweb_val_loss"], runs["train_time"]]
    table.append(f"| {label} | " + " | ".join(f"{c.mean():.{d}f} ± {c.std():.{d}f}" for c, d in zip(cells, [3, 3, 1])) + " |")

with open("figs/ft_table.md", "w", encoding="utf-8") as f:
    f.write("\n".join(table) + "\n")
print("saved figs/ft_table.md")
