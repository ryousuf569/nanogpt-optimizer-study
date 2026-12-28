import csv, math, os, statistics
import torch

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here) # finetune.py's run_dir is relative
from finetune import load_split, to_blocks, evaluate, run_name, run_dir
from model.v2 import BiGramLanguageModel, device

# settings were picked on wiki val (schedule_runs.py), test is only used to report them
arms = {
    "adamw":  {"arm": "adamw", "lr": 0.0003},
    "muon":   {"arm": "muon", "lr": 0.0003, "muon_lr": 0.0003},
    "warmup": {"arm": "warmup", "lr": 0.0003, "muon_lr": 0.0003, "switch_steps": 218},
}
seeds = [0, 1, 2]
out_path = os.path.join(run_dir, "test_results.csv")

val = to_blocks(load_split("validation"))
test = to_blocks(load_split("test"))
print(f"test: {len(test[0])} blocks, {test[0].numel()} tokens")

m = BiGramLanguageModel().to(device)
rows = []
for arm, config in arms.items():
    for seed in seeds:
        name = run_name({**config, "wd": 0.1, "warmup_steps": 22, "seed": seed})
        path = os.path.join(run_dir, name)
        m.load_state_dict(torch.load(path + ".pt", map_location=device, weights_only=True)["model"])

        # re-scoring val must give the number logged in training, else this isn't the model we think it is
        with open(path + ".csv", newline="") as f:
            logged = float(list(csv.DictReader(f))[-1]["wiki_val_loss"])
        val_loss = evaluate(m, *val)
        if abs(val_loss - logged) > 1e-3:
            raise SystemExit(f"{name}: val loss {val_loss:.4f} doesn't match the logged {logged:.4f}")

        test_loss = evaluate(m, *test)
        rows.append([arm, seed, val_loss, math.exp(val_loss), test_loss, math.exp(test_loss)])
        print(f"{arm:6} seed {seed} | val ppl: {math.exp(val_loss):.3f} | test loss: {test_loss:.4f} | test ppl: {math.exp(test_loss):.3f}")

with open(out_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["arm", "seed", "val_loss", "val_ppl", "test_loss", "test_ppl"])
    writer.writerows(rows)

print("\ntest set, mean ± sd over seeds")
for arm in arms:
    losses = [r[4] for r in rows if r[0] == arm]
    ppls = [r[5] for r in rows if r[0] == arm]
    print(f"{arm:6} | loss: {statistics.mean(losses):.4f} ± {statistics.stdev(losses):.4f} | ppl: {statistics.mean(ppls):.3f} ± {statistics.stdev(ppls):.3f}")
print(f"\nsaved {out_path}")
