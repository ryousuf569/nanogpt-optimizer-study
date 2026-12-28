import torch
import argparse, csv, json, math, os, time
import pyarrow.parquet as pq
from data.data import data_dir, val_data, encode, batch_size, block_size, vocab_size
from model.v2 import BiGramLanguageModel, device, n_embed, n_head, n_layers, dropout
from optim import build_optimizers, build_schedulers

eval_interval = 50 # one epoch is only a few hundred steps
fineweb_eval_batches = 50
run_dir = "finetuning_runs"
wiki_dir = data_dir / "wikitext2"

def load_split(split):
    path = wiki_dir / f"{split}.pt"
    if not path.exists():
        text = pq.read_table(wiki_dir / f"{split}-00000-of-00001.parquet")["text"].to_pylist()
        torch.save(torch.tensor(encode("".join(text)), dtype=torch.long), path)
        print(f"saved {path}")
    return torch.load(path, weights_only=True)

def to_blocks(data):
    # non-overlapping chunks, with targets offset by 1
    n = (len(data) - 1) // block_size
    return data[:n * block_size].view(n, block_size), data[1:n * block_size + 1].view(n, block_size)

@torch.no_grad()
def evaluate(m, X, Y):
    m.eval()
    total = 0.0
    for xb, yb in zip(X.split(batch_size), Y.split(batch_size)):
        logits, loss = m(xb.to(device), yb.to(device))
        total += loss.item() * len(xb) # the last batch can be smaller
    m.train()
    return total / len(X)

def run_name(config):
    keys = ["arm", "lr", "muon_lr", "switch_steps", "wd", "warmup_steps", "seed"]
    if config["arm"] == "adamw": keys.remove("muon_lr") # unused by adamw
    if config["arm"] != "warmup": keys.remove("switch_steps")
    return "_".join(f"{k}={config[k]}" for k in keys)

def train(arm, lr, muon_lr, switch_steps, wd, seed, warmup_steps, ckpt):

    splits = {split: load_split(split) for split in ["train", "validation", "test"]}
    X, Y = to_blocks(splits["train"])
    wiki_val = to_blocks(splits["validation"])
    fineweb_tokens = fineweb_eval_batches * batch_size * block_size + 1
    fineweb_val = to_blocks(torch.tensor(val_data[:fineweb_tokens].astype("int64")))
    max_iters = len(X) // batch_size # one epoch

    config = {
        "arm": arm, "lr": lr, "muon_lr": muon_lr, "switch_steps": switch_steps, "wd": wd, "seed": seed,
        "max_iters": max_iters, "warmup_steps": warmup_steps, "eval_interval": eval_interval,
        "fineweb_eval_batches": fineweb_eval_batches, "ckpt": ckpt,
        "batch_size": batch_size, "block_size": block_size, "vocab_size": vocab_size,
        "n_embed": n_embed, "n_head": n_head, "n_layers": n_layers, "dropout": dropout,
        "device": device,
    }

    # one set of files per run: <name>.json, <name>.csv, <name>.pt
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, run_name(config))
    with open(path + ".json", "w") as f:
        json.dump(config, f, indent=2)
    with open(path + ".csv", "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "wiki_val_loss", "wiki_val_ppl", "fineweb_val_loss", "train_time", "tokens_seen"])

    torch.manual_seed(seed)
    m = BiGramLanguageModel().to(device)
    # weights only, the pretraining optimizer state stays behind
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["model"])
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)) # same batch order for every arm
    train_time = 0.0
    train_loss = float("nan") # nothing trained yet at step 0
    optimizers = build_optimizers(m, arm, lr, muon_lr, wd)
    schedulers = [build_schedulers(o, max_iters, warmup_steps) for o in optimizers]


    for step in range(max_iters + 1): # + 1 so we can eval on our final step

        if step % eval_interval == 0 or step == max_iters:
            wiki_loss = evaluate(m, *wiki_val)
            fineweb_loss = evaluate(m, *fineweb_val)
            print(f"step: {step}/{max_iters} | train loss: {train_loss:.4f} | wiki ppl: {math.exp(wiki_loss):.3f} | fineweb loss: {fineweb_loss:.4f}")
            # reopened each eval so the row is on disk even if the run dies later
            with open(path + ".csv", "a", newline="") as f:
                tokens_seen = step * batch_size * block_size
                csv.writer(f).writerow([step, train_loss, wiki_loss, math.exp(wiki_loss), fineweb_loss, train_time, tokens_seen])
        if step == max_iters:
            break

        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()

        idx = order[step * batch_size : (step + 1) * batch_size]
        xb, yb = X[idx].to(device), Y[idx].to(device)
        logits, loss = m(xb, yb)

        for o in optimizers: o.zero_grad(set_to_none=True)
        loss.backward()

        weights = [1.0] * len(optimizers)
        if arm == "warmup":
            alpha = min(step / switch_steps, 1.0) # Muon's share of the hidden matrix update
            weights = [alpha, 1.0, 1.0 - alpha] # muon, adamw on the rest, adamw on hidden
        for o, w in zip(optimizers, weights):
            scheduled_lr = o.param_groups[0]["lr"]
            o.param_groups[0]["lr"] = scheduled_lr * w
            o.step()
            o.param_groups[0]["lr"] = scheduled_lr # the scheduler builds on the unscaled lr
        for s in schedulers: s.step()

        if device == "cuda": torch.cuda.synchronize()
        train_time += time.perf_counter() - t0
        train_loss = loss.item()

    torch.save({
        "model": m.state_dict(),
        "optimizers": [o.state_dict() for o in optimizers],
        "config": config,
    }, path + ".pt")
    print(f"saved {path}.json / .csv / .pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, choices=["adamw", "muon", "warmup"])
    ap.add_argument("--lr", type=float)
    ap.add_argument("--muon_lr", type=float)
    ap.add_argument("--switch_steps", type=int)
    ap.add_argument("--wd", type=float)
    ap.add_argument("--warmup_steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ckpt", type=str)


    args = ap.parse_args()
    train(arm=args.arm, lr=args.lr, muon_lr=args.muon_lr, switch_steps=args.switch_steps, wd=args.wd, seed=args.seed, warmup_steps=args.warmup_steps, ckpt=args.ckpt)
