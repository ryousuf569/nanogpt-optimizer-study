import torch
import argparse, csv, json, os, time, warnings
from data.data import get_batch, encode, decode, batch_size, block_size, vocab_size
from model.v2 import BiGramLanguageModel, device, n_embed, n_head, n_layers, dropout
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# SequentialLR passes `epoch` to its child schedulers internally, so this warning isn't from our code
warnings.filterwarnings("ignore", message="The epoch parameter in `scheduler.step", category=UserWarning)

eval_interval = 500
eval_iters = 100 
run_dir = "finetuning_runs"
# mixed precision: forward pass runs in fp16 on the GPU, weights stay float32
amp = lambda: torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda")

@torch.no_grad() # tells pytorch we will not do any .backward calculations on it so it can be more efficient
def estimate_loss(m):
    out = {}
    m.eval() # sets model to eval phase
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split) # picks the split
            X, Y = X.to(device), Y.to(device)
            with amp():
                logits, loss = m(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out

def build_optimizers(model, opt, lr, muon_lr, wd):
    if opt == "adamw":
        # baseline: one AdamW over every parameter
        return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)]

    elif opt == "muon":
        # Muon: hidden 2D matrices inside the blocks; AdamW: everything else
        muon_params  = [p for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        adamw_params = [p for n, p in model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
        print("Muon:", [n for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2],
              "\nAdamW:", [n for n, p in model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)])
        return [torch.optim.Muon(muon_params, lr=muon_lr, weight_decay=wd, adjust_lr_fn="match_rms_adamw"),
                torch.optim.AdamW(adamw_params, lr=lr, weight_decay=wd),]

def build_schedulers(opt, max_iters, warmup_steps):
    warmup = LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    decay = CosineAnnealingLR(opt, T_max=max_iters-warmup_steps, eta_min=opt.defaults["lr"] * 0.1)
    return SequentialLR(opt, schedulers=[warmup, decay], milestones=[warmup_steps])

def run_name(config):
    keys = ["opt", "lr", "muon_lr", "wd", "warmup_steps", "max_iters", "seed"]
    if config["opt"] != "muon": keys.remove("muon_lr") # unused by adamw
    return "_".join(f"{k}={config[k]}" for k in keys)

def train(opt, lr, muon_lr, wd, seed, max_iters, warmup_steps):

    config = {
        "opt": opt, "lr": lr, "muon_lr": muon_lr, "wd": wd, "seed": seed,
        "max_iters": max_iters, "warmup_steps": warmup_steps, "eval_iters": eval_iters, "eval_interval": eval_interval,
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
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "train_time", "tokens_seen"])

    torch.manual_seed(seed)
    m = BiGramLanguageModel().to(device)
    train_time = 0.0
    optimizers = build_optimizers(m, opt, lr, muon_lr, wd)
    schedulers = [build_schedulers(opt, max_iters, warmup_steps) for opt in optimizers]
    # scales the loss up so small fp16 gradients don't round to zero
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")


    for step in range(max_iters + 1): # + 1 so we can eval on our final step

        if step % eval_interval == 0:
            losses = estimate_loss(m)
            print(f"step: {step} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f} ")
            # reopened each eval so the row is on disk even if the run dies later
            with open(path + ".csv", "a", newline="") as f:
                tokens_seen = step * batch_size * block_size
                csv.writer(f).writerow([step, losses['train'].item(), losses['val'].item(), train_time, tokens_seen])
        if step == max_iters:
            break

        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()

        xb, yb = get_batch("train")
        xb, yb = xb.to(device), yb.to(device)
        with amp():
            logits, loss = m(xb, yb)

        for o in optimizers: o.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for o in optimizers: scaler.step(o) # unscales, skips the step if grads overflowed
        scaler.update()
        for s in schedulers: s.step()

        if device == "cuda": torch.cuda.synchronize()
        train_time += time.perf_counter() - t0

    print(loss.item(), train_time)

    torch.save({
        "model": m.state_dict(),
        "optimizers": [o.state_dict() for o in optimizers], # muon runs have two
        "config": config,
    }, path + ".pt")
    print(f"saved {path}.json / .csv / .pt")
        

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", type=str)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--muon_lr", type=float)
    ap.add_argument("--max_iters", type=int)
    ap.add_argument("--wd", type=float)
    ap.add_argument("--warmup_steps", type=int)
    ap.add_argument("--seed", type=int)


    args = ap.parse_args()
    train(opt=args.opt, lr=args.lr, muon_lr=args.muon_lr, seed=args.seed, wd=args.wd, max_iters=args.max_iters, warmup_steps=args.warmup_steps)