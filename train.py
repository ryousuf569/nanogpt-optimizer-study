import torch
import argparse, time
from data import get_batch, encode, decode
from v2 import BiGramLanguageModel, device

eval_iters = 200

@torch.no_grad() # tells pytorch we will not do any .backward calculations on it so it can be more efficient
def estimate_loss(m):
    out = {}
    m.eval() # sets model to eval phase
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split) # picks the split
            X, Y = X.to(device), Y.to(device)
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
        return [torch.optim.Muon(muon_params, lr=muon_lr, weight_decay=wd, adjust_lr_fn="match_rms_adamw"),
                torch.optim.AdamW(adamw_params, lr=lr, weight_decay=wd),]

def train(opt, lr, muon_lr, wd, seed, max_iters):

    m = BiGramLanguageModel().to(device)
    train_time = 0.0
    torch.manual_seed(seed)
    optimizers = build_optimizers(m, opt, lr, muon_lr, wd)


    for step in range(max_iters + 1):

        if step % eval_iters == 0:
            losses = estimate_loss(m)
            print(f"step: {step} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f} ")
        if step == max_iters:
            break

        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()

        xb, yb = get_batch("train")
        xb, yb = xb.to(device), yb.to(device)
        logits, loss = m(xb, yb)

        for o in optimizers: o.zero_grad(set_to_none=True)
        loss.backward()
        for o in optimizers: o.step()

        if device == "cuda": torch.cuda.synchronize()
        train_time += time.perf_counter() - t0

    print(loss.item(), train_time)
        

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", type=str)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--muon_lr", type=float)
    ap.add_argument("--max_iters", type=int)
    ap.add_argument("--wd", type=float)
    ap.add_argument("--seed", type=int)


    args = ap.parse_args()
    train(opt=args.opt, lr=args.lr, muon_lr=args.muon_lr, seed=args.seed, wd=args.wd, max_iters=args.max_iters)