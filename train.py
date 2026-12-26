import torch
import argparse
from main import get_batch, encode, decode
from v2 import BiGramLanguageModel, device

lr = 3e-4
muon_lr = 2e-2
eval_iters = 200
max_iters = 5000

m = BiGramLanguageModel().to(device)

# Muon only handles 2D matrices, so it gets the hidden weights inside the blocks.
# Embeddings, output head, norms and biases stay on AdamW.
muon_params = [p for n, p in m.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
adamw_params = [p for n, p in m.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]

adamw = torch.optim.AdamW(adamw_params, lr=lr)
muon = torch.optim.Muon(muon_params, lr=muon_lr, weight_decay=0.01, adjust_lr_fn="match_rms_adamw")

@torch.no_grad() # tells pytorch we will not do any .backward calculations on it so it can be more efficient
def estimate_loss():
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

def train(opt):
    if opt == "adamw":
        print("AdamW Optimization")
        for iter in range(max_iters):

            if iter % eval_iters == 0:
                losses = estimate_loss()
                print(f"step: {iter} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f} ")

            xb, yb = get_batch("train")
            xb, yb = xb.to(device), yb.to(device)

            logits, loss = m(xb, yb)
            adamw.zero_grad(set_to_none=True)
            loss.backward()
            adamw.step()

    elif opt == "muon":
        print("Muon Optimization")
        for iter in range(max_iters):

            if iter % eval_iters == 0:
                losses = estimate_loss()
                print(f"step: {iter} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f} ")

            xb, yb = get_batch("train")
            xb, yb = xb.to(device), yb.to(device)

            logits, loss = m(xb, yb)
            muon.zero_grad(set_to_none=True)
            adamw.zero_grad(set_to_none=True)
            loss.backward()
            muon.step()
            adamw.step()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", type=str, help="which optimizer we use")

    args = ap.parse_args()
    train(opt=args.optimizer)