import torch
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

def build_optimizers(model, opt, lr, muon_lr, wd):
    if opt == "adamw":
        # baseline: one AdamW over every parameter
        return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)]

    elif opt in ("muon", "warmup"):
        # Muon: hidden 2D matrices inside the blocks; AdamW: everything else
        muon_params  = [p for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        adamw_params = [p for n, p in model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
        print("Muon:", [n for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2],
              "\nAdamW:", [n for n, p in model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)])
        optimizers = [torch.optim.Muon(muon_params, lr=muon_lr, weight_decay=wd, adjust_lr_fn="match_rms_adamw"),
                      torch.optim.AdamW(adamw_params, lr=lr, weight_decay=wd),]
        # warmup also needs AdamW on the hidden matrices to hand over from
        if opt == "warmup": optimizers.append(torch.optim.AdamW(muon_params, lr=lr, weight_decay=wd))
        return optimizers

def build_schedulers(opt, max_iters, warmup_steps):
    warmup = LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    decay = CosineAnnealingLR(opt, T_max=max_iters-warmup_steps, eta_min=opt.defaults["lr"] * 0.1)
    return SequentialLR(opt, schedulers=[warmup, decay], milestones=[warmup_steps])
