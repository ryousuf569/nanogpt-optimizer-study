# Does a warmup close the Adam to Muon fine-tuning gap?

Say you have a model that was pretrained with AdamW, and you want to fine-tune it with Muon, a newer optimizer. Is that a problem?

[Qu et al.](https://arxiv.org/abs/2605.10468) found that it is, a little. Muon does slightly worse than just sticking with Adam. They guessed that easing into the switch with a warmup might help, but they didn't try it. So I did, on a small model.

![Validation perplexity during fine-tuning, and each arm's difference from AdamW](figs/ft_val_ppl.png)

Look at the right panel. Each line is "this optimizer minus AdamW", so zero means a tie and above zero means worse (perplexity is $e^{\text{loss}}$, lower is better).

Fifty steps after a hard switch to Muon (orange), it is **0.65 perplexity behind** AdamW. By step 100 most of that is gone, around steps 150 to 300 Muon is even slightly ahead, and by the end it has fallen a bit behind again. The green line, where I blend from AdamW into Muon, has no spike at all.

I only measured every 50 steps, so I don't know the exact shape of that spike. But the trouble clearly starts right at the switch.

## Why would switching hurt?

Both optimizers take a "steepest" step downhill, but they measure the size of a step differently.

Ignoring momentum, Adam is close to taking the sign of the gradient: every single weight moves by about the same amount. Muon looks at a whole weight matrix at once. It keeps a momentum buffer $M_t$ and updates with

$$M_t = \mu M_{t-1} + G_t, \qquad W \leftarrow W - \eta \, \mathrm{NS}(M_t)$$

Here NS (a few Newton-Schulz iterations) approximates $UV^\top$, where $M_t = U \Sigma V^\top$ is the SVD. So it keeps the directions and sets all the singular values to about 1. No single direction gets to dominate the step.

So at the moment of the switch, two things happen. Every hidden matrix suddenly gets a very different kind of update, and Muon's momentum buffer is empty.

The blend deals with both. Both optimizers see every gradient from step 0, and I slide the weight from one to the other:

$$\alpha_t = \min(t / T_{\text{switch}}, \ 1), \qquad \eta^{\text{Muon}}_t = \alpha_t \, \eta_t, \qquad \eta^{\text{AdamW}}_t = (1 - \alpha_t) \, \eta_t$$

Here $\eta_t$ is the usual scheduled learning rate. At the start the update is pure AdamW while Muon quietly builds up momentum. At $t = T_{\text{switch}}$ it is pure Muon. This only applies to the 2D weight matrices inside the transformer blocks. Everything else stays on AdamW the whole time.

## The setup

* **Model:** a 6 layer, 23M parameter GPT in the style of nanoGPT, with my own 4,000 token tokenizer.
* **Pretraining:** AdamW for 52,000 steps on FineWeb-Edu (about 426M tokens, 6.3 hours on a GTX 1660 Ti).
* **Fine-tuning:** one epoch of WikiText-2, which is 437 steps.
* **Three arms:** AdamW, Muon with a hard switch, and the blend.

I picked learning rates on the validation set, then ran each arm with 3 seeds. A seed only changes the order of the data, and all arms with the same seed see the same batches in the same order.

## Results

| Arm | Test perplexity (lower is better) | FineWeb-Edu loss after | Time (s) |
|---|---|---|---|
| AdamW | 15.348 ± 0.011 | 3.278 ± 0.004 | 187 |
| Muon (hard switch) | 15.377 ± 0.009 | 3.282 ± 0.004 | 255 |
| Blend ($T_{\text{switch}} = 218$) | **15.330 ± 0.009** | 3.283 ± 0.005 | 257 |

Before fine-tuning, the model scored 28.39 on WikiText-2 validation and had a FineWeb-Edu loss of 2.833.

The hard switch ends up worse than AdamW, the same direction Qu et al. saw. My gap is about 9 times smaller than theirs (0.001 vs 0.009, after dividing by the starting perplexity). One likely reason is that my model is 25 times smaller.

The blend finishes slightly ahead of AdamW. These are tiny differences, only two or three times the noise between seeds. What makes me take them a bit seriously is that they go the same way every time: Muon lost to AdamW in all 3 seeds, and the blend beat AdamW in all 3.

## What about forgetting?

Fine-tuning on new data usually makes a model worse at the old data. I checked this with the loss on a slice of FineWeb-Edu that the model didn't train on.

![WikiText-2 perplexity against FineWeb-Edu loss, one point per learning rate](figs/ft_frontier.png)

Each point is one run, and down and to the left is better. The learning rate moves you a long way along the curve. For AdamW, going from $10^{-5}$ to $10^{-3}$ takes the FineWeb-Edu loss from 2.882 to 3.668. The optimizer barely matters: at the chosen settings all three arms are within 0.005 of each other, which is about the size of the noise.

The low learning rate Muon points look worse than AdamW, but in those runs the rest of the model was on a different learning rate ($3 \cdot 10^{-4}$), so I don't read much into that.

## How long should the warmup be?

![Final validation perplexity against blend length](figs/ft_switch_steps.png)

I tried blending over 10%, 25% and 50% of the epoch (44, 109 and 218 steps). All three beat the hard switch and land level with or just below AdamW. Note how zoomed in the y axis is.

I expected longer blends to help more, and they didn't really. My guess is that Muon mainly needs to get past its empty buffer. With momentum 0.95 it averages over roughly the last 20 gradients, and even the shortest blend covers that. The 44 and 109 step runs only have one seed each.

## Before you believe this too much

* The model is small and so is the effect.
* Three seeds, one starting checkpoint, one task.
* The blend reused the learning rates from the other two arms. I didn't tune it on its own, and I didn't tune Muon's two learning rates together.
* Blending two updates that point in different directions gives a smaller step. Some of the benefit might just be from that. A plain learning rate warmup on Muon is the control I still need to run.
* The blend is about 37% slower than AdamW and has to store a second optimizer state.

## Running it

You need PyTorch (new enough to have `torch.optim.Muon`), `tokenizers`, `pyarrow`, `numpy`, `pandas` and `matplotlib`. Run everything from the root of the repo.

**Get the data.** The FineWeb-Edu file is too big for the repo, so download it yourself (about 981 MB):

[000_00014.parquet from FineWeb-Edu, CC-MAIN-2024-10](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/data/CC-MAIN-2024-10/000_00014.parquet)

Make a folder called `data/fineweb/` and put the file there, so you have `data/fineweb/000_00014.parquet`. WikiText-2 is already in the repo.

```bash
# 1. train the tokenizer (overwrites data/tokenizer.json)
python data/train_tokenizer.py

# 2. tokenize FineWeb-Edu into train.bin and val.bin
python data/prep.py data/fineweb/000_00014.parquet

# 3. pretrain the base model with AdamW
python train.py --opt adamw --lr 1e-3 --wd 0.1 --warmup_steps 1000 --max_iters 52000 --seed 0

# 4. run all the fine-tuning sweeps and seeds
python schedule_runs.py

# 5. score on the test set and make the plots
python eval_test.py
python plot_ft.py
```

The repo already has the `tokenizer.json` I used. You can skip step 1 to keep exactly the same tokens.

## Full write-up

The details, references and limitations are in the report: **[report.pdf](report.pdf)**

## All runs

These are all the runs we did.

Every run below has a `.csv` (metrics over training) and a `.json` (full config) with the same name in its folder. Best rows for each comparison are in **bold**.

### 1. Base model pretraining (FineWeb-Edu)

| Run | Steps | Tokens | Best val loss | Train time |
|---|---|---|---|---|
| `opt=adamw_lr=0.001_wd=0.1_warmup_steps=1000_max_iters=52000_seed=0` | 52,000 | ~426M | 2.8075 | ~6.3 h |

Config: 6 layers, width 512, 8 heads, context 512, batch 16, vocab 4,000 (own BPE), ~23M params. Stored in `finetuning_runs/` because it is the fine-tuning starting checkpoint.

### 2. Optimizer sanity check: Tiny Shakespeare pretraining (`runs/`)

All runs: 5,000 steps, 250 warmup steps, wd 0.1. Metric is best val loss.

**AdamW learning-rate sweep**

| lr | Seeds | Best val loss | Time (s) |
|---|---|---|---|
| 3e-4 | 0 | 1.6643 | 249 |
| 6e-4 | 0 | 1.5577 | 250 |
| 1e-3 | 0 | 1.5182 | 252 |
| 2e-3 | 0 / 1 / 2 | 1.4950 / 1.4929 / 1.4915 | ~254 |
| **4e-3** | 0 / 1 / 2 | **1.4903 / 1.4813 / 1.4753** | ~236 |
| 8e-3 | 0 | 1.4940 | 240 |

**Muon, tied learning rates (`lr` = `muon_lr`)**

| lr = muon_lr | Seeds | Best val loss | Time (s) |
|---|---|---|---|
| 3e-4 | 0 | 1.6431 | 593 |
| 6e-4 | 0 | 1.5433 | 592 |
| 1e-3 | 0 | 1.5102 | 596 |
| 2e-3 | 0 | 1.4963 | 606 |
| 4e-3 | 0 | 1.4789 | 607 |
| **8e-3** | 0 / 1 / 2 | **1.4729 / 1.4740 / 1.4692** | ~602 |

**Muon, two-LR grid (`lr` = AdamW group, `muon_lr` = hidden matrices), seed 0**

| lr \ muon_lr | 3e-4 | 6e-4 | 1e-3 | 2e-3 | 8e-3 |
|---|---|---|---|---|---|
| 3e-4 | 1.6431 | | | | 1.5059 |
| 6e-4 | | 1.5433 | | | 1.4942 |
| 1e-3 | | | 1.5102 | | 1.4881 |
| 2e-3 | 1.6014 | 1.5302 | 1.5051 | 1.4963 | 1.4826 |
| 8e-3 | 1.5615 | 1.5209 | 1.4978 | 1.4839 | **1.4729** |

Extra seeds also run for (lr 2e-3, muon_lr 8e-3): seeds 1 / 2 = 1.4789 / 1.4723.

### 3. Fine-tuning on WikiText-2 (`finetuning_runs/`)

All runs start from the base checkpoint above: 1 epoch (437 steps), batch 16, context 512, 22 LR-warmup steps, wd 0.1. Base model before fine-tuning: WikiText-2 val PPL 28.39, FineWeb-Edu loss 2.833. Metrics are at the final step.

**AdamW learning-rate sweep (seed 0)**

| lr | Wiki val PPL | FineWeb loss | Time (s) |
|---|---|---|---|
| 1e-5 | 18.778 | 2.882 | 187 |
| 3e-5 | 17.224 | 2.945 | 187 |
| 1e-4 | 16.022 | 3.081 | 187 |
| **3e-4** | **15.326** | 3.281 | 187 |
| 1e-3 | 15.530 | 3.668 | 187 |

**Muon (hard switch) sweep: `lr` (AdamW group) fixed at 3e-4, seed 0**

| muon_lr | Wiki val PPL | FineWeb loss | Time (s) |
|---|---|---|---|
| 1e-5 | 16.963 | 3.078 | 253 |
| 3e-5 | 16.574 | 3.092 | 254 |
| 1e-4 | 15.910 | 3.148 | 255 |
| **3e-4** | **15.353** | 3.286 | 255 |
| 1e-3 | 15.442 | 3.626 | 255 |

**Warmup (linear AdamW→Muon blend) length sweep: lr = muon_lr = 3e-4, seed 0**

| switch_steps | Share of epoch | Wiki val PPL | FineWeb loss | Time (s) |
|---|---|---|---|---|
| 44 | 10% | 15.331 | 3.282 | 257 |
| 109 | 25% | 15.317 | 3.286 | 257 |
| 218 | 50% | 15.317 | 3.288 | 257 |

**Final configs, 3 seeds (val from training logs, test from `eval_test.py`)**

| Arm | Seed | Wiki val PPL | Wiki test PPL | FineWeb loss |
|---|---|---|---|---|
| AdamW (lr 3e-4) | 0 / 1 / 2 | 15.326 / 15.327 / 15.344 | 15.341 / 15.361 / 15.343 | 3.281 / 3.274 / 3.278 |
| Muon (3e-4 / 3e-4) | 0 / 1 / 2 | 15.353 / 15.350 / 15.357 | 15.373 / 15.388 / 15.371 | 3.286 / 3.279 / 3.281 |
| Warmup (switch 218) | 0 / 1 / 2 | 15.317 / 15.308 / 15.318 | 15.328 / 15.340 / 15.323 | 3.288 / 3.280 / 3.282 |

Summary (mean ± sd, test): AdamW 15.348 ± 0.011, Muon 15.377 ± 0.009, Warmup 15.330 ± 0.009. See `finetuning_runs/test_results.csv` and `figs/ft_table.md`.

### Run counts

| Group | Runs |
|---|---|
| Base pretraining | 1 |
| Tiny Shakespeare sanity check | 31 |
| Fine-tuning sweeps + seeds | 19 |
| **Total** | **51** |
