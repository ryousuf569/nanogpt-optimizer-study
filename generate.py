import torch
from data.data import encode, decode
from model.v2 import BiGramLanguageModel, device

weights = "finetuning_runs/opt=adamw_lr=0.001_wd=0.1_warmup_steps=1000_max_iters=52000_seed=0.pt"
max_new_tokens = 20

model = BiGramLanguageModel().to(device)
model.load_state_dict(torch.load(weights, map_location=device, weights_only=True)["model"])
model.eval()

prompt = input("prompt: ") or "\n"
context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
with torch.no_grad():
    print(decode(model.generate(context, max_new_tokens)[0].tolist()))
