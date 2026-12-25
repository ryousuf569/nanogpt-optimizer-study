import torch
import torch.nn as nn
from torch.nn import functional as F
from main import *

torch.manual_seed(1337)
# block_size and batch_size come from main (get_batch uses them)
eval_iters = 200
max_iters = 5000
n_embed = 384 # number of embedding dimensions
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
n_head = 6
n_layers = 6
dropout = 0.2
lr = 3e-4

class Head(nn.Module):
    # one head of self attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x) # (B,T,C)
        q = self.query(x) # (B,T,C)

        weights = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5# (B,T,T)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        v = self.value(x)
        out = weights @ v
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):

    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embed, 4 * n_embed), 
                                 nn.ReLU(),
                                 nn.Linear(4 * n_embed, n_embed),
                                 nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):

    def __init__(self, n_embed, n_head):
        super().__init__()
        head_size = n_embed // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embed)
        self.layer_norm1 = nn.LayerNorm(n_embed)
        self.layer_norm2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa(self.layer_norm1(x))
        x = x + self.ffwd(self.layer_norm2(x))
        return x


class BiGramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # each token directly reads of its logits for the next token from the table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)

        # each pos from [0, block_size-1] would get its own embedding vector
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head=n_head) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lang_model_head = nn.Linear(n_embed, vocab_size)

    def forward(self, inputs, targets=None):

        B, T = inputs.shape

        token_embeddings = self.token_embedding_table(inputs) # tensor of shape (Batch, Time, Channel) so 4,8,65
        positional_embeddings = self.position_embedding_table(torch.arange(T, device=inputs.device)) # positional context (T, C)
        x = token_embeddings + positional_embeddings # (B, T, C)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lang_model_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:  
            # In the PyTorch docs, if you have multi-dim logits it wants C for its second dim 
            # in the tensor when feeding it into cross_entropy, so we flatten it or move things around
            B,T,C = logits.shape
            logits = logits.view(B*T, C) # in this case we flatten batch and blocks in to one dim of 32 entries
            targets = targets.view(B*T) 
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, inputs, max_new_tokens):
        # inputs is (B, T) in the current context
        for _ in range(max_new_tokens):

            # only the last block_size tokens pass through into the context window
            input_cond = inputs[:, -block_size:]

            logits, loss = self(input_cond)

            # focus on the last step
            logits = logits[:, -1, :] # Becomes (B, C)

            # apply softmax to get the probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)

            #sample from the distribution
            input_next = torch.multinomial(probs, num_samples=1)

            # append sampled index to the running sequence
            inputs = torch.cat((inputs, input_next), dim=1) #(B, T+1)

        return inputs

m = BiGramLanguageModel().to(device)
opt = torch.optim.AdamW(m.parameters(), lr)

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


print(decode(m.generate(inputs=torch.zeros((1, 1), dtype=torch.long, device=device), max_new_tokens=100)[0].tolist()))

for iter in range(max_iters):

    if iter % eval_iters == 0:
        losses = estimate_loss()
        print(f"step: {iter} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f} ")

    xb, yb = get_batch("train")
    xb, yb = xb.to(device), yb.to(device)

    logits, loss = m(xb, yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

prompt = "JULIET:\n"
context = torch.tensor(encode(prompt), dtype=torch.long, device=device).unsqueeze(0)

with torch.no_grad():
    generated_indices = m.generate(inputs=context, max_new_tokens=1000)[0].tolist()

output_text = decode(generated_indices)
with open('generated_output.txt', 'w', encoding='utf-8') as f:
    f.write(output_text)

print("Generation complete! Saved to generated_output.txt")