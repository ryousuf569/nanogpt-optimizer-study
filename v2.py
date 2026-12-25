import torch
import torch.nn as nn
from torch.nn import functional as F
from main import *

torch.manual_seed(1337)
block_size = 8 # the size of the random chunks we'll train the transformer on (could also be context_length)
batch_size = 4 # how many independent sequences are we seeing in parallel
eval_iters = 200
max_iters = 14000
n_embed = 32 # number of embedding dimensions

class Head(nn.Module):
    # one head of self attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x) # (B,T,C)
        q = self.query(x) # (B,T,C)

        weights = q @ k.transpose(-2, -1) * C**-0.5 # (B,T,T)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)

        v = self.value(x)
        out = weights @ v
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super.__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embed, n_embed)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out

class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embed, 4 * n_embed), 
                                 nn.ReLU(),
                                 nn.Linear(4 * n_embed, n_embed),)

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):

    def __init__(self, n_embed, n_head):
            super().__init__()
            head_size = n_embed // n_head
            self.sa = MultiHeadAttention(n_head, head_size)
            self.ffwd = FeedForward(n_embed)

    def forward(self, x):
        x = x + self.sa(x)
        x = x + self.ffwd(x)
        return x


class BiGramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # each token directly reads of its logits for the next token from the table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)

        # each pos from [0, block_size-1] would get its own embedding vector
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(Block(n_embed, n_head=4),
                                    Block(n_embed, n_head=4),
                                    Block(n_embed, n_head=4))
        self.lang_model_head = nn.Linear(n_embed, vocab_size)

    def forward(self, inputs, targets=None):

        B, T = inputs.shape

        token_embeddings = self.token_embedding_table(inputs) # tensor of shape (Batch, Time, Channel) so 4,8,65
        positional_embeddings = self.position_embedding_table(torch.arange(T)) # positional context (T, C)
        x = token_embeddings + positional_embeddings # (B, T, C)
        x = self.blocks(x)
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

m = BiGramLanguageModel()
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

@torch.no_grad() # tells pytorch we will not do any .backward calculations on it so it can be more efficient
def estimate_loss():
    out = {}
    m.eval() # sets model to eval phase
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split) # picks the split
            logits, loss = m(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out


print(decode(m.generate(inputs=torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))

for iter in range(max_iters):

    if iter % eval_iters == 0:
        losses = estimate_loss()
        print(f"step: {iter} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f} ")

    xb, yb = get_batch("train")

    logits, loss = m(xb, yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

print(decode(m.generate(inputs=torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))