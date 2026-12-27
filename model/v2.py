import torch
import torch.nn as nn
from torch.nn import functional as F
from data.data import *

# block_size and batch_size come from main (get_batch uses them)
n_embed = 512 # number of embedding dimensions
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
n_head = 8
n_layers = 6
dropout = 0.0 # with about one pass over the data the model has little chance to memorize, ergo dropout might hurt learning

class Head(nn.Module):
    # one head of self attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)

    def forward(self, x):
        k = self.key(x) # (B,T,head_size)
        q = self.query(x) # (B,T,head_size)
        v = self.value(x) # (B,T,head_size)

        # scaling, causal mask, softmax and attention dropout all happen in here
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout if self.training else 0.0)
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (F.linear(x, torch.cat([getattr(h, n).weight for h in self.heads])).view(B, T, len(self.heads), -1).transpose(1, 2) for n in ("query", "key", "value"))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout if self.training else 0.0)
        return self.dropout(self.proj(out.transpose(1, 2).reshape(B, T, C)))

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