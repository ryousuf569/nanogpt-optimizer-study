import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from pathlib import Path
import numpy as np

block_size = 512 # the size of the random chunks we'll train the transformer on (could also be context_length)
batch_size = 16 # how many independent sequences are we seeing in parallel


data_dir = Path(__file__).parent # so paths work no matter where you run from

tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json")) # built by train_tokenizer.py

vocab_size = tokenizer.get_vocab_size() # possible elements of our sequences

def encode(string: str) -> list:
    # take a string and map into a list on integers
    return tokenizer.encode(string).ids

def decode(lst: list) -> str:
    # reverse of encode
    return tokenizer.decode(lst, skip_special_tokens=False)

# we're gna encode the entire tinyshakespeare using torch

# memmap reads from the .bin files on disk (made by prep.py) without loading them into RAM
train_data = np.memmap(data_dir / "fineweb" / "train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap(data_dir / "fineweb" / "val.bin", dtype=np.uint16, mode="r")

x = train_data[:block_size] # inputs to the transformer
y = train_data[1:block_size+1] # next block_size chars, so its offset by 1
# [1 2 3 4 5 6 7 8]
# [2 3 4 5 6 7 8 9] x and y would look like that hypothetically
# so y would be the target for each x respectively


"""
for token in range(block_size):
    context = x[:token+1] # up to t and including t
    target = y[token]
    print(f"when context is {context} target is {target}")

    
when context is tensor([18]) target is 47
when context is tensor([18, 47]) target is 56
when context is tensor([18, 47, 56]) target is 57
when context is tensor([18, 47, 56, 57]) target is 58
when context is tensor([18, 47, 56, 57, 58]) target is 1
when context is tensor([18, 47, 56, 57, 58,  1]) target is 15
when context is tensor([18, 47, 56, 57, 58,  1, 15]) target is 47
when context is tensor([18, 47, 56, 57, 58,  1, 15, 47]) target is 58
"""

# this is basic intuition on how our transformer learns 

def get_batch(split):
    data = train_data if split == "train" else val_data # which data set to get

    # gives us a num from zero to len(data)- block_size to use as an offset in our data
    # we use - block_size so the last possible integer we can get is an index with block_size-1
    # positions ahead of it 
    i = torch.randint(len(data)- block_size, (batch_size,))  # this batch size param tell how many nums to generate

    # torch.stack joins a list of X tensors of len N to make one tenser of shape (X,N)
    # pytorch wants int64 token ids, so each chunk gets converted from uint16
    x = torch.stack([torch.from_numpy(data[idx:idx+block_size].astype(np.int64)) for idx in i.tolist()])
    y = torch.stack([torch.from_numpy(data[idx+1:idx+block_size+1].astype(np.int64)) for idx in i.tolist()])

    return x,y
