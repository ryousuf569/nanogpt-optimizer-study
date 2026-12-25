import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)
block_size = 256 # the size of the random chunks we'll train the transformer on (could also be context_length)
batch_size = 64 # how many independent sequences are we seeing in parallel


with open('input.txt', 'r', encoding='utf-8') as t:
    text = t.read()

chars = sorted(list(set(text))) # characters in our dataset
vocab_size = len(chars) # possible elements of our sequences

'''
Our tokenizer is a one-to-one mapping M: Char -> Int with vocab size 64.
More attention compute but tokens dont get left out (if that makes sense)
For tactiball its a good idea to tokenize yourself as well. But for any language task,
use OpenAI or Google tokenizers
'''

_encode = {char:i for i,char in enumerate(chars)} # map each char into a number
_decode = {i:char for i,char in enumerate(chars)} # same thing but backwards

def encode(string: str) -> list:
    # take a string and map into a list on integers
    return [_encode[c] for c in string]

def decode(lst: list) -> str:
    # reverse of encode
    return ''.join([_decode[i] for i in lst]) # the ''.join() is for outputting a string

# we're gna encode the entire tinyshakespeare using torch

data = torch.tensor(encode(text), dtype=torch.long)
split = int(0.9*len(data))
train_data = data[:split]
val_data = data[split:]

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
    x = torch.stack([data[idx:idx+block_size] for idx in i])
    y = torch.stack([data[idx+1:idx+block_size+1] for idx in i])

    return x,y
