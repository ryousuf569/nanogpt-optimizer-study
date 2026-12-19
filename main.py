import torch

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

print(encode("bunior"))
print(decode([40, 59, 52, 47, 53, 56]))

# we're gna encode the entire tinyshakespeare using torch

data = torch.tensor