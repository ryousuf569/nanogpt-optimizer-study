'''
Our tokenizer is byte-level BPE: it starts from the 256 possible bytes and keeps merging
the most common neighbouring pair into a new token until it has 4000 of them.
Common words become one token, and no character can ever be out of vocabulary.
Run this once before training. Rerunning it changes the token ids, so old weights stop matching.
'''
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from pathlib import Path

import pyarrow.parquet as pq

data_dir = Path(__file__).parent # so paths work no matter where you run from
batch = next(pq.ParquetFile(data_dir / "fineweb" / "000_00014.parquet").iter_batches(batch_size=50000, columns=["text"]))
text = "\n".join(batch.column("text").to_pylist())

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=4000,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    special_tokens=["<|endoftext|>"], # marks where one document ends
)
tokenizer.train_from_iterator(text.splitlines(keepends=True), trainer)
tokenizer.save(str(data_dir / "tokenizer.json"))
print(f"saved tokenizer.json with {tokenizer.get_vocab_size()} tokens")
