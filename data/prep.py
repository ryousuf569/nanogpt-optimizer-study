'''
Turns a FineWeb-Edu parquet file into train.bin and val.bin (uint16 token ids), saved next to it.
Usage: python prep.py path/to/000_00014.parquet
'''
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(str(Path(__file__).parent / "tokenizer.json"))
eot = tokenizer.token_to_id("<|endoftext|>")

source = Path(sys.argv[1])
with open(source.with_name("train.bin"), "wb") as train, open(source.with_name("val.bin"), "wb") as val:
    # read 1000 documents at a time so the whole file never has to fit in RAM
    batches = pq.ParquetFile(source).iter_batches(batch_size=1000, columns=["text"])
    for i, batch in enumerate(batches):
        ids = []
        for doc in tokenizer.encode_batch(batch.column("text").to_pylist()):
            ids += doc.ids + [eot]
        out = val if i % 20 == 0 else train # every 20th batch (5%) is held out
        np.array(ids, dtype=np.uint16).tofile(out)
        print(f"{(i + 1) * 1000} docs done", end="\r")
