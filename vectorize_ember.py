# vectorize_ember.py -- low-memory replacement for ember.create_vectorized_features
# Same output files and row order as EMBER's version, but uses a few workers
# and opens the output memmap once in the main process.
import os
import json
import multiprocessing as mp
import numpy as np
from tqdm import tqdm
from ember.features import PEFeatureExtractor

DATA_DIR = os.environ.get("EMBER_DIR", "Data/ember")   # run from the repo root, or set EMBER_DIR
FEATURE_VERSION = 1
WORKERS = 4

_extractor = None

def init_worker():
    global _extractor
    _extractor = PEFeatureExtractor(feature_version=FEATURE_VERSION)

def process_line(line):
    raw = json.loads(line)
    return raw["label"], _extractor.process_raw_features(raw).astype(np.float32)

def read_lines(paths):
    for p in paths:
        with open(p) as f:
            for line in f:
                yield line

def vectorize_subset(name, paths):
    nrows = sum(1 for _ in read_lines(paths))
    dim = PEFeatureExtractor(feature_version=FEATURE_VERSION).dim
    X = np.memmap(f"{DATA_DIR}/X_{name}.dat", dtype=np.float32, mode="w+", shape=(nrows, dim))
    y = np.memmap(f"{DATA_DIR}/y_{name}.dat", dtype=np.float32, mode="w+", shape=(nrows,))
    with mp.Pool(WORKERS, initializer=init_worker) as pool:
        rows = pool.imap(process_line, read_lines(paths), chunksize=500)  # imap keeps file order
        for i, (label, vec) in enumerate(tqdm(rows, total=nrows, desc=name)):
            X[i] = vec
            y[i] = label
    X.flush(); y.flush()
    print(f"{name}: {nrows} rows x {dim} features")

if __name__ == "__main__":   # required on Windows for multiprocessing
    train = [f"{DATA_DIR}/train_features_{i}.jsonl" for i in range(6)]
    test = [f"{DATA_DIR}/test_features.jsonl"]
    vectorize_subset("train", train)
    vectorize_subset("test", test)