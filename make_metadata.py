import os
import json
import pandas as pd
from tqdm import tqdm

DATA_DIR = os.environ.get("EMBER_DIR", "Data/ember")   # run from the repo root, or set EMBER_DIR
KEYS = ["sha256", "appeared", "label", "avclass"]   # avclass may not exist in 2017 data

def read_meta(paths, subset):
    rows = []
    for p in paths:
        with open(p) as f:
            for line in tqdm(f, desc=p.split("/")[-1]):
                raw = json.loads(line)
                rec = {k: raw[k] for k in KEYS if k in raw}
                rec["subset"] = subset
                rows.append(rec)
    return rows

if __name__ == "__main__":
    train = [f"{DATA_DIR}/train_features_{i}.jsonl" for i in range(6)]
    test = [f"{DATA_DIR}/test_features.jsonl"]
    meta = pd.DataFrame(read_meta(train, "train") + read_meta(test, "test"))
    meta.to_csv(f"{DATA_DIR}/metadata.csv")
    print(meta.shape)
    print(meta.head())