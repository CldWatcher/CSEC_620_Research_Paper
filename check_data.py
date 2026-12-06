# check_data.py -- sanity checks + counts for Table II
import os
import json
import numpy as np
import pandas as pd
import ember

DATA_DIR = os.environ.get("EMBER_DIR", "Data/ember")   # run from the repo root, or set EMBER_DIR

X_train, y_train, X_test, y_test = ember.read_vectorized_features(DATA_DIR, feature_version=1)
meta = pd.read_csv(f"{DATA_DIR}/metadata.csv", index_col=0)
m_train = meta[meta["subset"] == "train"]
m_test = meta[meta["subset"] == "test"]

print("shapes:", X_train.shape, X_test.shape)
# Rows in X/y must be in the same order as metadata, or the month splits will be wrong
assert len(m_train) == len(y_train) and len(m_test) == len(y_test)
assert (m_train["label"].values == y_train).all(), "train order mismatch"
assert (m_test["label"].values == y_test).all(), "test order mismatch"
print("row order matches metadata")

# Expected from the EMBER paper: train 300k mal / 300k benign / 300k unlabeled, test 100k / 100k
for name, y in [("train", y_train), ("test", y_test)]:
    vals, counts = np.unique(y, return_counts=True)
    print(name, dict(zip(vals.astype(int).tolist(), counts.tolist())))

# Month x label table (label: 1 = malicious, 0 = benign, -1 = unlabeled)
table = pd.crosstab(meta["appeared"], [meta["subset"], meta["label"]])
print(table)
table.to_csv("month_label_counts.csv")

json.dump({"month_label_counts": {f"{s}|{l}": col.to_dict()
                                  for (s, l), col in table.items()}},
          open("data_counts.json", "w"), indent=2)
print("saved month_label_counts.csv and data_counts.json")