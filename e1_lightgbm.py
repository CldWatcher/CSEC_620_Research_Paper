# e1_lightgbm.py -- E1: reproduce the EMBER 2017 LightGBM baseline with frozen thresholds
#
# Two stages, run separately, with a git commit in between:
#   python e1_lightgbm.py thresholds   -> trains MAIN model (<=2017-09), picks thresholds on 2017-10
#   git add thresholds.json ... && git commit -m "Freeze thresholds"   (BEFORE touching the test set)
#   python e1_lightgbm.py test         -> scores the test set; also trains the full retrain for the AUC check
import os
import json
import sys
import time

import lief
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import ember

DATA_DIR = os.environ.get("EMBER_DIR", "Data/ember")   # run from the repo root, or set EMBER_DIR
VAL_MONTH = "2017-10"
FPR_TARGETS = [0.01, 0.001]
NUM_ROUNDS = 100                                  # EMBER baseline: LightGBM defaults, 100 rounds
PARAMS = {"objective": "binary", "seed": 0, "verbose": -1,
          "metric": ["binary_logloss", "auc"]}    # metric only affects logging, not training


def load():
    X_train, y_train, X_test, y_test = ember.read_vectorized_features(DATA_DIR, feature_version=1)
    meta = pd.read_csv(f"{DATA_DIR}/metadata.csv", index_col=0)
    months = meta.loc[meta["subset"] == "train", "appeared"].values
    assert len(months) == len(y_train)
    return X_train, y_train, X_test, y_test, months


def train(X, y, X_val=None, y_val=None):
    ds = lgb.Dataset(X, y)
    curve, kw = {}, {}
    if X_val is not None:
        kw = dict(valid_sets=[lgb.Dataset(X_val, y_val, reference=ds)], valid_names=["val"],
                  callbacks=[lgb.record_evaluation(curve)])
    model = lgb.train(PARAMS, ds, num_boost_round=NUM_ROUNDS, **kw)
    return model, curve


def thr_at_fpr(benign_scores, fpr):
    # score > threshold is called malicious, so about `fpr` of benign scores lie above it
    return float(np.quantile(benign_scores, 1 - fpr))


def stage_thresholds():
    X_train, y_train, _, _, months = load()
    labeled = y_train != -1
    early = np.where(labeled & (months < VAL_MONTH))[0]
    val = np.where(labeled & (months == VAL_MONTH))[0]
    print(f"early: {len(early)} rows, val: {len(val)} rows")

    X_val, y_val = np.asarray(X_train[val]), y_train[val]
    t0 = time.time()
    model, curve = train(np.asarray(X_train[early]), y_train[early], X_val, y_val)
    print(f"trained main model in {time.time() - t0:.0f}s")
    model.save_model("model_main_lgbm.txt")
    json.dump(curve, open("e1_val_curve_lgbm.json", "w"))        # convergence evidence

    s = model.predict(X_val)
    out = {
        "model": "lightgbm_main", "trained_on": f"labeled train months < {VAL_MONTH}",
        "val_month": VAL_MONTH,
        "n_early": {"malicious": int((y_train[early] == 1).sum()), "benign": int((y_train[early] == 0).sum())},
        "n_val": {"malicious": int((y_val == 1).sum()), "benign": int((y_val == 0).sum())},
        "val_roc_auc": float(roc_auc_score(y_val, s)),
        "thresholds": {str(f): thr_at_fpr(s[y_val == 0], f) for f in FPR_TARGETS},
        "params": PARAMS, "num_rounds": NUM_ROUNDS,
        "versions": {"lightgbm": lgb.__version__, "lief": lief.__version__, "numpy": np.__version__},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(out, open("thresholds.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("\nNOW COMMIT thresholds.json before running the test stage.")


def stage_test():
    frozen = json.load(open("thresholds.json"))
    X_train, y_train, X_test, y_test, _ = load()
    X_test = np.asarray(X_test)
    mal, ben = y_test == 1, y_test == 0

    # Main model + frozen thresholds
    main = lgb.Booster(model_file="model_main_lgbm.txt")
    s_main = main.predict(X_test)
    np.save("scores_test_main_lgbm.npy", s_main)
    res = {"main": {"roc_auc": float(roc_auc_score(y_test, s_main)), "at_frozen_thresholds": {}}}
    for f, t in frozen["thresholds"].items():
        res["main"]["at_frozen_thresholds"][f] = {
            "threshold": t,
            "tpr": float((s_main[mal] > t).mean()),
            "observed_test_fpr": float((s_main[ben] > t).mean()),
        }

    # Full retrain: threshold-free AUC check vs published 0.99911, plus test-set thresholds (comparison only)
    labeled = np.where(y_train != -1)[0]
    t0 = time.time()
    full, _ = train(np.asarray(X_train[labeled]), y_train[labeled])
    print(f"trained full retrain in {time.time() - t0:.0f}s")
    full.save_model("model_full_lgbm.txt")
    s_full = full.predict(X_test)
    np.save("scores_test_full_lgbm.npy", s_full)
    res["full"] = {"roc_auc": float(roc_auc_score(y_test, s_full)), "at_test_thresholds": {}}
    for f in FPR_TARGETS:
        t = thr_at_fpr(s_full[ben], f)
        res["full"]["at_test_thresholds"][str(f)] = {"threshold": t, "tpr": float((s_full[mal] > t).mean())}

    res["published"] = {"roc_auc": 0.99911}
    res["n_test"] = {"malicious": int(mal.sum()), "benign": int(ben.sum())}
    json.dump(res, open("metrics_e1_lgbm.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    {"thresholds": stage_thresholds, "test": stage_test}[sys.argv[1]]()
