# e3_temporal.py -- E3: temporal split vs. size- and class-matched random split, plus month-by-month curve
#   python e3_temporal.py counts   -> only prints split sizes (check before running)
#   python e3_temporal.py run      -> trains 1 temporal + 5 random LightGBM models, writes results
# Pool = all labeled EMBER samples (train + test files). Random splits draw exactly the same number of
# malicious/benign rows for fit, validation and test as the temporal split, so sizes and test ratio match.
import json, os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

DATA_DIR = os.environ.get("EMBER_DIR", "C:/Users/jeesh/Class Work/CSEC 620/CSEC_620_Research_Paper/Data/ember")
DIM = int(os.environ.get("EMBER_DIM", 2351))
TRAIN_END = "2017-06"     # last training month = temporal validation month; test = all later months
SEEDS = [0, 1, 2, 3, 4]
FPR = 0.01
NUM_ROUNDS = 100
PARAMS = {"objective": "binary", "verbose": -1}       # LightGBM defaults, as in E1

meta = pd.read_csv(f"{DATA_DIR}/metadata.csv", index_col=0)
N_TR = int((meta["subset"] == "train").sum())
N_TE = len(meta) - N_TR
assert (meta["subset"].values[:N_TR] == "train").all(), "metadata must list train rows before test rows"
X_TR = np.memmap(f"{DATA_DIR}/X_train.dat", dtype=np.float32, mode="r", shape=(N_TR, DIM))
X_TE = np.memmap(f"{DATA_DIR}/X_test.dat", dtype=np.float32, mode="r", shape=(N_TE, DIM))
Y = meta["label"].values.astype(int)       # global row order: train rows, then test rows
MONTH = meta["appeared"].values.astype(str)


def take(ix):
    """Rows ix (sorted global indices) from the two memmaps."""
    a, b = ix[ix < N_TR], ix[ix >= N_TR] - N_TR
    X = np.empty((len(ix), DIM), dtype=np.float32)
    X[:len(a)] = X_TR[a]
    X[len(a):] = X_TE[b]
    return X


def predict(model, ix, chunk=50000):
    out = np.empty(len(ix))
    for s in range(0, len(ix), chunk):
        out[s:s + chunk] = model.predict(take(ix[s:s + chunk]))
    return out


def fit(ix, seed):
    X = take(ix)
    model = lgb.train(dict(PARAMS, seed=seed), lgb.Dataset(X, Y[ix]), num_boost_round=NUM_ROUNDS)
    del X
    return model


def rates(scores, y, thr):
    return float((scores[y == 1] > thr).mean()), float((scores[y == 0] > thr).mean())


def evaluate(model, val_ix, test_ix):
    sv = predict(model, val_ix)
    thr = float(np.quantile(sv[Y[val_ix] == 0], 1 - FPR))    # frozen on this setting's own validation set
    st = predict(model, test_ix)
    tpr, fpr = rates(st, Y[test_ix], thr)
    return {"roc_auc": float(roc_auc_score(Y[test_ix], st)), "tpr_at_1pct": tpr, "observed_fpr": fpr,
            "threshold": thr, "val_roc_auc": float(roc_auc_score(Y[val_ix], sv))}, st, thr


def counts(ix):
    return {"malicious": int((Y[ix] == 1).sum()), "benign": int((Y[ix] == 0).sum())}


def aut(values):
    v = np.asarray(values, dtype=float)
    return float(np.mean((v[:-1] + v[1:]) / 2)) if len(v) > 1 else float("nan")


labeled = np.where(Y != -1)[0]
fit_t = labeled[MONTH[labeled] < TRAIN_END]
val_t = labeled[MONTH[labeled] == TRAIN_END]
test_t = labeled[MONTH[labeled] > TRAIN_END]
split_counts = {"fit": counts(fit_t), "val": counts(val_t), "test": counts(test_t),
                "test_months": sorted(set(MONTH[test_t]))}

if __name__ == "__main__":
    print(json.dumps(split_counts, indent=2))
    if sys.argv[1:] != ["run"]:
        sys.exit(0)

    t0 = time.time()
    model_t = fit(fit_t, 0)                 # LightGBM defaults are deterministic, so one temporal run
    temporal, st, thr_t = evaluate(model_t, val_t, test_t)
    print("temporal:", temporal, f"({time.time() - t0:.0f}s)")

    monthly = []
    for m in split_counts["test_months"]:
        mask = MONTH[test_t] == m
        y_m, s_m = Y[test_t][mask], st[mask]
        tpr, fpr = rates(s_m, y_m, thr_t)
        auc = float(roc_auc_score(y_m, s_m)) if len(set(y_m)) == 2 else float("nan")
        monthly.append({"month": m, "malicious": int((y_m == 1).sum()), "benign": int((y_m == 0).sum()),
                        "roc_auc": auc, "tpr_at_1pct": tpr, "observed_fpr": fpr})
    temporal["aut_roc_auc"] = aut([r["roc_auc"] for r in monthly])
    temporal["aut_tpr_at_1pct"] = aut([r["tpr_at_1pct"] for r in monthly])

    random_runs = []
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        parts = {"fit": [], "val": [], "test": []}
        for c in (0, 1):
            pool = labeled[Y[labeled] == c].copy()
            rng.shuffle(pool)
            nf, nv, nt = [int((Y[ix] == c).sum()) for ix in (fit_t, val_t, test_t)]
            parts["fit"].append(pool[:nf])
            parts["val"].append(pool[nf:nf + nv])
            parts["test"].append(pool[nf + nv:nf + nv + nt])
        fit_r, val_r, test_r = [np.sort(np.concatenate(parts[k])) for k in ("fit", "val", "test")]
        assert counts(fit_r) == counts(fit_t) and counts(test_r) == counts(test_t)
        res, _, _ = evaluate(fit(fit_r, seed), val_r, test_r)
        res["seed"] = seed
        random_runs.append(res)
        print(f"random seed {seed}:", res)

    keys = ["roc_auc", "tpr_at_1pct", "observed_fpr"]
    summary = {}
    for k in keys:
        r = np.array([run[k] for run in random_runs])
        gap = r - temporal[k]                      # positive = random split looks better
        summary[k] = {"random_mean": float(r.mean()), "random_std": float(r.std(ddof=1)),
                      "temporal": temporal[k], "gap_mean": float(gap.mean()), "gap_std": float(gap.std(ddof=1))}

    out = {"model": "lightgbm", "train_end_month": TRAIN_END, "fpr_target": FPR, "seeds": SEEDS,
           "num_rounds": NUM_ROUNDS, "params": PARAMS, "split_counts": split_counts,
           "temporal": temporal, "random_runs": random_runs, "summary": summary, "monthly": monthly,
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(out, open("metrics_e3_lgbm.json", "w"), indent=2)
    pd.DataFrame(monthly).to_csv("e3_monthly_lgbm.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> metrics_e3_lgbm.json, e3_monthly_lgbm.csv")
