# e4_logreg.py -- E4: logistic regression through the same frozen-threshold setup as E1
#   python e4_logreg.py thresholds   -> standardize, pick C on 2017-10, freeze thresholds_lr.json
#   git add thresholds_lr.json lr_main.npz e4_c_grid.json && git commit   (BEFORE the test stage)
#   python e4_logreg.py test         -> test set with frozen thresholds + full retrain AUC check
# Uses about 10-12 GB of RAM (one float64 copy of the training rows).
import json, os, sys, time, warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

DATA_DIR = os.environ.get("EMBER_DIR", "C:/Users/jeesh/Class Work/CSEC 620/CSEC_620_Research_Paper/Data/ember")
DIM = int(os.environ.get("EMBER_DIM", 2351))
VAL_MONTH = "2017-10"
FPR_TARGETS = [0.01, 0.001]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
MAX_ITER = 1000
CHUNK = 50000

meta = pd.read_csv(f"{DATA_DIR}/metadata.csv", index_col=0)
N_TR = int((meta["subset"] == "train").sum())
X_TR = np.memmap(f"{DATA_DIR}/X_train.dat", dtype=np.float32, mode="r", shape=(N_TR, DIM))
X_TE = np.memmap(f"{DATA_DIR}/X_test.dat", dtype=np.float32, mode="r", shape=(len(meta) - N_TR, DIM))
Y_TR = meta["label"].values[:N_TR].astype(int)
Y_TE = meta["label"].values[N_TR:].astype(int)
MONTH_TR = meta["appeared"].values[:N_TR].astype(str)


def fit_scaler(X, ix):
    """Mean/std over rows ix, combined chunk by chunk in float64 (Chan's parallel variance)."""
    n, mean, m2 = 0, np.zeros(DIM), np.zeros(DIM)
    for s in range(0, len(ix), CHUNK):
        c = X[ix[s:s + CHUNK]].astype(np.float64)
        nc, mc = len(c), c.mean(0)
        m2c = ((c - mc) ** 2).sum(0)
        d = mc - mean
        mean = mean + d * nc / (n + nc)
        m2 = m2 + m2c + d ** 2 * n * nc / (n + nc)
        n += nc
    sd = np.sqrt(m2 / n)
    sd[sd == 0] = 1.0                          # constant features, same as sklearn's StandardScaler
    return mean, sd


def standardized(X, ix, mu, sd):
    out = np.empty((len(ix), DIM), dtype=np.float64)
    for s in range(0, len(ix), CHUNK):
        out[s:s + CHUNK] = (X[ix[s:s + CHUNK]] - mu) / sd
    return out


def proba(X, ix, mu, sd, w, b):
    out = np.empty(len(ix))
    for s in range(0, len(ix), CHUNK):
        z = ((X[ix[s:s + CHUNK]] - mu) / sd) @ w + b
        out[s:s + CHUNK] = 1 / (1 + np.exp(-z))
    return out


def fit_lr(Xs, y, C):
    clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=MAX_ITER, random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t = time.time()
        clf.fit(Xs, y)
    info = {"C": C, "n_iter": int(np.max(clf.n_iter_)), "max_iter": MAX_ITER,
            "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
            "fit_seconds": round(time.time() - t, 1),
            "train_log_loss": float(log_loss(y, clf.predict_proba(Xs)[:, 1]))}
    return clf.coef_.ravel().copy(), float(clf.intercept_[0]), info


def thr_at_fpr(benign_scores, fpr):
    return float(np.quantile(benign_scores, 1 - fpr))


def stage_thresholds():
    labeled = Y_TR != -1
    early = np.where(labeled & (MONTH_TR < VAL_MONTH))[0]
    val = np.where(labeled & (MONTH_TR == VAL_MONTH))[0]
    mu, sd = fit_scaler(X_TR, early)               # scaler fit on the training rows only
    Xs = standardized(X_TR, early, mu, sd)
    y_val = Y_TR[val]
    grid, best = [], None
    for C in C_GRID:
        w, b, info = fit_lr(Xs, Y_TR[early], C)
        s = proba(X_TR, val, mu, sd, w, b)
        info["val_roc_auc"] = float(roc_auc_score(y_val, s))
        info["val_log_loss"] = float(log_loss(y_val, s))
        grid.append(info)
        print(info)
        if best is None or info["val_roc_auc"] > best[0]["val_roc_auc"]:
            best = (info, w, b, s)
    del Xs
    info, w, b, s = best
    json.dump(grid, open("e4_c_grid.json", "w"), indent=2)          # convergence evidence for every C
    np.savez("lr_main.npz", mu=mu, sd=sd, w=w, b=b, C=info["C"])
    out = {"model": "logreg_main", "trained_on": f"labeled train months < {VAL_MONTH}",
           "val_month": VAL_MONTH, "selected_C": info["C"], "val_roc_auc": info["val_roc_auc"],
           "n_val": {"malicious": int((y_val == 1).sum()), "benign": int((y_val == 0).sum())},
           "thresholds": {str(f): thr_at_fpr(s[y_val == 0], f) for f in FPR_TARGETS},
           "solver": "lbfgs", "penalty": "l2", "max_iter": MAX_ITER, "C_grid": C_GRID,
           "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(out, open("thresholds_lr.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("\nNOW COMMIT thresholds_lr.json, lr_main.npz and e4_c_grid.json before the test stage.")


def stage_test():
    frozen = json.load(open("thresholds_lr.json"))
    m = np.load("lr_main.npz")
    test = np.arange(len(Y_TE))
    mal, ben = Y_TE == 1, Y_TE == 0
    s_main = proba(X_TE, test, m["mu"], m["sd"], m["w"], float(m["b"]))
    np.save("scores_test_main_lr.npy", s_main)
    res = {"main": {"roc_auc": float(roc_auc_score(Y_TE, s_main)), "at_frozen_thresholds": {}}}
    for f, t in frozen["thresholds"].items():
        res["main"]["at_frozen_thresholds"][f] = {"threshold": t, "tpr": float((s_main[mal] > t).mean()),
                                                  "observed_test_fpr": float((s_main[ben] > t).mean())}

    C = float(m["C"])
    labeled = np.where(Y_TR != -1)[0]
    mu, sd = fit_scaler(X_TR, labeled)
    Xs = standardized(X_TR, labeled, mu, sd)
    w, b, info = fit_lr(Xs, Y_TR[labeled], C)
    del Xs
    np.savez("lr_full.npz", mu=mu, sd=sd, w=w, b=b, C=C)
    s_full = proba(X_TE, test, mu, sd, w, b)
    np.save("scores_test_full_lr.npy", s_full)
    res["full"] = {"roc_auc": float(roc_auc_score(Y_TE, s_full)), "fit": info, "at_test_thresholds": {}}
    for f in FPR_TARGETS:
        t = thr_at_fpr(s_full[ben], f)
        res["full"]["at_test_thresholds"][str(f)] = {"threshold": t, "tpr": float((s_full[mal] > t).mean())}
    res["n_test"] = {"malicious": int(mal.sum()), "benign": int(ben.sum())}
    json.dump(res, open("metrics_e4_lr.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    {"thresholds": stage_thresholds, "test": stage_test}[sys.argv[1]]()
