# e3_logreg.py -- E3 for logistic regression: same temporal split and the same 5 random splits as
# e3_temporal.py (identical RNG procedure), C fixed to the value selected in E4 (thresholds_lr.json).
#   python e3_logreg.py
import json, time, warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from e3_temporal import (DIM, FPR, SEEDS, TRAIN_END, Y, MONTH, aut, counts, fit_t, labeled,
                         split_counts, take, test_t, val_t)

C = json.load(open("thresholds_lr.json"))["selected_C"]
MAX_ITER = 1000
CHUNK = 50000


def fit_scaler(ix):
    n, mean, m2 = 0, np.zeros(DIM), np.zeros(DIM)
    for s in range(0, len(ix), CHUNK):
        c = take(ix[s:s + CHUNK]).astype(np.float64)
        nc, mc = len(c), c.mean(0)
        m2c = ((c - mc) ** 2).sum(0)
        d = mc - mean
        mean = mean + d * nc / (n + nc)
        m2 = m2 + m2c + d ** 2 * n * nc / (n + nc)
        n += nc
    sd = np.sqrt(m2 / n)
    sd[sd == 0] = 1.0
    return mean, sd


def standardized(ix, mu, sd):
    out = np.empty((len(ix), DIM), dtype=np.float64)
    for s in range(0, len(ix), CHUNK):
        out[s:s + CHUNK] = (take(ix[s:s + CHUNK]) - mu) / sd
    return out


def proba(ix, mu, sd, w, b):
    out = np.empty(len(ix))
    for s in range(0, len(ix), CHUNK):
        out[s:s + CHUNK] = 1 / (1 + np.exp(-(((take(ix[s:s + CHUNK]) - mu) / sd) @ w + b)))
    return out


def fit(ix):
    mu, sd = fit_scaler(ix)                       # scaler fit on this setting's training rows only
    Xs = standardized(ix, mu, sd)
    clf = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=MAX_ITER, random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Xs, Y[ix])
    del Xs
    conv = {"n_iter": int(np.max(clf.n_iter_)),
            "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught)}
    return (mu, sd, clf.coef_.ravel().copy(), float(clf.intercept_[0])), conv


def rates(scores, y, thr):
    return float((scores[y == 1] > thr).mean()), float((scores[y == 0] > thr).mean())


def evaluate(model, val_ix, test_ix):
    sv = proba(val_ix, *model)
    thr = float(np.quantile(sv[Y[val_ix] == 0], 1 - FPR))
    st = proba(test_ix, *model)
    tpr, fpr = rates(st, Y[test_ix], thr)
    return {"roc_auc": float(roc_auc_score(Y[test_ix], st)), "tpr_at_1pct": tpr, "observed_fpr": fpr,
            "threshold": thr, "val_roc_auc": float(roc_auc_score(Y[val_ix], sv))}, st, thr


def random_split(seed):                           # identical procedure to e3_temporal.py
    rng = np.random.RandomState(seed)
    parts = {"fit": [], "val": [], "test": []}
    for c in (0, 1):
        pool = labeled[Y[labeled] == c].copy()
        rng.shuffle(pool)
        nf, nv, nt = [int((Y[ix] == c).sum()) for ix in (fit_t, val_t, test_t)]
        parts["fit"].append(pool[:nf])
        parts["val"].append(pool[nf:nf + nv])
        parts["test"].append(pool[nf + nv:nf + nv + nt])
    return [np.sort(np.concatenate(parts[k])) for k in ("fit", "val", "test")]


if __name__ == "__main__":
    t0 = time.time()
    model_t, conv = fit(fit_t)
    temporal, st, thr_t = evaluate(model_t, val_t, test_t)
    temporal.update(conv)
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
        fit_r, val_r, test_r = random_split(seed)
        assert counts(fit_r) == counts(fit_t) and counts(test_r) == counts(test_t)
        model_r, conv = fit(fit_r)
        res, _, _ = evaluate(model_r, val_r, test_r)
        res.update(conv, seed=seed)
        random_runs.append(res)
        print(f"random seed {seed}:", res)

    summary = {}
    for k in ["roc_auc", "tpr_at_1pct", "observed_fpr"]:
        r = np.array([run[k] for run in random_runs])
        gap = r - temporal[k]
        summary[k] = {"random_mean": float(r.mean()), "random_std": float(r.std(ddof=1)),
                      "temporal": temporal[k], "gap_mean": float(gap.mean()), "gap_std": float(gap.std(ddof=1))}

    out = {"model": "logreg", "C": C, "max_iter": MAX_ITER, "train_end_month": TRAIN_END, "fpr_target": FPR,
           "seeds": SEEDS, "split_counts": split_counts, "temporal": temporal, "random_runs": random_runs,
           "summary": summary, "monthly": monthly, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(out, open("metrics_e3_lr.json", "w"), indent=2)
    pd.DataFrame(monthly).to_csv("e3_monthly_lr.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(f"temporal AUT: roc_auc={temporal['aut_roc_auc']:.5f}  tpr={temporal['aut_tpr_at_1pct']:.4f}")
    print(f"done in {time.time() - t0:.0f}s -> metrics_e3_lr.json, e3_monthly_lr.csv")
