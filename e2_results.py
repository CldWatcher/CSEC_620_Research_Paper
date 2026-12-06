# e2_results.py -- E2 final step: false-positive rates on the presumed-benign personal collection
# Run from the repo root in the ember17 env, after e2_extract_score.py, e2_signatures.py and e2_defender.py.
# Uses the frozen main models and frozen thresholds only (thresholds.json, thresholds_lr.json).
# Outputs (in e2/):
#   results_e2.json               all numbers for Section V-B                       -> commit
#   results_e2_table.csv          one row per model x threshold x subset             -> commit
#   uncertain_scores.csv          scores of the uncertain group (reported apart)     -> commit
#   false_positives_private.csv   paths/signers of flagged files, for the Discussion -> gitignored
#                                 (only written when e2/inventory_private.csv exists, i.e. on the author's machine)
import csv, json, os, time
from collections import Counter
import numpy as np
import lightgbm as lgb
from scipy.stats import beta

MIN_CAT = 30            # categories with fewer presumed-benign files are merged into "other"
ALPHA = 0.05


def clopper_pearson(k, n):
    lo = 0.0 if k == 0 else float(beta.ppf(ALPHA / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - ALPHA / 2, k + 1, n - k))
    return lo, hi


def read(path, key="sha256"):
    return {r[key]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


if __name__ == "__main__":
    # ---- scores from the frozen models -------------------------------------------------------------
    d = np.load("e2/features_e2.npz")
    shas, X = [str(h) for h in d["sha256"]], d["X"].astype(np.float64)
    s_lgbm = lgb.Booster(model_file="model_main_lgbm.txt").predict(X)
    old = read("e2/scores_lgbm.csv")                       # sanity check against e2_extract_score.py
    assert np.allclose(s_lgbm, [float(old[h]["score"]) for h in shas]), "LightGBM scores do not match"
    m = np.load("lr_main.npz")
    s_lr = 1 / (1 + np.exp(-(((X - m["mu"]) / m["sd"]) @ m["w"] + float(m["b"]))))
    models = {"lightgbm": (s_lgbm, json.load(open("thresholds.json"))["thresholds"]),
              "logreg":   (s_lr,   json.load(open("thresholds_lr.json"))["thresholds"])}

    # ---- verification filters (Section IV-D, step 5) -----------------------------------------------
    inv, sig, log = read("e2/inventory_public.csv"), read("e2/signatures.csv"), read("e2/extract_log.csv")
    dfd = read("e2/defender.csv")
    vt = {}
    for line in open("e2/virustotal.jsonl"):
        r = json.loads(line); vt[r["sha256"]] = r
    reasons = {}
    for h in shas:
        why = []
        v = vt[h]
        if v["found"] and v["malicious"] + v["suspicious"] > 0:
            why.append(f"virustotal_{v['malicious'] + v['suspicious']}")
        if sig[h]["status"] == "invalid":
            why.append("invalid_signature")
        if dfd.get(h, {}).get("result") != "clean":
            why.append("defender_" + dfd.get(h, {}).get("result", "not_scanned"))
        reasons[h] = ";".join(why)
    benign = [i for i, h in enumerate(shas) if not reasons[h]]
    uncertain = [i for i, h in enumerate(shas) if reasons[h]]

    # ---- subsets of the presumed-benign set --------------------------------------------------------
    cat_raw = {h: inv[h]["category_auto"] for h in shas}
    counts = Counter(cat_raw[shas[i]] for i in benign)
    merged = sorted(c for c, n in counts.items() if n < MIN_CAT and c != "other")
    cat = {h: ("other" if c in merged else c) for h, c in cat_raw.items()}
    subsets = {"all": benign,
               "vt_seen_only": [i for i in benign if vt[shas[i]]["found"]],
               "vt_unseen": [i for i in benign if not vt[shas[i]]["found"]],
               "signed_valid": [i for i in benign if sig[shas[i]]["status"] == "valid"],
               "unsigned": [i for i in benign if sig[shas[i]]["status"] == "unsigned"],
               "likely_packed": [i for i in benign if log[shas[i]]["packed"] == "True"],
               "not_packed": [i for i in benign if log[shas[i]]["packed"] != "True"]}
    for c in sorted(set(cat[shas[i]] for i in benign)):
        subsets["cat_" + c] = [i for i in benign if cat[shas[i]] == c]

    rows = []
    for mname, (s, thr) in models.items():
        for target, t in thr.items():
            for sname, ix in subsets.items():
                n = len(ix); k = int(sum(s[i] > t for i in ix))
                lo, hi = clopper_pearson(k, n) if n else (float("nan"), float("nan"))
                rows.append({"model": mname, "target_fpr": target, "threshold": t, "subset": sname, "n": n,
                             "fp": k, "fpr": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi})
    with open("e2/results_e2_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    with open("e2/uncertain_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "category_auto", "reason", "score_lightgbm", "score_logreg"]
                   + [f"{m}_above_{t}" for m in models for t in models[m][1]])
        for i in uncertain:
            w.writerow([shas[i], cat_raw[shas[i]], reasons[shas[i]], s_lgbm[i], s_lr[i]]
                       + [bool(models[m][0][i] > t) for m in models for t in models[m][1].values()])

    priv = read("e2/inventory_private.csv") if os.path.exists("e2/inventory_private.csv") else {}
    lo_thr = {m: min(models[m][1].values()) for m in models}  # the 1% threshold flags a superset
    with open("e2/false_positives_private.csv", "w", newline="", encoding="utf-8") if priv else open(os.devnull, "w") as f:
        w = csv.writer(f)
        w.writerow(["path", "category", "signature", "signer", "packed", "vt_found", "score_lightgbm", "score_logreg"])
        for i in benign:
            if any(models[m][0][i] > lo_thr[m] for m in models):
                h = shas[i]
                w.writerow([priv[h]["path"] if h in priv else "", cat[h], sig[h]["status"], sig[h]["signer"], log[h]["packed"],
                            vt[h]["found"], round(float(s_lgbm[i]), 4), round(float(s_lr[i]), 4)])

    # score summary of the presumed-benign set, and the same frozen model on the EMBER test benign files
    summary = {m: {"max": float(models[m][0][benign].max()), "median": float(np.median(models[m][0][benign])),
                   "thresholds": models[m][1]} for m in models}
    y_te_path = os.path.join(os.environ.get("EMBER_DIR", os.path.join("Data", "ember")), "y_test.dat")
    if os.path.exists(y_te_path) and os.path.exists("scores_test_main_lgbm.npy"):
        y_te = np.memmap(y_te_path, dtype=np.float32, mode="r")
        ref = np.load("scores_test_main_lgbm.npy")[np.asarray(y_te) == 0]
        summary["lightgbm"]["ember_test_benign"] = {
            "n": int(len(ref)), "median": float(np.median(ref)),
            "frac_above_max_presumed_benign": float((ref > summary["lightgbm"]["max"]).mean())}
    res = {"score_summary": summary, "n_inventory": len(inv), "n_scored": len(shas), "n_presumed_benign": len(benign),
           "n_uncertain": len(uncertain), "uncertain_reasons": dict(Counter(reasons[shas[i]] for i in uncertain)),
           "categories_presumed_benign_raw": dict(counts), "merged_into_other": merged, "min_category": MIN_CAT,
           "results": rows, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(res, open("e2/results_e2.json", "w"), indent=2)

    print(f"presumed benign {len(benign)}, uncertain {len(uncertain)}, merged into other: {merged}\n")
    print(f"{'model':9s} {'target':>6s} {'subset':22s} {'n':>5s} {'FP':>4s} {'FPR':>7s}  95% CI")
    for r in rows:
        print(f"{r['model']:9s} {r['target_fpr']:>6s} {r['subset']:22s} {r['n']:5d} {r['fp']:4d} "
              f"{100 * r['fpr']:6.2f}%  [{100 * r['ci_low']:.2f}, {100 * r['ci_high']:.2f}]")
