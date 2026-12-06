# e2_extract_score.py -- E2 step 4: EMBER v1 features for every sampled file + score with the frozen main model
# Run after e2_inventory.py, from the repo root, in the ember17 env (LIEF 0.8.3).
# Files deleted or updated since e2_inventory.py (hash no longer matches) are dropped, not scored.
# Writes: e2/features_e2.npz (sha256 + vectors, safe to commit), e2/extract_log.csv, e2/scores_lgbm.csv
import csv, hashlib, json, os, time
import multiprocessing as mp
import numpy as np

ENTROPY_PACKED = 7.0      # "likely packed" if any section entropy is above this (bits per byte)
WORKERS = 4               # big files (e.g. Code.exe) can take 30 s+ each; lower this if memory is tight
DIM = 2351

_ext = None


def init():
    global _ext
    from ember.features import PEFeatureExtractor
    _ext = PEFeatureExtractor(feature_version=1)


def work(row):
    t = time.time()
    rec = {"sha256": row["sha256"], "parse_ok": False, "drop_reason": "", "n_sections": 0,
           "max_entropy": "", "packed": "", "seconds": 0.0, "error": ""}
    vec = None
    # Only score the exact file that was verified: drop it if it was deleted or updated since the inventory
    if not os.path.exists(row["path"]):
        rec["drop_reason"] = "missing"
        return rec, None
    try:
        bytez = open(row["path"], "rb").read()
        if hashlib.sha256(bytez).hexdigest() != row["sha256"]:
            rec["drop_reason"] = "changed"
            return rec, None
        raw = _ext.raw_features(bytez)
        secs = raw["section"]["sections"]
        rec["n_sections"] = len(secs)
        if secs:
            rec["max_entropy"] = round(max(s["entropy"] for s in secs), 4)
            rec["packed"] = rec["max_entropy"] > ENTROPY_PACKED
        rec["parse_ok"] = raw["header"]["coff"]["machine"] != "" and len(secs) > 0
        if not rec["parse_ok"]:
            rec["error"] = "LIEF could not parse header/sections"
            rec["drop_reason"] = "unparseable"
        vec = np.asarray(_ext.process_raw_features(raw), dtype=np.float32)
        assert vec.shape == (DIM,)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["drop_reason"] = rec["drop_reason"] or "error"
        vec = None
    rec["seconds"] = round(time.time() - t, 2)
    return rec, vec


if __name__ == "__main__":
    import lightgbm as lgb
    from tqdm import tqdm

    rows = list(csv.DictReader(open("e2/inventory_private.csv", encoding="utf-8")))
    log, shas, vecs = [], [], []
    with mp.Pool(WORKERS, initializer=init) as pool:
        for rec, vec in tqdm(pool.imap_unordered(work, rows, chunksize=1), total=len(rows)):
            log.append(rec)
            if rec["parse_ok"] and vec is not None:
                shas.append(rec["sha256"])
                vecs.append(vec)
    order = np.argsort(shas)                          # deterministic row order
    shas = np.array(shas)[order]
    X = np.vstack(vecs)[order] if vecs else np.zeros((0, DIM), np.float32)
    np.savez_compressed("e2/features_e2.npz", sha256=shas, X=X)

    log.sort(key=lambda r: r["sha256"])
    with open("e2/extract_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(log[0].keys())); w.writeheader(); w.writerows(log)

    frozen = json.load(open("thresholds.json"))["thresholds"]
    model = lgb.Booster(model_file="model_main_lgbm.txt")
    scores = model.predict(X) if len(X) else np.array([])
    with open("e2/scores_lgbm.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "score"] + [f"above_{k}" for k in frozen])
        for h, s in zip(shas, scores):
            w.writerow([h, float(s)] + [bool(s > t) for t in frozen.values()])

    from collections import Counter
    drops = Counter(r["drop_reason"] for r in log if r["drop_reason"])
    print(f"{len(rows)} files: {len(shas)} scored, dropped {dict(drops)} (see e2/extract_log.csv)")
    print("Do not read FPRs yet: final rates come from e2_results.py after VirusTotal/signature filtering.")
