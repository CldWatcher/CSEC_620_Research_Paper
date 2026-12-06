# tests/test_pipeline.py -- tests on the real pipeline: real EMBER rows, the frozen models and thresholds,
# the committed E2 feature vectors, and (on the author's machine) a few of the author's own files.
#   python -m pytest tests -v          (from the repo root, in the ember17 environment)
# Tests that need the EMBER data or the author's files are skipped when those are not present.
import csv, json, os, subprocess, sys

import numpy as np
import pandas as pd
import pytest

DATA_DIR = os.environ.get("EMBER_DIR", os.path.join("Data", "ember"))
DIM = 2351
N_ROWS = 5                          # real EMBER rows to re-extract per file

have_data = all(os.path.exists(os.path.join(DATA_DIR, f)) for f in
                ("X_train.dat", "X_test.dat", "y_train.dat", "metadata.csv", "train_features_0.jsonl"))
needs_data = pytest.mark.skipif(not have_data, reason="EMBER data not in " + DATA_DIR)


# ---------------------------------------------------------------- helpers
def first_lines(path, n):
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line))
            if len(out) == n:
                break
    return out


def lr_proba(X, m, chunk=20000):
    out = np.empty(len(X))
    for s in range(0, len(X), chunk):
        z = ((np.asarray(X[s:s + chunk]) - m["mu"]) / m["sd"]) @ m["w"] + float(m["b"])
        out[s:s + chunk] = 1 / (1 + np.exp(-z))
    return out


@pytest.fixture(scope="module")
def meta():
    return pd.read_csv(os.path.join(DATA_DIR, "metadata.csv"), index_col=0)


@pytest.fixture(scope="module")
def arrays(meta):
    n_tr = int((meta["subset"] == "train").sum())
    X_tr = np.memmap(os.path.join(DATA_DIR, "X_train.dat"), dtype=np.float32, mode="r", shape=(n_tr, DIM))
    X_te = np.memmap(os.path.join(DATA_DIR, "X_test.dat"), dtype=np.float32, mode="r", shape=(len(meta) - n_tr, DIM))
    y_tr = np.memmap(os.path.join(DATA_DIR, "y_train.dat"), dtype=np.float32, mode="r")
    return X_tr, X_te, y_tr, n_tr


@pytest.fixture(scope="module")
def lgbm():
    import lightgbm as lgb
    return lgb.Booster(model_file="model_main_lgbm.txt")


# ---------------------------------------------------------------- environment
def test_lief_and_feature_version():
    import lief
    from ember.features import PEFeatureExtractor
    assert lief.__version__.startswith("0.8.3"), "EMBER v1 features need LIEF 0.8.3, got " + lief.__version__
    assert PEFeatureExtractor(feature_version=1).dim == DIM


# ---------------------------------------------------------------- real EMBER rows
@needs_data
@pytest.mark.parametrize("name,jsonl", [("train", "train_features_0.jsonl"), ("test", "test_features.jsonl")])
def test_vectorized_rows_match_raw_features(name, jsonl, arrays):
    """The first rows of X_*.dat must equal what the EMBER extractor makes from the jsonl."""
    from ember.features import PEFeatureExtractor
    ext = PEFeatureExtractor(feature_version=1)
    X = arrays[0] if name == "train" else arrays[1]
    for i, raw in enumerate(first_lines(os.path.join(DATA_DIR, jsonl), N_ROWS)):
        np.testing.assert_array_equal(ext.process_raw_features(raw).astype(np.float32), X[i])


@needs_data
def test_metadata_row_order(meta, arrays):
    raws = first_lines(os.path.join(DATA_DIR, "train_features_0.jsonl"), N_ROWS)
    assert list(meta["sha256"].values[:N_ROWS]) == [r["sha256"] for r in raws]
    assert list(arrays[2][:N_ROWS].astype(int)) == [r["label"] for r in raws]
    assert (meta["subset"].values[:arrays[3]] == "train").all()


# ---------------------------------------------------------------- frozen thresholds
def validation_rows(meta, n_tr):
    m = meta.iloc[:n_tr]
    val = np.where((m["label"].values != -1) & (m["appeared"].astype(str).values == "2017-10"))[0]
    return val, m["label"].values[val].astype(int)


@needs_data
def test_lightgbm_thresholds_reproduce(meta, arrays, lgbm):
    """Thresholds are the (1 - FPR) quantiles of the main model's validation-month benign scores."""
    from sklearn.metrics import roc_auc_score
    frozen = json.load(open("thresholds.json"))
    val, y = validation_rows(meta, arrays[3])
    assert {"malicious": int((y == 1).sum()), "benign": int((y == 0).sum())} == frozen["n_val"]
    s = lgbm.predict(np.asarray(arrays[0][val]))
    assert roc_auc_score(y, s) == pytest.approx(frozen["val_roc_auc"], abs=1e-12)
    for f, t in frozen["thresholds"].items():
        assert float(np.quantile(s[y == 0], 1 - float(f))) == pytest.approx(t, rel=1e-12)


@needs_data
def test_logreg_thresholds_reproduce(meta, arrays):
    from sklearn.metrics import roc_auc_score
    frozen = json.load(open("thresholds_lr.json"))
    val, y = validation_rows(meta, arrays[3])
    s = lr_proba(arrays[0][val], np.load("lr_main.npz"))
    assert roc_auc_score(y, s) == pytest.approx(frozen["val_roc_auc"], abs=1e-9)
    for f, t in frozen["thresholds"].items():
        assert float(np.quantile(s[y == 0], 1 - float(f))) == pytest.approx(t, rel=1e-9)


@needs_data
def test_test_set_scores_match_committed(arrays, lgbm):
    n = 2000
    X = np.asarray(arrays[1][:n])
    np.testing.assert_allclose(lgbm.predict(X), np.load("scores_test_main_lgbm.npy")[:n], rtol=1e-12)
    np.testing.assert_allclose(lr_proba(X, np.load("lr_main.npz")), np.load("scores_test_main_lr.npy")[:n], rtol=1e-9)


def test_frozen_files_unchanged_since_commit():
    r = subprocess.run([sys.executable, "reproduce.py", "check"], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    assert r.returncode == 0, r.stdout


# ---------------------------------------------------------------- E2
def test_e2_scores_from_committed_features(lgbm):
    d = np.load("e2/features_e2.npz")
    assert d["X"].shape[1] == DIM and len(d["sha256"]) == len(d["X"])
    committed = {r["sha256"]: float(r["score"]) for r in csv.DictReader(open("e2/scores_lgbm.csv"))}
    s = lgbm.predict(d["X"].astype(np.float64))
    np.testing.assert_allclose(s, [committed[str(h)] for h in d["sha256"]], rtol=1e-12)


@pytest.mark.skipif(not os.path.exists("e2/inventory_private.csv"), reason="author's machine only")
def test_e2_own_files_reextract_identically():
    """Re-extract a few of the author's own files with the real E2 code and compare to the committed vectors."""
    import e2_extract_score as e2
    d = np.load("e2/features_e2.npz")
    stored = {str(h): x for h, x in zip(d["sha256"], d["X"])}
    rows = [r for r in csv.DictReader(open("e2/inventory_private.csv", encoding="utf-8")) if r["sha256"] in stored]
    rows.sort(key=lambda r: int(r["size_bytes"]))      # small files keep the test fast
    e2.init()
    checked = 0
    for row in rows[::max(1, len(rows) // 40)]:          # spread over sizes, stop after 5 unchanged files
        rec, vec = e2.work(row)
        if rec["drop_reason"] in ("missing", "changed"):
            continue                                     # updated since collection; not a pipeline error
        assert rec["parse_ok"], rec
        np.testing.assert_array_equal(vec, stored[row["sha256"]])
        checked += 1
        if checked == 5:
            break
    if checked == 0:
        pytest.skip("none of the sampled files is still unchanged on disk")


def test_clopper_pearson():
    from scipy.stats import beta
    from e2_results import clopper_pearson
    lo, hi = clopper_pearson(0, 1556)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 1556), rel=1e-9)   # closed form for k = 0
    assert clopper_pearson(10, 10)[1] == 1.0
    lo, hi = clopper_pearson(7, 1556)
    assert lo == pytest.approx(beta.ppf(0.025, 7, 1550)) and hi == pytest.approx(beta.ppf(0.975, 8, 1549))
    assert lo < 7 / 1556 < hi


def test_e2_sets_are_disjoint_and_complete():
    res = json.load(open("e2/results_e2.json"))
    log = list(csv.DictReader(open("e2/extract_log.csv")))
    scored = sum(not r["drop_reason"] for r in log)
    assert res["n_scored"] == scored == res["n_presumed_benign"] + res["n_uncertain"]
    allrow = [r for r in res["results"] if r["subset"] == "all" and r["model"] == "lightgbm"][0]
    assert allrow["n"] == res["n_presumed_benign"]


# ---------------------------------------------------------------- paper tables
def test_rounding_is_half_up():
    from collect_results import pct, rnd
    assert pct(0.42315) == "42.32"          # float rounding would give 42.31
    assert rnd(0.998924844, 5) == "0.99892"
    assert pct(0.01304, 3) == "1.304"


def test_paper_tables_match_metrics():
    from collect_results import pct, rnd
    e1 = json.load(open("metrics_e1_lgbm.json"))
    tab = open("paper/tab_e1.tex").read()
    assert rnd(e1["full"]["roc_auc"], 5) in tab
    assert pct(e1["main"]["at_frozen_thresholds"]["0.01"]["tpr"]) + "\\%" in tab
    m = json.load(open("metrics.json"))
    assert m["e2"]["n_presumed_benign"] == json.load(open("e2/results_e2.json"))["n_presumed_benign"]
