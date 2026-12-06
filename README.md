# From Benchmark to Desktop: EMBER false positives on everyday software

Code and results for the CSEC 620 research paper *From Benchmark to Desktop: Measuring the
False-Positive Rate of an EMBER-Trained Malware Detector on Everyday Software* (Jeeshan Huq, RIT).

The paper reproduces the EMBER 2017 LightGBM baseline and extends it with four experiments:

| Exp. | Question | Scripts | Results |
|---|---|---|---|
| E1 | Can the baseline be reproduced? | `e1_lightgbm.py` | `metrics_e1_lgbm.json` |
| E2 | FPR on presumed-benign files from one real Windows machine | `e2_*.py` | `e2/results_e2.json` |
| E3 | How much does a random split overstate performance vs. a temporal split? | `e3_temporal.py`, `e3_logreg.py` | `metrics_e3_*.json`, `e3_monthly_*.csv` |
| E4 | Logistic regression through the same setup | `e4_logreg.py` (+ LR parts of E2, E3) | `metrics_e4_lr.json` |

`metrics.json` combines all of them, together with dataset counts, library versions, hyperparameters,
frozen thresholds, and convergence evidence.

## Setup (Windows, Python 3.6)

EMBER feature version 1 must be computed with **LIEF 0.8.3**; features from other LIEF versions are not
guaranteed to match. That version needs Python 3.6.

```bash
conda env create -f environment.yml        # creates the "ember17" environment
conda activate ember17
```

LIEF 0.8.3 can no longer be installed with a plain `pip install lief==0.8.3`. It was installed (build
`0.8.3-18d5b75`) from the `0.8.3.post3` source archive on PyPI, which pip builds into a local
`cp36-win_amd64` wheel; `environment.yml` does this for you. The same steps by hand:

```bash
conda create -n ember17 python=3.6.13 -y
conda activate ember17
pip install https://files.pythonhosted.org/packages/bc/71/447eb3ac7e942cec17c065100931e5f3d3a11428fae686b01a2d7d2da746/lief-0.8.3.post3.zip
pip install https://github.com/elastic/ember/archive/refs/heads/master.zip    # ember 0.1.0, after LIEF
pip install lightgbm==4.3.0 numpy==1.19.5 pandas==1.1.5 scikit-learn==0.24.2 scipy==1.5.4 tqdm==4.64.1 pytest==7.0.1
```

These URLs are the ones pip recorded for the environment the results were produced in
(`direct_url.json` in each package's `dist-info`).

Check the install with `python lief_smoke_test.py` (expects `LIEF 0.8.3-18d5b75` and 2,351 features per
file; the reference output is in `smoke_v1.txt`, the file list in `test_files.txt`).

## Data

The EMBER 2017 dataset (feature version 1) is **not** in this repository (about 17 GB). Download it from
the EMBER project and extract it into `Data/ember/`:

```bash
mkdir -p Data
curl -O https://ember.elastic.co/ember_dataset.tar.bz2
tar -xjf ember_dataset.tar.bz2 -C Data
```

If the archive does not extract into a folder named `ember`, move its files so they end up in `Data/ember/`.

`Data/ember/` should then contain `train_features_0.jsonl` ... `train_features_5.jsonl`,
`test_features.jsonl`, and `ember_model_2017.txt`. The scripts look for the data in `Data/ember`
relative to the repository root; set `EMBER_DIR` to use another folder.

The first run of `make reproduce` vectorizes the jsonl files (`vectorize_ember.py`, writes
`X_train.dat` / `X_test.dat` / `y_*.dat`) and builds `metadata.csv` (`make_metadata.py`).
`check_data.py` then confirms the row order and writes the counts in `data_counts.json`.

## Reproducing the results

From the repository root, in the `ember17` environment:

```bash
make reproduce            # or, without make:  python reproduce.py
```

This runs, in order:

1. `check`: the frozen thresholds and main models (`thresholds.json`, `thresholds_lr.json`,
   `model_main_lgbm.txt`, `lr_main.npz`) must match their committed version, or nothing is scored.
2. `data`: vectorize EMBER if needed, then `check_data.py`.
3. `e1`, `e4`: score the EMBER test set at the frozen thresholds and retrain on all training data for
   the ROC-AUC comparison. E4 needs about 12 GB of RAM.
4. `e3`: one temporal and five matched random splits for each model, plus the month-by-month curve.
5. `e2`: score the committed E2 feature vectors with the frozen models (`e2_results.py`).
6. `tables`: write `metrics.json` and the paper's tables and Fig. 2 to `paper/*.tex`
   (`collect_results.py`). The paper `\input`s these files, so no number in it is typed by hand.

Single steps: `make tables` (seconds) or `python reproduce.py e1|e2|e3|e4|data|check|tables`.
The full run takes several hours. LightGBM training with default settings is deterministic, and every
random split uses a fixed seed (0-4).

### Frozen thresholds

Thresholds were chosen on the validation month (2017-10) for a 1% and 0.1% FPR and committed **before**
any test data or personal file was scored (see the git history: `thresholds.json` before the E1
results, `thresholds_lr.json` before the E4 results). `reproduce.py` never reruns the threshold stages
(`e1_lightgbm.py thresholds`, `e4_logreg.py thresholds`).

## Tests

```bash
python -m pytest tests -v
```

`tests/test_pipeline.py` runs on the real pipeline, not synthetic data:

- the LIEF version and the 2,351-dimensional EMBER v1 extractor;
- real EMBER rows: the first rows of `train_features_0.jsonl` and `test_features.jsonl` are re-extracted
  and must equal the rows of `X_train.dat` / `X_test.dat`; row order matches `metadata.csv`;
- the frozen thresholds are recomputed from the frozen main models on the validation month and must
  equal `thresholds.json` / `thresholds_lr.json`; validation ROC-AUC and test-set scores must match too;
- the frozen files are unchanged since their commit (`reproduce.py check`);
- E2: the committed feature vectors give the committed scores; on the author's machine, a few of the
  author's own files are re-extracted with `e2_extract_score.py` and must equal the committed vectors;
- the Clopper-Pearson intervals, the E2 set sizes, the half-up rounding, and the generated paper tables.

Tests that need the EMBER data or the author's files are skipped when those are not present.

## E2: personal benign collection

E2 uses executables sampled from the author's own Windows machine. **No binaries and no file paths are
shared.** The repository contains only SHA-256 hashes, category tags, verification results, and
EMBER feature vectors (`e2/features_e2.npz`), which is all `e2_results.py` needs.

The collection itself can only be rerun on a Windows machine, in this order:

| Step | Script | Output |
|---|---|---|
| 1. Sample `.exe`/`.dll` files (fixed seed), hash, dedupe, tag category | `e2_inventory.py` | `e2/inventory_*.csv`, `inventory_summary.json` |
| 2. VirusTotal hash lookups, no uploads (needs `VT_API_KEY`; resumable, 500/day) | `e2_virustotal.py` | `e2/virustotal.jsonl` |
| 3. Authenticode signature check (Windows PowerShell) | `e2_signatures.py` | `e2/signatures.csv` |
| 4. Features + scores; drops files that changed since step 1 | `e2_extract_score.py` | `e2/features_e2.npz`, `extract_log.csv` |
| 5. Microsoft Defender scan, report only | `e2_defender.py` | `e2/defender.csv` |
| 6. Filtering, FPRs, Clopper-Pearson CIs | `e2_results.py` | `e2/results_e2*.{json,csv}` |

Files with any VirusTotal or Defender detection, or an invalid signature, form a separate uncertain
group that is reported on its own. `e2/inventory_private.csv` (full paths) is gitignored.

## Repository layout

```
reproduce.py, Makefile     run everything (see above)
tests/                     pytest suite on the real pipeline
collect_results.py         metrics.json + paper/*.tex
vectorize_ember.py, make_metadata.py, check_data.py    EMBER preparation
e1_*.py ... e4_*.py        experiments
e2/                        E2 hashes, verification results, features, results
paper/                     generated LaTeX tables and Fig. 2 data
thresholds*.json, model_main_lgbm.txt, lr_main.npz      frozen (do not edit)
environment.yml            conda environment (Python 3.6.13, LIEF 0.8.3, LightGBM 4.3.0)
```

## Notes

- No live malware is handled: EMBER distributes extracted features only.
- AI use: see the AI-use acknowledgment in the paper.
