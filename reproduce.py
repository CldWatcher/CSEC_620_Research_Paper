# reproduce.py -- regenerate every result, table and figure from the committed frozen thresholds.
# `make reproduce` calls this; on Windows without make, run it directly:
#   python reproduce.py            everything below, in order (several hours; E4 needs ~12 GB RAM)
#   python reproduce.py tables     only metrics.json + paper/*.tex from the result files (seconds)
#   python reproduce.py e1|e2|e3|e4|data|check
# Run from the repo root in the ember17 environment (Python 3.6, LIEF 0.8.3, see environment.yml).
#
# What is NOT rerun, on purpose:
#   - the threshold stages (e1_lightgbm.py thresholds, e4_logreg.py thresholds): their outputs
#     (thresholds*.json, model_main_lgbm.txt, lr_main.npz) are committed and frozen; `check` verifies
#     they are unchanged since they were committed.
#   - E2 collection (e2_inventory/virustotal/signatures/defender/extract_score): needs the author's own
#     machine. Its outputs (hashes, features, verification results) are committed; E2 is reproduced
#     from e2/features_e2.npz with the frozen models.
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
EMBER_DIR = os.environ.get("EMBER_DIR", os.path.join("Data", "ember"))
FROZEN = ["thresholds.json", "thresholds_lr.json", "model_main_lgbm.txt", "lr_main.npz"]


def run(*args):
    print("\n>>> " + " ".join(args), flush=True)
    t = time.time()
    subprocess.run(list(args), check=True, cwd=ROOT)
    print("    done in {:.0f} s".format(time.time() - t), flush=True)


def check():
    missing = [f for f in FROZEN if not os.path.exists(os.path.join(ROOT, f))]
    if missing:
        sys.exit("missing frozen files: " + ", ".join(missing))
    changed = []
    for f in FROZEN:                    # compare contents with the last commit; ignore CRLF vs LF
        try:
            committed = subprocess.run(["git", "show", "HEAD:" + f], cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            print("git not available or {} not committed: cannot verify the frozen files".format(f))
            return
        current = open(os.path.join(ROOT, f), "rb").read()
        if f.endswith(".npz"):
            same = current == committed
        else:
            same = current.replace(b"\r\n", b"\n") == committed.replace(b"\r\n", b"\n")
        if not same:
            changed.append(f)
    if changed:
        sys.exit("frozen files differ from their committed version: " + ", ".join(changed))
    print("frozen thresholds and main models match their committed version")


def data():
    have = all(os.path.exists(os.path.join(ROOT, EMBER_DIR, f)) for f in ("X_train.dat", "X_test.dat", "metadata.csv"))
    if not have:
        if not os.path.exists(os.path.join(ROOT, EMBER_DIR, "test_features.jsonl")):
            sys.exit("EMBER 2017 jsonl files not found in {} (see README for the download)".format(EMBER_DIR))
        run(PY, "vectorize_ember.py")
        run(PY, "make_metadata.py")
    run(PY, "check_data.py")


STEPS = {
    "check":  check,
    "data":   data,
    "e1":     lambda: run(PY, "e1_lightgbm.py", "test"),
    "e4":     lambda: run(PY, "e4_logreg.py", "test"),
    "e3":     lambda: (run(PY, "e3_temporal.py", "run"), run(PY, "e3_logreg.py")),
    "e2":     lambda: run(PY, "e2_results.py"),
    "tables": lambda: run(PY, "collect_results.py"),
}
ORDER = ["check", "data", "e1", "e4", "e3", "e2", "tables"]

if __name__ == "__main__":
    todo = sys.argv[1:] or ORDER
    unknown = [s for s in todo if s not in STEPS]
    if unknown:
        sys.exit("unknown step(s): {}; choose from {}".format(", ".join(unknown), ", ".join(ORDER)))
    if todo != ["check"] and set(todo) & {"e1", "e2", "e3", "e4"}:
        check()                                   # never score anything with changed thresholds
    if set(todo) & {"e1", "e3", "e4"} and "data" not in todo:
        need = [f for f in ("X_train.dat", "X_test.dat", "y_train.dat", "y_test.dat", "metadata.csv")
                if not os.path.exists(os.path.join(ROOT, EMBER_DIR, f))]
        if need:
            sys.exit("missing in {}: {}. Run `python reproduce.py data` first.".format(EMBER_DIR, ", ".join(need)))
    for s in todo:
        STEPS[s]()
    print("\nfinished: " + ", ".join(todo))
