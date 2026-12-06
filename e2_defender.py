# e2_defender.py -- E2 step 3b: Microsoft Defender scan of every file that was scored
# Run on Windows from the repo root, after e2_extract_score.py (any Python 3.6+).
# Scans each file on its own with MpCmdRun -DisableRemediation, so Defender only reports and never
# quarantines or deletes anything. Files whose hash changed since the inventory are skipped.
# Outputs (in e2/):
#   defender.csv            sha256, result (clean/threat/skipped/error), return code, threat name -> commit
#   defender_summary.json   counts                                                                -> commit
import csv, hashlib, json, os, re, subprocess, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

MPCMD = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Windows Defender", "MpCmdRun.exe")
WORKERS = 4
TIMEOUT = 600          # seconds per file; large installers take longest


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(row):
    rec = {"sha256": row["sha256"], "result": "", "returncode": "", "threat": ""}
    try:
        if sha256(row["path"]) != row["sha256"]:
            rec["result"] = "skipped"            # updated since it was scored
            return rec
        p = subprocess.run([MPCMD, "-Scan", "-ScanType", "3", "-File", row["path"], "-DisableRemediation"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                           errors="replace", timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
        rec.update(result="error", threat=type(e).__name__)
        return rec
    rec["returncode"] = p.returncode
    threats = re.findall(r"^\s*Threat\s*:\s*(.+)$", p.stdout, re.M)
    if p.returncode == 0 and not threats:
        rec["result"] = "clean"
    elif p.returncode == 2 or threats:
        rec.update(result="threat", threat="; ".join(sorted(set(t.strip() for t in threats))))
    else:
        rec.update(result="error", threat=p.stdout.strip().splitlines()[-1][:200] if p.stdout.strip() else "")
    return rec


if __name__ == "__main__":
    if not os.path.exists(MPCMD):
        raise SystemExit(f"MpCmdRun.exe not found at {MPCMD}")
    scored = {r["sha256"] for r in csv.DictReader(open("e2/extract_log.csv")) if not r["drop_reason"]}
    rows = [r for r in csv.DictReader(open("e2/inventory_private.csv", encoding="utf-8")) if r["sha256"] in scored]
    print(f"scanning {len(rows)} scored files with Defender ({WORKERS} at a time)...")

    out, t0 = [], time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, rec in enumerate(pool.map(scan, rows), 1):
            out.append(rec)
            if rec["result"] in ("threat", "error"):
                print(f"  {rec['sha256'][:16]} {rec['result']}: {rec['threat']}")
            if i % 100 == 0:
                print(f"{i}/{len(rows)}  ({time.time() - t0:.0f} s)")

    out.sort(key=lambda r: r["sha256"])
    with open("e2/defender.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)
    summary = {"scanned": len(out), "result": dict(Counter(r["result"] for r in out)),
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(summary, open("e2/defender_summary.json", "w"), indent=2)
    print(json.dumps(summary["result"]))
    print("threat -> uncertain group; error -> rerun those files before reading FPRs")
