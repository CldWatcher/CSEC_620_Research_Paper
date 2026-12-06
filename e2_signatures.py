# e2_signatures.py -- E2 step 2b: Authenticode signature check for every sampled file
# Run on Windows from the repo root (any Python 3; uses Windows PowerShell's Get-AuthenticodeSignature,
# which also resolves catalog-signed system files that have no embedded signature).
# Also re-hashes each file, because an app may have updated itself since e2_inventory.py ran.
# Outputs (in e2/):
#   signatures.csv           sha256, status (valid/invalid/unsigned/missing), raw status, signer -> commit
#   signatures_summary.json  counts overall and by category                                       -> commit
import csv, hashlib, json, os, re, subprocess, tempfile, time
from collections import Counter

OUT = "e2"
# Get-AuthenticodeSignature status -> the three groups used in the paper (Section IV-D, step 3)
STATUS_MAP = {"Valid": "valid", "NotSigned": "unsigned"}   # everything else (HashMismatch, NotTrusted,
                                                            # UnknownError, ...) counts as invalid
PS_SCRIPT = r"""
$ErrorActionPreference = 'Continue'
$out = foreach ($line in Get-Content -LiteralPath $args[0] -Encoding UTF8) {
    $p = [string]$line          # plain string; Get-Content adds PSPath etc. that ConvertTo-Json would keep
    try {
        $s = Get-AuthenticodeSignature -LiteralPath $p -ErrorAction Stop
        [pscustomobject]@{
            path = $p; status = [string]$s.Status; message = [string]$s.StatusMessage
            sig_type = [string]$s.SignatureType; is_os_binary = [bool]$s.IsOSBinary
            subject = if ($s.SignerCertificate) { $s.SignerCertificate.Subject } else { '' }
            timestamped = [bool]$s.TimeStamperCertificate
        }
    } catch {
        [pscustomobject]@{ path = $p; status = 'Error'; message = $_.Exception.Message
                           sig_type = ''; is_os_binary = $false; subject = ''; timestamped = $false }
    }
}
ConvertTo-Json -InputObject @($out) -Depth 3 | Set-Content -LiteralPath $args[1] -Encoding UTF8
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def signer_name(subject):
    # "CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, ..." -> "Microsoft Corporation"
    for key in ("O", "CN"):               # values with commas are quoted, e.g. O="Valve, Corp."
        m = re.search(rf'(?:^|,\s*){key}=("[^"]*"|[^,]*)', subject)
        if m and m.group(1).strip():
            return m.group(1).strip().strip('"')
    return ""


def run_powershell(paths):
    with tempfile.TemporaryDirectory() as tmp:
        inp, res, ps1 = (os.path.join(tmp, n) for n in ("paths.txt", "sigs.json", "check.ps1"))
        open(inp, "w", encoding="utf-8").write("\n".join(paths))
        open(ps1, "w", encoding="utf-8-sig").write(PS_SCRIPT)
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1, inp, res],
                       check=True)
        recs = json.load(open(res, encoding="utf-8-sig"))
        if isinstance(recs, dict):                        # a single result comes back unwrapped
            recs = [recs]
        as_text = lambda v: v.get("value", "") if isinstance(v, dict) else (v or "")
        return {as_text(r["path"]): r for r in recs}


if __name__ == "__main__":
    rows = list(csv.DictReader(open(f"{OUT}/inventory_private.csv", encoding="utf-8")))
    present = [r for r in rows if os.path.exists(r["path"])]
    print(f"{len(rows)} files in inventory, {len(rows) - len(present)} no longer on disk; checking signatures...")
    sigs = run_powershell([r["path"] for r in present])

    out = []
    for r in rows:
        rec = {"sha256": r["sha256"], "category_auto": r["category_auto"], "status": "missing",
               "raw_status": "", "signature_type": "", "is_os_binary": "", "timestamped": "",
               "signer": "", "hash_match": ""}
        s = sigs.get(r["path"])
        if s is not None:
            rec.update(status=STATUS_MAP.get(s["status"], "invalid"), raw_status=s["status"],
                       signature_type=s["sig_type"], is_os_binary=s["is_os_binary"],
                       timestamped=s["timestamped"], signer=signer_name(s["subject"]))
            try:
                rec["hash_match"] = sha256(r["path"]) == r["sha256"]
            except OSError:
                rec["hash_match"] = ""
        out.append(rec)

    out.sort(key=lambda x: x["sha256"])
    with open(f"{OUT}/signatures.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0].keys())); w.writeheader(); w.writerows(out)

    by_cat = {}
    for rec in out:
        by_cat.setdefault(rec["category_auto"], Counter())[rec["status"]] += 1
    summary = {"total": dict(Counter(r["status"] for r in out)),
               "raw_status": dict(Counter(r["raw_status"] for r in out if r["raw_status"])),
               "signature_type": dict(Counter(r["signature_type"] for r in out if r["signature_type"])),
               "hash_changed_since_inventory": sum(r["hash_match"] is False for r in out),
               "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(summary, open(f"{OUT}/signatures_summary.json", "w"), indent=2)

    print(json.dumps(summary["total"]), " raw:", json.dumps(summary["raw_status"]))
    print(f"hash changed since inventory: {summary['hash_changed_since_inventory']}")
    print("invalid -> uncertain group; unsigned stays presumed benign (reported by category)")
