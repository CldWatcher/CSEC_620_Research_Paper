# e2_inventory.py -- E2 step 1: list PE files, take a fixed-seed sample, hash, dedupe, auto-tag category
# Outputs (in e2/):
#   inventory_private.csv  full paths (contains your username) -> gitignored, never shared
#   inventory_public.csv   sha256, source, category_auto, size  -> safe to commit
#   inventory_summary.json counts for Table V                    -> commit
#   errors.log             folders/files that could not be read  -> commit
import csv, hashlib, json, os, random, time
from pathlib import Path

HOME = Path.home()
SEED = 0
EXTS = {".exe", ".dll"}
# source name: (root folder, recursive?, max files to sample)
SOURCES = {
    "program_files":     (Path("C:/Program Files"),           True,  700),
    "program_files_x86": (Path("C:/Program Files (x86)"),     True,  500),
    "system32":          (Path("C:/Windows/System32"),        False, 400),  # top level only, no DriverStore
    "user_programs":     (HOME / "AppData/Local/Programs",    True,  300),  # per-user installs (VS Code, etc.)
    "downloads":         (HOME / "Downloads",                 False, 100),
}
# First-pass category rules on the lower-cased path; review by hand afterwards
RULES = [
    ("browser",           ["\\brave", "\\chrome", "\\edge\\", "\\firefox", "\\opera"]),
    ("game_or_launcher",  ["\\steam", "\\epic games", "\\riot", "battle.net", "\\ubisoft", "\\ea games", "\\gog"]),
    ("developer_tool",    ["microsoft vs code", "\\git\\", "\\python", "\\nodejs", "\\jetbrains", "\\docker",
                           "anaconda", "miniconda", "visual studio", "windows kits", "\\github"]),
    ("driver_or_utility", ["\\nvidia", "\\intel\\", "\\amd\\", "\\realtek", "\\logitech", "\\razer",
                           "\\corsair", "\\drivers\\"]),
]
OUT = Path("e2")


def list_pe(root, recursive, errors):
    found = []
    if not root.exists():
        errors.append(f"missing root: {root}")
        return found
    if recursive:
        for dirpath, _, files in os.walk(root, onerror=lambda e: errors.append(f"walk: {e}")):
            found += [os.path.join(dirpath, f) for f in files if os.path.splitext(f)[1].lower() in EXTS]
    else:
        found = [e.path for e in os.scandir(root) if e.is_file() and os.path.splitext(e.name)[1].lower() in EXTS]
    return sorted(os.path.normpath(p) for p in found)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def category(source, path):
    if source == "system32":
        return "os_component"
    p = path.lower()
    if source == "downloads" and p.endswith(".exe"):
        return "installer"
    for cat, keys in RULES:
        if any(k in p for k in keys):
            return cat
    return "other"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    errors, rows, seen, summary = [], [], set(), {}
    for source, (root, recursive, cap) in SOURCES.items():
        paths = list_pe(root, recursive, errors)
        sample = rng.sample(paths, min(cap, len(paths)))
        s = {"root": str(root), "pe_files_found": len(paths), "sampled": len(sample),
             "hash_errors": 0, "duplicates": 0, "kept": 0}
        for p in sample:
            try:
                h = sha256(p)
            except OSError as e:
                errors.append(f"hash: {p}: {e}")
                s["hash_errors"] += 1
                continue
            if h in seen:
                s["duplicates"] += 1
                continue
            seen.add(h)
            rows.append({"sha256": h, "source": source, "category_auto": category(source, p),
                         "size_bytes": os.path.getsize(p), "path": p})
            s["kept"] += 1
        summary[source] = s
        print(f"{source:18s} found={s['pe_files_found']:6d} sampled={s['sampled']:4d} kept={s['kept']:4d}")

    fields = ["sha256", "source", "category_auto", "size_bytes", "path"]
    with open(OUT / "inventory_private.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    with open(OUT / "inventory_public.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields[:-1], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    cats = {}
    for r in rows:
        cats[r["category_auto"]] = cats.get(r["category_auto"], 0) + 1
    summary["_total"] = {"kept": len(rows), "by_category_auto": cats, "seed": SEED,
                         "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(summary, open(OUT / "inventory_summary.json", "w"), indent=2)
    open(OUT / "errors.log", "w", encoding="utf-8").write("\n".join(errors))
    print(f"\ntotal kept: {len(rows)}   by category: {cats}   errors logged: {len(errors)}")
