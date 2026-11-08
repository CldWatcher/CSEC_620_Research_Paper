# lief_smoke_test.py
import sys, time, lief, ember

print("LIEF", lief.__version__)
ext = ember.PEFeatureExtractor(feature_version=1)   # 2351 features
paths = [p.strip() for p in open("test_files.txt") if p.strip()]

ok = 0
for p in paths:
    try:
        bytez = open(p, "rb").read()
        t = time.time()
        raw = ext.raw_features(bytez)
        vec = ext.feature_vector(bytez)
        secs = time.time() - t
        machine = raw["header"]["coff"]["machine"]
        n_sec = len(raw["section"]["sections"])
        n_imp = sum(len(v) for v in raw["imports"].values())
        good = len(vec) == 2351 and machine != "" and n_sec > 0
        ok += good
        print(f"{'OK  ' if good else 'BAD '} {secs:5.2f}s len={len(vec)} machine={machine or '-'} "
              f"sections={n_sec} imports={n_imp}  {p}")
    except Exception as e:
        print(f"FAIL {type(e).__name__}: {e}  {p}")

print(f"\n{ok}/{len(paths)} parsed with real header/section features")