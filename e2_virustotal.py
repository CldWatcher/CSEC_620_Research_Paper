# e2_virustotal.py -- E2 step 3: hash-only VirusTotal lookups (nothing is uploaded)
# Free API: 4 requests/min, 500/day. Resumable: run once a day until "0 to go".
#   set the key first (Git Bash):  export VT_API_KEY=your_key_here
#   python e2_virustotal.py            (default 480 lookups this run)
import csv, json, os, random, sys, time, urllib.error, urllib.request

API = "https://www.virustotal.com/api/v3/files/"
KEY = os.environ["VT_API_KEY"]
MAX_PER_RUN = int(sys.argv[1]) if len(sys.argv) > 1 else 480
SLEEP = 15.5                      # stays under 4 requests/minute
OUT = "e2/virustotal.jsonl"

done = set()
if os.path.exists(OUT):
    done = {json.loads(line)["sha256"] for line in open(OUT)}
hashes = [r["sha256"] for r in csv.DictReader(open("e2/inventory_public.csv"))]
todo = [h for h in hashes if h not in done]
random.Random(0).shuffle(todo)    # spread coverage across sources if the run is cut short
print(f"{len(done)} done, {len(todo)} to go, this run: {min(len(todo), MAX_PER_RUN)}")

with open(OUT, "a") as out:
    for i, h in enumerate(todo[:MAX_PER_RUN], 1):
        req = urllib.request.Request(API + h, headers={"x-apikey": KEY})
        try:
            a = json.load(urllib.request.urlopen(req, timeout=30))["data"]["attributes"]
            st = a.get("last_analysis_stats", {})
            rec = {"sha256": h, "found": True,
                   "malicious": st.get("malicious", 0), "suspicious": st.get("suspicious", 0),
                   "harmless": st.get("harmless", 0), "undetected": st.get("undetected", 0),
                   "first_submission_date": a.get("first_submission_date"),
                   "last_analysis_date": a.get("last_analysis_date")}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                rec = {"sha256": h, "found": False}          # VirusTotal has never seen this file
            elif e.code == 429:
                print("quota reached, stopping; run again tomorrow")
                break
            else:
                print(f"HTTP {e.code} for {h}, skipping for now")
                time.sleep(SLEEP)
                continue
        rec["queried"] = time.strftime("%Y-%m-%d %H:%M:%S")
        out.write(json.dumps(rec) + "\n")
        out.flush()
        flag = "" if not rec["found"] or rec["malicious"] + rec["suspicious"] == 0 else "  <-- DETECTION"
        print(f"{i:4d} {h[:16]} found={rec['found']}{flag}")
        time.sleep(SLEEP)
