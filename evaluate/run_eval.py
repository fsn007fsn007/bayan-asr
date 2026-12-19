"""Decode prepared OUASR sets with BAYAN (and optionally the Nano greedy baseline). Resumable.

    python evaluate/run_eval.py --data ouasr_data --out ouasr_out [--sets sada masc_clean masc_noisy casablanca] [--device auto] [--no-baseline]

SADA: one call per episode, transcribe_recording(episode, official segments)  -> BAYAN full (beam-2 + windows + guard).
MASC / Casablanca (short isolated clips): transcribe_clip                       -> BAYAN on clips is beam-2 only, as in our tables.
Baseline: greedy_clip on every segment/clip (Nano greedy, language=ar, clean).
Writes <out>/<set>.jsonl with {"id", "bayan", "nano_greedy"}.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bayan import Bayan
from bayan.pipeline import load_audio, SR

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="ouasr_data")
ap.add_argument("--out", default="ouasr_out")
ap.add_argument("--sets", nargs="+", default=["sada", "masc_clean", "masc_noisy", "casablanca"])
ap.add_argument("--device", default="auto")
ap.add_argument("--no-baseline", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
b = Bayan(device=a.device, language="ar", mode="clean")

def done_ids(p):
    return {json.loads(l)["id"] for l in open(p, encoding="utf-8")} if os.path.exists(p) else set()

for s in a.sets:
    p = os.path.join(a.out, s + ".jsonl"); done = done_ids(p); f = open(p, "a", encoding="utf-8")
    if s == "sada":
        segs = json.load(open(os.path.join(a.data, "sada", "segments.json")))
        for i, (ep, rows) in enumerate(sorted(segs.items())):
            if all(r[0] in done for r in rows): continue
            x = load_audio(os.path.join(a.data, "sada", "episodes", ep + ".wav"))
            res = b.transcribe_recording(x, segments=[(r[1], r[2]) for r in rows]); tm = dict(b.timings)
            for (u, st, en), r in zip(rows, res):
                g = None if a.no_baseline else b.greedy_clip(x[int(st * SR):int(en * SR)])
                f.write(json.dumps({"id": u, "bayan": r["text"], "source": r["source"], "nano_greedy": g}, ensure_ascii=False) + "\n")
            f.flush(); print(f"sada episode {i + 1}/{len(segs)} {ep}: {len(rows)} segments, {tm}", flush=True)
    else:
        d = os.path.join(a.data, "clips", s)
        ids = sorted(fn[:-4] for fn in os.listdir(d) if fn.endswith(".wav"))
        for k, u in enumerate(ids):
            if u in done: continue
            x = load_audio(os.path.join(d, u + ".wav"))
            g = None if a.no_baseline else b.greedy_clip(x)
            f.write(json.dumps({"id": u, "bayan": b.transcribe_clip(x), "nano_greedy": g}, ensure_ascii=False) + "\n")
            if k % 200 == 0: f.flush(); print(f"{s} {k}/{len(ids)}", flush=True)
    f.close()
print("EVAL_DONE")
