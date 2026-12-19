"""Compare BAYAN on two devices (default: cpu vs mps) on one recording: same text? how fast?

    python scripts/device_check.py AUDIO.wav --segments segs.json [--devices cpu mps]

Pass --segments (JSON list of [start_s, end_s]) with your reference segmentation: without it the built-in energy VAD
is used, which is not part of the evaluated method. This checks CONSISTENCY across devices (same text? how fast?),
not accuracy; for WER use evaluate/ (see README).
Prints per-stage wall seconds per device, and whether the final texts match.
Small differences between devices are possible (different float kernels); please report them.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bayan import Bayan
from bayan.pipeline import load_audio, SR

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("--segments", help="JSON list of [start_s, end_s]; default: built-in VAD")
ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
a = ap.parse_args()
segs = json.load(open(a.segments)) if a.segments else None

out = {}
for dev in a.devices:
    t0 = time.perf_counter(); b = Bayan(device=dev); load = time.perf_counter() - t0
    b.transcribe_clip(load_audio(a.audio)[:10 * SR])                    # short warm-up (first 10 s)
    t0 = time.perf_counter(); res = b.transcribe_recording(a.audio, segments=segs); wall = time.perf_counter() - t0
    texts = [r["text"] if isinstance(r, dict) else r for r in res]
    out[dev] = texts
    print(f"[{dev}] load {load:.1f}s | full {wall:.1f}s | stages {b.timings}")

devs = list(out)
for d in devs[1:]:
    diff = [i for i, (x, y) in enumerate(zip(out[devs[0]], out[d])) if x != y]
    print(f"{devs[0]} vs {d}: {len(out[d]) - len(diff)}/{len(out[d])} segments identical", "" if not diff else f"(differ: {diff[:10]})")
json.dump(out, open("device_check_out.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("texts saved to device_check_out.json")
