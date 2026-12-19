"""Download the Open Universal Arabic ASR Leaderboard test sets used in the BAYAN tables and cut 16 kHz audio.

    python evaluate/prepare_ouasr.py --out ouasr_data [--sets sada masc casablanca] [--limit-episodes N]

Test lists come at run time from the official leaderboard repository
(github.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard, datasets/*.json).
Audio sources:
  SADA        Kaggle dataset sdaiancai/sada2022 (needs a Kaggle API token). Full episodes are kept, because BAYAN
              full mode decodes the whole recording; segments are given by the times in the official ids.
  MASC        Hugging Face pain/MASC (test audio tar + test.csv).
  Casablanca  Hugging Face UBC-NLP/Casablanca (test parquet files).
Output (in --out):
  lists/<set>.jsonl               official list rows (id, text, ...)
  sada/episodes/<ep>.wav          16 kHz mono episodes;  sada/segments.json  {ep: [[uid, start, end], ...]}
  clips/<set>/<id>.wav            16 kHz mono clips for MASC clean/noisy and Casablanca
SADA is CC BY-NC-SA 4.0; check each dataset's licence before use.
"""
import argparse, glob, io, json, os, re, tarfile, urllib.request, zipfile
from math import gcd
import numpy as np, soundfile as sf, scipy.signal as ss

RAW = "https://raw.githubusercontent.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard/main/"
LISTS = {"sada": "sada_test.json", "masc_clean": "masc_test_clean.json", "masc_noisy": "masc_test_noisy.json", "casablanca": "casablanca_test.json"}
SR = 16000

def to16(x, sr):
    if x.ndim > 1: x = x.mean(1)
    if sr != SR:
        g = gcd(SR, sr); x = ss.resample_poly(x, SR // g, sr // g)
    return x.astype("float32")

def row_id(r):
    return r.get("id") or os.path.basename(r["audio_filepath"])[:-4]

def get_list(out, name):
    p = os.path.join(out, "lists", name + ".jsonl")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve(RAW + "datasets/" + LISTS[name], p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def sada(out, limit):
    rows = get_list(out, "sada")
    segs = {}
    for r in rows:
        u = row_id(r); m = re.match(r"(.+)-seg_(\d+)_(\d+)-(\d+)_(\d+)$", u)
        ep, a, b = m.group(1), float(f"{m.group(2)}.{m.group(3)}"), float(f"{m.group(4)}.{m.group(5)}")
        segs.setdefault(ep, []).append([u, a, b])
    eps = sorted(segs)[:limit] if limit else sorted(segs)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    paths, tok = {}, None
    while True:
        r = api.dataset_list_files("sdaiancai/sada2022", page_token=tok, page_size=200)
        for f in r.files:
            b = os.path.basename(f.name)[:-4]
            if b.endswith("_C"): b = b[:-2]
            if b in eps and f.name.endswith(".wav"): paths[b] = f.name
        tok = r.next_page_token
        if not tok or len(paths) == len(eps): break
    d = os.path.join(out, "sada", "episodes"); tmp = os.path.join(out, "sada", "_dl"); os.makedirs(d, exist_ok=True)
    for ep in eps:
        dst = os.path.join(d, ep + ".wav")
        if os.path.exists(dst) or ep not in paths: continue
        api.dataset_download_file("sdaiancai/sada2022", paths[ep], path=tmp, quiet=True)
        q = glob.glob(os.path.join(tmp, "**", os.path.basename(paths[ep]) + "*"), recursive=True)[0]
        if q.endswith(".zip"):
            zipfile.ZipFile(q).extractall(os.path.dirname(q)); os.remove(q); q = q[:-4]
        x, sr = sf.read(q, dtype="float32"); sf.write(dst, to16(x, sr), SR, subtype="PCM_16"); os.remove(q)
    have = {ep: segs[ep] for ep in eps if os.path.exists(os.path.join(d, ep + ".wav"))}
    json.dump(have, open(os.path.join(out, "sada", "segments.json"), "w"))
    print(f"SADA: {len(have)}/{len(eps)} episodes, {sum(len(v) for v in have.values())} segments")

def masc(out, token):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_csv(hf_hub_download("pain/MASC", "transcript/test/test.csv", repo_type="dataset", token=token))
    fp = dict(zip(df["video_id"].astype(str) + "_" + df["start"].map(str), df["file_path"]))
    raw = os.path.join(out, "_masc_raw")
    if not os.path.isdir(raw):
        tarfile.open(hf_hub_download("pain/MASC", "audio/test/test_01.tar.gz", repo_type="dataset", token=token)).extractall(raw)
    allw = {os.path.basename(p): p for p in glob.glob(os.path.join(raw, "**", "*.wav"), recursive=True)}
    for name in ("masc_clean", "masc_noisy"):
        d = os.path.join(out, "clips", name); os.makedirs(d, exist_ok=True); miss = 0
        for r in get_list(out, name):
            u = row_id(r); f = fp.get(u)
            if f is None or f not in allw: miss += 1; continue
            dst = os.path.join(d, u + ".wav")
            if not os.path.exists(dst):
                x, sr = sf.read(allw[f], dtype="float32"); sf.write(dst, to16(x, sr), SR, subtype="PCM_16")
        print(f"{name}: missing audio {miss}")

def casablanca(out, token):
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    need = {row_id(r) for r in get_list(out, "casablanca")}
    d = os.path.join(out, "clips", "casablanca"); os.makedirs(d, exist_ok=True); got = 0
    for f in list_repo_files("UBC-NLP/Casablanca", repo_type="dataset", token=token):
        if "/test-" not in f: continue
        for _, r in pd.read_parquet(hf_hub_download("UBC-NLP/Casablanca", f, repo_type="dataset", token=token)).iterrows():
            if r["seg_id"] in need:
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                sf.write(os.path.join(d, r["seg_id"] + ".wav"), to16(x, sr), SR, subtype="PCM_16"); got += 1
    print(f"casablanca: {got}/{len(need)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ouasr_data")
    ap.add_argument("--sets", nargs="+", default=["sada", "masc", "casablanca"], choices=["sada", "masc", "casablanca"])
    ap.add_argument("--limit-episodes", type=int, default=0, help="SADA: only the first N episodes (quick check)")
    ap.add_argument("--hf-token", default=None, help="default: your cached Hugging Face login")
    a = ap.parse_args()
    if "sada" in a.sets: sada(a.out, a.limit_episodes)
    if "masc" in a.sets: masc(a.out, a.hf_token)
    if "casablanca" in a.sets: casablanca(a.out, a.hf_token)
