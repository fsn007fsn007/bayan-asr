"""Score run_eval.py output with the official leaderboard normaliser: corpus WER/CER + paired bootstrap vs Nano greedy.

    python evaluate/score.py --data ouasr_data --out ouasr_out

The normaliser (normalize_arabic_text) is taken at run time from the leaderboard's eval.py; it is not copied here.
Corpus WER = total word edits / total reference words (as nemo word_error_rate). A missing hypothesis counts as empty.
Bootstrap CI: 2000 resamples, clustered by episode on SADA and by utterance elsewhere. Negative delta = BAYAN better.
"""
import argparse, json, os, re, urllib.request
import numpy as np

EVAL = "https://raw.githubusercontent.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard/main/eval.py"

def leaderboard_normalizer(cache):
    p = os.path.join(cache, "leaderboard_eval.py")
    if not os.path.exists(p): urllib.request.urlretrieve(EVAL, p)
    src = open(p, encoding="utf-8").read()
    src = re.sub(r"^from nemo.*$", "", src, flags=re.M)          # only the normaliser is needed
    ns = {}; exec(compile(src, p, "exec"), ns)
    return ns["normalize_arabic_text"]

def edits(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)]

def row_id(r): return r.get("id") or os.path.basename(r["audio_filepath"])[:-4]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="ouasr_data")
ap.add_argument("--out", default="ouasr_out")
a = ap.parse_args()
norm = leaderboard_normalizer(a.data)
summary = {}
print(f"{'set':<12}{'n':>7}{'Nano greedy':>13}{'BAYAN':>8}{'delta':>8}  95% CI       CER Nano/BAYAN")
for s in ("sada", "masc_clean", "masc_noisy", "casablanca"):
    hp = os.path.join(a.out, s + ".jsonl"); lp = os.path.join(a.data, "lists", s + ".jsonl")
    if not (os.path.exists(hp) and os.path.exists(lp)): continue
    hyp = {json.loads(l)["id"]: json.loads(l) for l in open(hp, encoding="utf-8")}
    refs = [json.loads(l) for l in open(lp, encoding="utf-8") if l.strip()]
    if s == "sada":   # score only episodes that were decoded (allows --limit-episodes runs)
        eps = {re.sub(r"-seg_.*", "", u) for u in hyp}; refs = [r for r in refs if re.sub(r"-seg_.*", "", row_id(r)) in eps]
    W = []; C = []; cl = []
    for r in refs:
        u = row_id(r); R = norm(r["text"]); h = hyp.get(u, {})
        hb, hg = norm(h.get("bayan") or ""), norm(h.get("nano_greedy") or "")
        W.append((edits(R.split(), hg.split()), edits(R.split(), hb.split()), len(R.split())))
        C.append((edits(list(R), list(hg)), edits(list(R), list(hb)), len(R)))
        cl.append(re.sub(r"-seg_.*", "", u) if s == "sada" else u)
    W = np.array(W, float); C = np.array(C, float)
    wg, wb = 100 * W[:, 0].sum() / W[:, 2].sum(), 100 * W[:, 1].sum() / W[:, 2].sum()
    uc, inv = np.unique(cl, return_inverse=True)
    e0, e1, n = (np.bincount(inv, weights=W[:, k]) for k in range(3))
    rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        i = rng.integers(0, len(uc), len(uc)); bs.append(100 * (e1[i].sum() - e0[i].sum()) / n[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    cg, cb = 100 * C[:, 0].sum() / C[:, 2].sum(), 100 * C[:, 1].sum() / C[:, 2].sum()
    summary[s] = dict(n=len(refs), missing=sum(row_id(r) not in hyp for r in refs), wer_nano_greedy=round(wg, 2), wer_bayan=round(wb, 2),
                      delta=round(wb - wg, 2), ci95=[round(lo, 2), round(hi, 2)], cer_nano_greedy=round(cg, 2), cer_bayan=round(cb, 2))
    print(f"{s:<12}{len(refs):>7}{wg:>13.2f}{wb:>8.2f}{wb - wg:>+8.2f}  [{lo:+.2f}, {hi:+.2f}]  {cg:.2f}/{cb:.2f}")
json.dump(summary, open(os.path.join(a.out, "scores.json"), "w"), indent=1)
