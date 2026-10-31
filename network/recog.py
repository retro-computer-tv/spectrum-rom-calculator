"""Training and choosing the digit reader, with every held-out number measured on people the network never saw.

Data (all PC-side preparation, never presented as the Spectrum's work):
  pendigits: 44 real writers' pen trajectories redrawn as keyboard drawings (pendata.py). Writers split three ways:
    24 train, 6 validate (model choices), 14 test (reported once, at the end).
  optdigits-orig: 43 other writers' scanned digits, thinned to one cell (strokes.py); its training writers may
    join the training data, its 13 writer-independent test writers are a second, differently made test set.

Features are computed exactly as the Spectrum computes them (see `features`), so a network's accuracy here is the
accuracy of the same arithmetic on the Spectrum, up to its 40-bit floats (checked separately against the ROM).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pendata  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evidence" / "challenge"
NETS = ROOT / "experiments" / "challenge" / "nets"
N = 16


# features: what the Spectrum measures from the 16x16 cells -----------------------------------------------------
def bbox(g: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(g)
    return xs.min(), xs.max(), ys.min(), ys.max()


def features(g: np.ndarray, mode: str = "box", r: int = 8) -> tuple[np.ndarray, float]:
    """(counts, scale): integer ink counts per bin and the factor the network multiplies them by.

    raw: the drawing's own 2x2 blocks (no normalisation; scale 4, the first showcase's measure).
    box: the drawing's bounding box, squared up around its centre (side S = the longer of width and height), is
      divided into r x r bins; each inked cell adds 1 to the bin its centre falls in; scale r/S makes the count an
      ink length per bin that doesn't depend on how big the digit was drawn.
    """
    if not g.any():
        return np.zeros(r * r, np.int64), 0.0
    if mode == "raw":
        return g.reshape(8, 2, 8, 2).sum(axis=(1, 3)).reshape(64).astype(np.int64), 4.0
    x0, x1, y0, y1 = bbox(g)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    s = max(w, h)
    ox, oy = x0 - (s - w) / 2, y0 - (s - h) / 2
    ys, xs = np.nonzero(g)
    bx = np.floor((xs - ox + 0.5) * r / s).astype(int)
    by = np.floor((ys - oy + 0.5) * r / s).astype(int)
    c = np.zeros((r, r), np.int64)
    np.add.at(c, (np.clip(by, 0, r - 1), np.clip(bx, 0, r - 1)), 1)
    return c.reshape(r * r), r / s


def featurise(gs: np.ndarray, mode: str, r: int) -> np.ndarray:
    out = []
    for g in gs:
        c, s = features(g, mode, r)
        out.append(c * s)
    return np.array(out, float)


# the network ------------------------------------------------------------------------------------------------------
def train(x, y, xv, yv, hid=16, epochs=40, seed=1, lr=0.003, wd=1e-4, drop=0.0):
    """64-hid-10 ReLU MLP, Adam, softmax cross-entropy; returns the epoch with the best validation accuracy."""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    p = [rng.normal(0, np.sqrt(2 / d), (d, hid)), np.zeros(hid), rng.normal(0, np.sqrt(2 / hid), (hid, 10)),
         np.zeros(10)]
    m = [np.zeros_like(a) for a in p]
    v = [np.zeros_like(a) for a in p]
    best, best_p, t = -1.0, None, 0
    for ep in range(epochs):
        idx = rng.permutation(len(x))
        for s in range(0, len(x), 64):
            bi = idx[s:s + 64]
            xb = x[bi]
            if drop:
                xb = xb * (rng.random(xb.shape) > drop) / (1 - drop)
            h = np.maximum(0, xb @ p[0] + p[1])
            o = h @ p[2] + p[3]
            q = np.exp(o - o.max(1, keepdims=True))
            q /= q.sum(1, keepdims=True)
            q[np.arange(len(bi)), y[bi]] -= 1
            q /= len(bi)
            gh = (q @ p[2].T) * (h > 0)
            gr = [xb.T @ gh + wd * p[0], gh.sum(0), h.T @ q + wd * p[2], q.sum(0)]
            t += 1
            for i in range(4):
                m[i] = 0.9 * m[i] + 0.1 * gr[i]
                v[i] = 0.999 * v[i] + 0.001 * gr[i] ** 2
                p[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        acc = accuracy(p, xv, yv)
        if acc > best:
            best, best_p = acc, [a.copy() for a in p]
    return best_p, best


def scores(p, x):
    return np.maximum(0, x @ p[0] + p[1]) @ p[2] + p[3]


def accuracy(p, x, y) -> float:
    return float((scores(p, x).argmax(1) == y).mean())


def quantise(p, x_scale_max: float, bits: int):
    """Integer first-layer weights: w1 ~ round(w1 * q) / q with the largest |w1| at 2^(bits-1)-1."""
    q = (2 ** (bits - 1) - 1) / np.abs(p[0]).max()
    return [np.round(p[0] * q) / q, p[1], p[2], p[3]], q


# data ---------------------------------------------------------------------------------------------------------
def pen_sets(copies=4, seed=1, **kw):
    sp = pendata.split()
    gtr, ytr = pendata.render(sp["train"], copies=copies, seed=seed, **kw)
    gv, yv = pendata.render(sp["val"], copies=1, seed=seed + 100)
    gt, yt = pendata.render(sp["test"], copies=1, seed=seed + 200)
    return (gtr, ytr), (gv, yv), (gt, yt)


def opt_sets():
    import strokes
    bm, y = strokes.bitmaps("optdigits-orig.tra")
    tr = np.array([strokes.grid16(b) for b in bm])
    bm2, y2 = strokes.bitmaps("optdigits-orig.windep")
    te = np.array([strokes.grid16(b) for b in bm2])
    return (tr, y), (te, y2)


def strokes_set(width: float):
    """The ten digits keyed in by hand for the first showcase (showcase.STROKES), at a given width."""
    import showcase as sc
    gs, ys = [], []
    for d, st in sorted(sc.STROKES.items()):
        g = np.zeros((N, N), bool)
        for stroke in (sc.narrow(s, width) for s in st):
            cells = [stroke[0]] + [c for a, b in zip(stroke, stroke[1:]) for c in sc.line(a, b)]
            for x, y in cells:
                g[y, x] = True
        gs.append(g)
        ys.append(int(d))
    return np.array(gs), np.array(ys)


def sweep():
    (gtr, ytr), (gv, yv), _ = pen_sets()
    (otr, oy), (ote, oty) = opt_sets()
    rows = []

    def run(name, mode, r, hid, with_opt=False, **kw):
        x = featurise(gtr, mode, r)
        y = ytr
        if with_opt:
            x = np.vstack([x, featurise(otr, mode, r)])
            y = np.concatenate([ytr, oy])
        xv = featurise(gv, mode, r)
        p, acc = train(x, y, xv, yv, hid=hid, **kw)
        row = {"name": name, "features": mode, "bins": r, "hidden": hid, "optdigits_in_training": with_opt,
               "val_writers_acc": round(acc, 4),
               "optdigits_windep_acc": round(accuracy(p, featurise(ote, mode, r), oty), 4),
               "strokes_narrow": int((scores(p, featurise(*strokes_set(0.6)[:1], mode, r)).argmax(1)
                                      == strokes_set(0.6)[1]).sum()),
               "strokes_wide": int((scores(p, featurise(strokes_set(1.0)[0], mode, r)).argmax(1)
                                    == strokes_set(1.0)[1]).sum()),
               "multiply_adds": int(r * r * hid + hid * 10)}
        print(row, flush=True)
        rows.append(row)
        return p

    run("raw 2x2, 12 hidden (first showcase's measure)", "raw", 8, 12)
    run("box 8x8, 12 hidden", "box", 8, 12)
    run("box 8x8, 16 hidden", "box", 8, 16)
    run("box 8x8, 24 hidden", "box", 8, 24)
    run("box 8x8, 32 hidden", "box", 8, 32)
    run("box 6x6, 16 hidden", "box", 6, 16)
    run("box 10x10, 16 hidden", "box", 10, 16)
    run("box 8x8, 16 hidden, + optdigits writers", "box", 8, 16, with_opt=True)
    run("box 8x8, 24 hidden, + optdigits writers", "box", 8, 24, with_opt=True)
    (OUT / "recog-sweep.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")



def sweep2():
    """Augmentation, robustness to how big and how diagonally people draw, and integer weights."""
    sp = pendata.split()
    (otr, oy), (ote, oty) = opt_sets()
    vals = {"val": pendata.render(sp["val"], seed=101),
            "val_one_key_at_a_time": pendata.render(sp["val"], seed=102, diag=0.0),
            "val_small_5_8": pendata.render(sp["val"], seed=103, size=(5, 8)),
            "val_big_14_16": pendata.render(sp["val"], seed=104, size=(14, 16))}
    rows, nets = [], {}
    for name, kw, copies in [("plain", {}, 4), ("augmented", dict(size=(6, 16), diag=None, affine=True), 6)]:
        g, y = pendata.render(sp["train"], copies=copies, seed=1, **kw)
        x = np.vstack([featurise(g, "box", 8), featurise(otr, "box", 8)])
        yy = np.concatenate([y, oy])
        xv = featurise(vals["val"][0], "box", 8)
        for hid in (16, 24):
            p, acc = train(x, yy, xv, vals["val"][1], hid=hid, epochs=40)
            row = {"training": name, "hidden": hid}
            for k, (gv, yv) in vals.items():
                row[k] = round(accuracy(p, featurise(gv, "box", 8), yv), 4)
            row["optdigits_windep"] = round(accuracy(p, featurise(ote, "box", 8), oty), 4)
            print(row, flush=True)
            rows.append(row)
            nets[(name, hid)] = p
    best = max(nets, key=lambda k: [r for r in rows if (r["training"], r["hidden"]) == k][0]["val"])
    p = nets[best]
    xv = featurise(vals["val"][0], "box", 8)
    for bits in (4, 5, 6, 7, 8):
        pq, q = quantise(p, 0, bits)
        row = {"quantised_from": list(best), "w1_bits": bits, "val": round(accuracy(pq, xv, vals["val"][1]), 4)}
        print(row, flush=True)
        rows.append(row)
    (OUT / "recog-sweep2.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")



def quant_forward(net: dict, gs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Spectrum's arithmetic, in numpy: integer counts times integer first-layer weights (exact), then
    h = relu(sum * 8/(S*q1) + b1), scores = b2q + h @ w2q (scores are q2 times the float network's)."""
    w1q, b1, w2q, b2q, q1 = (np.array(net[k], float) if k != "q1" else net[k] for k in ("w1q", "b1", "w2q", "b2q", "q1"))
    out, hs = [], []
    for g in gs:
        c, sc = features(g, "box", 8)
        if not g.any():
            out.append(np.full(10, np.nan))
            hs.append(np.zeros(len(b1)))
            continue
        side = 8 / sc
        h = np.maximum(0, (c @ w1q) * (8 / (side * q1)) + b1)
        hs.append(h)
        out.append(b2q + h @ w2q)
    return np.array(out), np.array(hs)


def final(hid: int = 24, elbows: bool = False):
    """Train the chosen network (augmented keyboard drawings of 24 pendigits writers + the optdigits training
    writers), pick the epoch on the 6 validation writers, quantise, then test once on the 14 test writers and on
    optdigits' 13 writer-independent writers. Saves nets/reader-<hid>.json and evidence/recog-final-<hid>.json."""
    sp = pendata.split()
    (otr, oy), (ote, oty) = opt_sets()
    g, y = pendata.render(sp["train"], copies=6, seed=1, size=(6, 16), diag=None, affine=True, elbows=elbows)
    x = np.vstack([featurise(g, "box", 8), featurise(otr, "box", 8)])
    yy = np.concatenate([y, oy])
    gv, yv = pendata.render(sp["val"], seed=101)
    p, val = train(x, yy, featurise(gv, "box", 8), yv, hid=hid, epochs=40)
    q1 = 63 / np.abs(p[0]).max()
    w1q = np.round(p[0] * q1).astype(int)
    q2 = 127 / np.abs(p[2]).max()
    w2q = np.round(p[2] * q2).astype(int)
    hv = np.maximum(0, featurise(gv, "box", 8) @ p[0] + p[1])
    pos = hv[hv > 0]
    net = {"hidden": hid, "q1": float(q1), "q2": float(q2), "w1q": w1q.tolist(), "b1": [round(float(b), 6) for b in p[1]],
           "w2q": w2q.tolist(), "b2q": [round(float(b) * q2, 4) for b in p[3]],
           "neuron_levels": [round(float(v), 3) for v in np.percentile(pos, [25, 55, 85])],
           "trained_on": "pendigits writers (24, keyboard-redrawn, augmented x6) + optdigits-orig.tra writers",
           "validation_writers": sp["val_writers"]}
    NETS.mkdir(exist_ok=True)
    tag = f"{hid}e" if elbows else f"{hid}"
    net["trained_on"] += ", some strokes diagonal-first" if elbows else ""
    (NETS / f"reader-{tag}.json").write_text(json.dumps(net), encoding="utf-8")
    res = {"hidden": hid, "float_val_writers": round(val, 4)}
    tests = {"val_writers (6, used for choices)": (gv, yv),
             "test_writers (14 pendigits people, never seen)": pendata.render(sp["test"], seed=201),
             "test_writers, one key at a time": pendata.render(sp["test"], seed=202, diag=0.0),
             "test_writers, drawn small (5-8 cells)": pendata.render(sp["test"], seed=203, size=(5, 8)),
             "test_writers, drawn big (13-16 cells)": pendata.render(sp["test"], seed=204, size=(13, 16)),
             "optdigits windep (13 other people, scanned forms)": (ote, oty)}
    for name, (gt, yt) in tests.items():
        o, _ = quant_forward(net, gt)
        res[name] = {"n": int(len(yt)), "accuracy_quantised": round(float((o.argmax(1) == yt).mean()), 4)}
    gt, yt = tests["test_writers (14 pendigits people, never seen)"]
    o, _ = quant_forward(net, gt)
    pred = o.argmax(1)
    conf = np.zeros((10, 10), int)
    for a, b in zip(yt, pred):
        conf[a, b] += 1
    res["test_confusion_rows_true_cols_read"] = conf.tolist()
    res["per_digit_test_accuracy"] = {str(d): round(float(conf[d, d] / conf[d].sum()), 3) for d in range(10)}
    sw = {}
    for wr in sorted({s["writer"] for s in sp["test"]}):
        idx = [i for i, s in enumerate(sp["test"]) if s["writer"] == wr]
        sw[wr] = round(float((pred[idx] == yt[idx]).mean()), 3)
    res["per_test_writer_accuracy"] = sw
    print(json.dumps(res, indent=1))
    (OUT / f"recog-final-{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
