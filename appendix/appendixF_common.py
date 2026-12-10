# ============================================================
# Appendix F - shared settings and helpers (data loading, loss, batches, evaluation)
#
# Run in the same Python session as the main notebook, AFTER
#   Cell 1 (setup: DATASET_DIR, RESULTS_ROOT, GLOBAL_SEED) and
#   Cell 4 (model architectures).
# DATASET_DIR must point to the extracted dataset folder XCT_SegData_CFRP_FFRP_v1
# (sub-folders CFRP, FFRP_Autoclave, FFRP_Oven, each with XCT and MASK).
# Training settings follow the main experiments: Adam (lr 1e-3), learning rate x0.1 after 5 epochs
# without improvement (min 1e-5), early stopping after 20 epochs, at most 50 epochs,
# loss 0.5 cross-entropy + 0.5 soft Dice, one random 256x256 crop per training slice per epoch,
# validation on one fixed 256x256 centre crop per slice, metric = macro hard Dice.
# ============================================================
import os, re, time, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import tifffile
from pathlib import Path

KF_FOLDS      = globals().get("KF_FOLDS", 5)
KF_ONLY_FOLDS = globals().get("KF_ONLY_FOLDS", None)           # e.g. [0] for a quick test
KF_GAP        = globals().get("KF_GAP", 400)                   # slices removed on each side of the validation block
KF_MAX_EPOCHS = globals().get("KF_MAX_EPOCHS", 50)
KF_SEED       = globals().get("KF_SEED", int(globals().get("GLOBAL_SEED", 42)))
KF_BATCH, KF_PATCH = globals().get("KF_BATCH", 4), globals().get("KF_PATCH", 256)
KF_LR, KF_MIN_LR, KF_LR_FACTOR, KF_LR_PATIENCE, KF_STOP_PATIENCE = 1e-3, 1e-5, 0.1, 5, 20
KF_PROTOCOLS = globals().get("KF_PROTOCOLS", {
    "A1": dict(source=["CFRP"],          target=[]),                       # in-domain CFRP
    "A2": dict(source=["FFRP_Autoclave"], target=[]),                      # in-domain FFRP-A
})
KF_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert "DATASET_DIR" in globals() and "RESULTS_ROOT" in globals(), "Run Cell 1 (setup) first."
_base_ch = int(globals().get("BASE_CH", 32))
if "KF_MODELS" not in globals():
    assert "UNet" in globals() and "create_sslite_v1" in globals(), "Run the model-definition cell first."
    KF_MODELS = {"U-Net":      lambda: UNet(in_channels=1, num_classes=3, base_ch=_base_ch),
                 "SSU3+ (V1)": lambda: create_sslite_v1(num_classes=3)}
KF_OUT = Path(RESULTS_ROOT) / "appendix_F"; KF_OUT.mkdir(parents=True, exist_ok=True)
KF_CACHE = Path(globals().get("KF_CACHE", KF_OUT / "_cache")); KF_CACHE.mkdir(parents=True, exist_ok=True)

# ---------------- data: slices of each domain in z order, stored once as uint8 memory maps ----------------
_num = re.compile(r"(\d+)$")
def _z(p): m = _num.search(Path(p).stem); return int(m.group(1)) if m else -1

def kf_volume(domain):
    xp, yp = KF_CACHE / f"{domain}_X.npy", KF_CACHE / f"{domain}_Y.npy"
    if not (xp.exists() and yp.exists()):
        xd, md = Path(DATASET_DIR) / domain / "XCT", Path(DATASET_DIR) / domain / "MASK"
        masks = {p.stem: p for p in md.iterdir() if p.suffix.lower() in {".tif", ".tiff"}}
        xs = sorted([p for p in xd.iterdir() if p.suffix.lower() in {".tif", ".tiff"} and p.stem in masks], key=_z)
        h, w = tifffile.imread(str(xs[0])).shape
        X = np.lib.format.open_memmap(str(xp) + ".tmp", mode="w+", dtype=np.uint8, shape=(len(xs), h, w))
        Y = np.lib.format.open_memmap(str(yp) + ".tmp", mode="w+", dtype=np.uint8, shape=(len(xs), h, w))
        for i, p in enumerate(xs):
            X[i] = tifffile.imread(str(p)); Y[i] = tifffile.imread(str(masks[p.stem]))
        X.flush(); Y.flush(); del X, Y
        os.replace(str(xp) + ".tmp", xp); os.replace(str(yp) + ".tmp", yp)
    return np.load(xp, mmap_mode="r"), np.load(yp, mmap_mode="r")

KF_VOL = {}
for _d in sorted({d for p in KF_PROTOCOLS.values() for d in p["source"] + p["target"]}):
    KF_VOL[_d] = kf_volume(_d); print(f"{_d}: {len(KF_VOL[_d][0])} slices {KF_VOL[_d][0].shape[1:]}")

def fold_block(n, k, K=KF_FOLDS):
    a, b = (n * k) // K, (n * (k + 1)) // K
    return np.arange(a, b)

def train_indices(n, block, gap=KF_GAP):
    lo, hi = block[0] - gap, block[-1] + gap
    return np.array([i for i in range(n) if i < lo or i > hi])

def kf_split(domain, fold, mode, train_size):
    """Random five-fold partition: return (train_idx, val_idx) of one domain for one fold (fixed train size in every fold)."""
    n = len(KF_VOL[domain][0])
    perm = np.random.RandomState(KF_SEED).permutation(n)                       # fixed random K-fold partition
    parts = [np.sort(perm[(n * k) // KF_FOLDS: (n * (k + 1)) // KF_FOLDS]) for k in range(KF_FOLDS)]
    val = parts[fold]; rest = np.setdiff1d(np.arange(n), val)
    rs = np.random.RandomState(KF_SEED + 2000 + fold); tr = np.sort(rs.choice(rest, train_size, replace=False))
    return tr, val

def kf_train_size(domain):
    """Number of training slices used in every fold (fixed so that all folds train on the same number of slices)."""
    n = len(KF_VOL[domain][0]); return min(len(train_indices(n, fold_block(n, k))) for k in range(KF_FOLDS))

def even_subset(idx, m):
    return idx if len(idx) <= m else idx[np.linspace(0, len(idx) - 1, m).round().astype(int)]

# ---------------- loss / batches / evaluation ----------------
def kf_loss(logits, y):
    ce = F.cross_entropy(logits, y); p = torch.softmax(logits, 1)
    oh = F.one_hot(y, 3).permute(0, 3, 1, 2).float(); inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return 0.5 * ce + 0.5 * (1.0 - ((2 * inter + 1e-6) / (den + 1e-6)).mean())

def kf_prep(x):
    x = torch.from_numpy(np.ascontiguousarray(x)).float(); mn = x.amin((1, 2), keepdim=True); mx = x.amax((1, 2), keepdim=True)
    return ((x - mn) / (mx - mn).clamp_min(1e-6)).unsqueeze(1)

def kf_batch(rng, items):                       # items = list of (domain, slice index)
    P = KF_PATCH; xs, ys = [], []
    for d, i in items:
        X, Y = KF_VOL[d]; H, W = X.shape[1:]; r, c = rng.randint(0, H - P + 1), rng.randint(0, W - P + 1)
        x, y = np.array(X[i, r:r+P, c:c+P]), np.array(Y[i, r:r+P, c:c+P])
        if rng.rand() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
        if rng.rand() < 0.5: x, y = x[::-1], y[::-1]
        xs.append(np.ascontiguousarray(x)); ys.append(np.ascontiguousarray(y))
    return kf_prep(np.stack(xs)), torch.from_numpy(np.stack(ys)).long()

@torch.no_grad()
def kf_eval(model, domain, ids, bs=8):
    model.eval(); P = KF_PATCH; X, Y = KF_VOL[domain]; H, W = X.shape[1:]; r0, c0 = (H - P) // 2, (W - P) // 2
    tp, fp, fn = np.zeros(3), np.zeros(3), np.zeros(3)
    for s in range(0, len(ids), bs):
        b = ids[s:s + bs]
        x = kf_prep(np.stack([X[i, r0:r0+P, c0:c0+P] for i in b])).to(KF_DEVICE)
        y = torch.from_numpy(np.stack([np.array(Y[i, r0:r0+P, c0:c0+P]) for i in b])).long().to(KF_DEVICE)
        out = model(x); out = out[0] if isinstance(out, (list, tuple)) else out; pr = out.argmax(1)
        for c in range(3):
            tp[c] += ((pr == c) & (y == c)).sum().item(); fp[c] += ((pr == c) & (y != c)).sum().item(); fn[c] += ((pr != c) & (y == c)).sum().item()
    return tp, fp, fn

def dice_macro(tp, fp, fn): return float((2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean())
