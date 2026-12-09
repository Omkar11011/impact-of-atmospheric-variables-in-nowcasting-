#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#model
import os, sys, gc, json, math, time, pickle, argparse, contextlib, warnings
from typing import Dict, List, Tuple, NamedTuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", message=".*findfont.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*Mean of empty slice.*")

VERSION = "v12"

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
LOCATION_ROOTS = {
    "CMZ":         "/home/omkar/bilinear_coremonsoonzone6h_v525",
    "WesternGhat": "/home/omkar/bilinear_westernghat6h_v525",
}
LOC_LABELS  = {"CMZ": "Central India", "WesternGhat": "Peninsular India"}
REGIMES     = ["WITH_FUTURE", "NO_FUTURE"]
REGIME_LONG = {"WITH_FUTURE": "ERA5 with future", "NO_FUTURE": "ERA5 without future"}

SAVE_DIR = "./RESULTS_v13"

IN_FRAMES, OUT_FRAMES, ERA_T = 12, 12, 12
BASE_CH        = 64        # IMERG stream width
ERA5_BASE_CH   = 32        # ERA5 stream width (ERA5 is smooth, 0.25 deg native)
GRAD_CHECKPOINT = True     # recompute encoder activations in backward (saves GPU memory)

EPOCHS       = 15
LR           = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE   = 16
EVAL_BATCH   = 16
SEEDS        = [0, 1, 2]

THRESHOLDS     = [1.0, 5.0, 10.0]   # mm/h
FSS_WINDOWS    = [1, 5, 9, 13]      # neighbourhood width in pixels (odd, centred)
PRIMARY_THRS   = [1.0, 5.0]         # thresholds used JOINTLY for the Top-5 selection and the main figure
                                    # (checkpoint selection during training uses val RMSE)
SEPARATE_THRS  = [t for t in THRESHOLDS if t not in PRIMARY_THRS]   # 10 mm/h: always plotted separately
PRIMARY_SET    = tuple(PRIMARY_THRS)
PLOT_GROUPS    = [g for g in (PRIMARY_THRS, SEPARATE_THRS) if g]   # thresholds drawn together in one figure
COMBINED_W_RMSE = 0.5               # weight of dRMSE in the combined score; the rest is split equally over the FSS thresholds
PRIMARY_WINDOW = 13                 # ~140 km
N_PFI_RPT      = 5
PFI_SEED       = 2024
TOP_K          = 5                  # number of selected variables = Top-K used for the stability count

STRATEGIES = ["IMERG_only", "AllVars", "Top5"]

# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HAS_CUDA = DEVICE.type == "cuda"
HAS_AMP  = HAS_CUDA
NUM_WORKERS = min(2, os.cpu_count() or 2) if HAS_CUDA else 0
if HAS_CUDA:
    torch.backends.cudnn.benchmark = True

SPLITS = ("train", "val", "test")
LEAD_MIN = [(i + 1) * 30 for i in range(OUT_FRAMES)]
LEADS    = [f"L{i+1:02d}" for i in range(OUT_FRAMES)]

# paths (set in setup_dirs)
DIRS: Dict[str, str] = {}


def setup_dirs():
    DIRS.update({k: os.path.join(SAVE_DIR, v) for k, v in dict(
        logs="logs", ckpt="checkpoints", res="results", pfi="results/pfi",
        eval="results/eval", ps="results/persample", plots_main="plots/main",
        plots_supp="plots/supplementary", captions_main="captions/main",
        captions_supp="captions/supplementary").items()})
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# SMALL UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def fprint(*a, **k):
    print(*a, **k, flush=True)


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if HAS_CUDA:
        torch.cuda.manual_seed_all(seed)


def free_gpu():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()


def thr_tag(t):
    return f"{t:g}"


def fss_key(w, t):
    return f"FSS_w{w}_t{t:g}"


def set_tag(thrs):
    """Threshold set used jointly in one combined score: (5,) -> '5', (1, 5) -> '1+5'."""
    return "+".join(f"{t:g}" for t in thrs)


def group_tag(thrs):
    """Figure-name suffix for a group of thresholds drawn in one figure: [1, 5] -> 'thr1_5'."""
    return "thr" + "_".join(f"{t:g}" for t in thrs)


def thr_text(thrs):
    """[1, 5] -> '1 and 5', [1, 5, 10] -> '1, 5 and 10'."""
    s = [f"{t:g}" for t in thrs]
    return s[0] if len(s) == 1 else ", ".join(s[:-1]) + " and " + s[-1]


def combined_formula(thrs):
    """Caption text for the combined importance score of a threshold set."""
    wf = (1.0 - COMBINED_W_RMSE) / len(thrs)
    fss = " + ".join(f"{wf:g} x min-max(FSS importance at {t:g} mm/h)" for t in thrs) if len(thrs) > 1 \
        else f"{wf:g} x min-max(FSS importance)"
    return f"{COMBINED_W_RMSE:g} x min-max(RMSE importance) + {fss}"


def run_name(loc, regime, strat, seed):
    if strat == "IMERG_only":
        return f"{loc}__IMERG_only__seed{seed}"
    return f"{loc}__{regime}__{strat}__seed{seed}"


def model_key(regime, strat):
    return "IMERG_only" if strat == "IMERG_only" else f"{strat}_{regime}"


MODEL_KEYS = ["IMERG_only"] + [f"{s}_{r}" for s in ("AllVars", "Top5") for r in REGIMES]


# ─────────────────────────────────────────────────────────────────────────────
# DATASET METADATA (written by prepare_dataset_v525.py)
# ─────────────────────────────────────────────────────────────────────────────
_META: Dict[str, dict] = {}


def load_meta(root):
    if root not in _META:
        p = os.path.join(root, "complete_metadata.pkl")
        if not os.path.exists(os.path.join(root, "DATASET_COMPLETE.json")):
            raise FileNotFoundError(f"{root}: DATASET_COMPLETE.json missing - finish the data preparation first")
        with open(p, "rb") as f:
            _META[root] = pickle.load(f)
    return _META[root]


def norm_stats(root):
    s = load_meta(root)["normalization_stats"]["IMERG_precip"]
    if s.get("transform") != "log1p_zscore":
        raise ValueError(f"{root}: unexpected IMERG transform {s.get('transform')}")
    return float(s["mean"]), float(s["std"])


def valid_samples(root, split):
    """One mask for every model: a sample is used only if both its IMERG and
    all its ERA5 tensors are valid (identical sample sets -> paired tests)."""
    recs = load_meta(root)["metadata_by_split"][split]
    keep = [r for r in recs if r["imerg_valid"] and r["era5_valid"]]
    return (np.array([r["pos"] for r in keep], dtype=np.int64),
            [r["imerg_start"] for r in keep], len(recs))


def pixel_size_km(root):
    md = load_meta(root)
    lat = np.asarray(md["lat_grid"], float); lon = np.asarray(md["lon_grid"], float)
    dlat = float(np.abs(np.diff(lat)).mean()); dlon = float(np.abs(np.diff(lon)).mean())
    dy = dlat * 111.195
    dx = dlon * 111.195 * math.cos(math.radians(float(lat.mean())))
    return math.sqrt(dx * dy), dy, dx


def window_km(root):
    px, _, _ = pixel_size_km(root)
    return {w: w * px for w in FSS_WINDOWS}


def grid_hw(root):
    md = load_meta(root)
    return len(md["lat_grid"]), len(md["lon_grid"])


# ─────────────────────────────────────────────────────────────────────────────
# ERA5 VARIABLE DISCOVERY
# ─────────────────────────────────────────────────────────────────────────────
class ERA5Var(NamedTuple):
    var_name: str
    label: str
    wf_dir: str
    nf_dir: str


_SHORT = {"r": "RH", "u": "U-wind", "v": "V-wind", "t": "Temp", "z": "Geopot",
          "q": "Sp-hum", "cape": "CAPE", "tcwv": "TCWV", "d2m": "Td2m", "t2m": "T2m",
          "u10": "U10m", "v10": "V10m", "sp": "Psurf", "msl": "MSLP", "w": "Omega"}


def short_label(vn):
    if "_lev" in vn:
        cf, lv = vn.split("_lev", 1)
        return f"{_SHORT.get(cf, cf.upper())}@{lv}hPa"
    return _SHORT.get(vn, vn.upper())


def era5_file(root, ev, split, regime):
    folder = ev.wf_dir if regime == "WITH_FUTURE" else ev.nf_dir
    fname = "C_12_full.pt" if regime == "WITH_FUTURE" else "X_12_repeat_full.pt"
    return os.path.join(root, "ERA5_PL", folder, f"{split}_FULL", fname)


def discover_era5_vars(root):
    d = os.path.join(root, "ERA5_PL")
    if not os.path.isdir(d):
        raise FileNotFoundError(d)
    found, skipped = [], []
    for wf in sorted(os.listdir(d)):
        if wf.endswith("_nofuture") or "__" not in wf or not os.path.isdir(os.path.join(d, wf)):
            continue
        vn = wf.rsplit("__", 1)[-1]
        ev = ERA5Var(vn, short_label(vn), wf, wf + "_nofuture")
        miss = [(s, r) for s in SPLITS for r in REGIMES if not os.path.exists(era5_file(root, ev, s, r))]
        if miss:
            skipped.append((wf, miss[:2])); continue
        found.append(ev)
    labels = [e.label for e in found]
    dup = sorted({l for l in labels if labels.count(l) > 1})
    if dup:
        raise RuntimeError(f"{root}: duplicate ERA5 labels {dup}; rename the group folders")
    for wf, m in skipped:
        fprint(f"  WARNING {root}: {wf} skipped (missing {m})")
    return found


# ─────────────────────────────────────────────────────────────────────────────
# PHYSICAL CATEGORIES (block PFI for correlated predictors, Strobl et al. 2008)
# ─────────────────────────────────────────────────────────────────────────────
ERA5_CATEGORIES = {
    "Category-1": lambda l: l == "TCWV" or l.startswith("RH@") or l.startswith("Sp-hum@"),
    "Category-2": lambda l: l.startswith("U-wind@") or l.startswith("V-wind@"),
    "Category-3": lambda l: l == "CAPE" or l.startswith("Temp@"),
    "Category-4": lambda l: l.startswith("Omega@") or l.startswith("Geopot@"),
}
ERA5_WIND_SUB = {
    "Category-2(i)":  lambda l: any(l.startswith(p) for p in
                                    ("U-wind@850hPa", "V-wind@850hPa", "U-wind@1000hPa", "V-wind@1000hPa")),
    "Category-2(ii)": lambda l: any(l.startswith(p) for p in
                                    ("U-wind@500hPa", "V-wind@500hPa", "U-wind@700hPa", "V-wind@700hPa",
                                     "U-wind@200hPa", "V-wind@200hPa")),
}
CAT_FORMAL = {"Category-1": "Moisture", "Category-2": "Wind", "Category-3": "Thermodynamic",
              "Category-4": "Dynamic", "Category-2(i)": "Wind, low level",
              "Category-2(ii)": "Wind, mid/upper level", "IMERG": "IMERG input"}


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
def _safe_load(path):
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class NowcastDataset(Dataset):
    """Returns (imerg (T_in,H,W), era5 (V,T_era,H,W), target (T_out,H,W)).
    Tensors are memory-mapped; only valid samples are exposed.
    `perm` maps "IMERG" or an ERA5 variable index to a permutation of the
    exposed samples (used for permutation importance; no data is copied)."""

    def __init__(self, root, split, era5_vars, regime):
        self.pos, self.t0, _ = valid_samples(root, split)
        base = os.path.join(root, "IMERG", f"{split}_FULL")
        self.X = _safe_load(os.path.join(base, "X_12_full.pt"))
        self.Y = _safe_load(os.path.join(base, "Y_12_full.pt"))
        self.E = [_safe_load(era5_file(root, ev, split, regime)) for ev in era5_vars]
        self.H, self.W = grid_hw(root)
        n = self.X.shape[0]
        if tuple(self.X.shape[1:]) != (IN_FRAMES, 1, self.H, self.W):
            raise ValueError(f"{root}/{split}: X shape {tuple(self.X.shape)}")
        if tuple(self.Y.shape[1:]) != (OUT_FRAMES, 1, self.H, self.W) or self.Y.shape[0] != n:
            raise ValueError(f"{root}/{split}: Y shape {tuple(self.Y.shape)}")
        for ev, e in zip(era5_vars, self.E):
            if tuple(e.shape) != (n, ERA_T, 1, self.H, self.W):
                raise ValueError(f"{ev.label} {split}/{regime}: shape {tuple(e.shape)}")
        if len(self.pos) and self.pos.max() >= n:
            raise ValueError(f"{root}/{split}: metadata positions exceed tensor length")
        self.perm: Dict = {}

    def __len__(self):
        return len(self.pos)

    def _src(self, key, j):
        p = self.perm.get(key)
        return int(self.pos[j if p is None else p[j]])

    def __getitem__(self, j):
        i = int(self.pos[j])
        x = self.X[self._src("IMERG", j)].float().reshape(IN_FRAMES, self.H, self.W)
        y = self.Y[i].float().reshape(OUT_FRAMES, self.H, self.W)
        if self.E:
            e = torch.stack([self.E[v][self._src(v, j)].float().reshape(ERA_T, self.H, self.W)
                             for v in range(len(self.E))])
        else:
            e = torch.zeros(0, ERA_T, self.H, self.W)
        return x, e, y


def make_loader(ds, train, seed=0):
    kw = dict(num_workers=NUM_WORKERS, pin_memory=HAS_CUDA)
    if NUM_WORKERS > 0:
        kw.update(prefetch_factor=2, persistent_workers=train)
    if train:
        g = torch.Generator(); g.manual_seed(seed)
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, generator=g, **kw)
    return DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, drop_last=False, **kw)


# ─────────────────────────────────────────────────────────────────────────────
# VERIFICATION STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
def denorm(z, mu, sigma):
    """Inverse of the data-preparation transform z = (log1p(rain) - mu)/sigma."""
    return torch.expm1(z.float() * sigma + mu).clamp_(min=0.0)


@torch.no_grad()
def batch_stats(pm, ym):
    """pm, ym: (B, L, H, W) rain rate (mm/h).  Returns per-sample sums:
    sse, sae (B,L); fss_num, fss_den (B,L,S,T); cont (B,L,T,4) = hits, misses,
    false alarms, correct negatives (threshold: >=)."""
    B, L, Hh, Ww = pm.shape
    d = pm - ym
    sse = (d * d).sum((2, 3)); sae = d.abs().sum((2, 3))
    S, T = len(FSS_WINDOWS), len(THRESHOLDS)
    num = torch.zeros(B, L, S, T, device=pm.device); den = torch.zeros_like(num)
    cont = torch.zeros(B, L, T, 4, device=pm.device)
    npix = float(Hh * Ww)
    for ti, t in enumerate(THRESHOLDS):
        pb = (pm >= t).float(); tb = (ym >= t).float()
        h = (pb * tb).sum((2, 3)); nf = pb.sum((2, 3)); no = tb.sum((2, 3))
        cont[..., ti, 0] = h; cont[..., ti, 1] = no - h
        cont[..., ti, 2] = nf - h; cont[..., ti, 3] = npix - nf - no + h
        for si, w in enumerate(FSS_WINDOWS):
            if w == 1:
                pf, tf = pb, tb
            else:   # fraction of the w x w square, zero padding outside the domain
                pf = F.avg_pool2d(pb, w, stride=1, padding=w // 2, count_include_pad=True)
                tf = F.avg_pool2d(tb, w, stride=1, padding=w // 2, count_include_pad=True)
            num[..., si, ti] = ((pf - tf) ** 2).sum((2, 3))
            den[..., si, ti] = (pf * pf + tf * tf).sum((2, 3))
    return sse, sae, num, den, cont


class StatAccumulator:
    FIELDS = ("sse", "sae", "num", "den", "cont")

    def __init__(self, per_sample):
        self.per_sample = per_sample; self.n = 0; self.npix = None
        self.data = {k: [] for k in self.FIELDS} if per_sample else {k: None for k in self.FIELDS}

    def add(self, stats, npix):
        self.npix = npix
        for k, v in zip(self.FIELDS, stats):
            a = v.double().cpu().numpy()
            if self.per_sample:
                self.data[k].append(a)
            else:
                s = a.sum(0)
                self.data[k] = s if self.data[k] is None else self.data[k] + s
        self.n += stats[0].shape[0]

    def arrays(self):
        if self.per_sample:
            return {k: np.concatenate(v, 0) for k, v in self.data.items()}
        return dict(self.data)

    def sums(self):
        if self.per_sample:
            return {k: np.concatenate(v, 0).sum(0) for k, v in self.data.items()}
        return dict(self.data)


def scores_from_sums(sse, sae, num, den, cont, nsamp, npix, windows, thresholds):
    """Pooled verification scores from summed statistics (Part 2 uses the same
    code and additionally reports frequency bias).  Leading dimensions (e.g. bootstrap replicates) are allowed:
    sse,sae (...,L); num,den (...,L,S,T); cont (...,L,T,4); nsamp (...).
    Returns name -> (..., L).  Undefined scores are NaN."""
    n = (np.asarray(nsamp, float) * float(npix))[..., None]
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["RMSE"] = np.sqrt(sse / n)
        out["MAE"] = sae / n
        for si, w in enumerate(windows):
            for ti, t in enumerate(thresholds):
                dd = den[..., si, ti]
                out[f"FSS_w{w}_t{t:g}"] = np.where(dd > 0, 1.0 - num[..., si, ti] / np.where(dd > 0, dd, 1.0), np.nan)
        for ti, t in enumerate(thresholds):
            h, m, fa, cr = (cont[..., ti, k] for k in range(4))
            tot = h + m + fa + cr
            f0 = np.where(tot > 0, (h + m) / np.where(tot > 0, tot, 1.0), np.nan)
            out[f"BaseRate_t{t:g}"] = f0
            out[f"FSSuseful_t{t:g}"] = 0.5 + f0 / 2.0
            out[f"POD_t{t:g}"] = np.where(h + m > 0, h / np.where(h + m > 0, h + m, 1.0), np.nan)
            out[f"FAR_t{t:g}"] = np.where(h + fa > 0, fa / np.where(h + fa > 0, h + fa, 1.0), np.nan)
            out[f"CSI_t{t:g}"] = np.where(h + m + fa > 0, h / np.where(h + m + fa > 0, h + m + fa, 1.0), np.nan)
            dh = (h + m) * (m + cr) + (h + fa) * (fa + cr)
            out[f"HSS_t{t:g}"] = np.where(dh > 0, 2.0 * (h * cr - m * fa) / np.where(dh > 0, dh, 1.0), np.nan)
    return out


def lead_mean(per_lead):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {k: np.nanmean(v, axis=-1) for k, v in per_lead.items()}


def scores_from_acc(acc):
    s = acc.sums()
    pl = scores_from_sums(s["sse"], s["sae"], s["num"], s["den"], s["cont"], acc.n, acc.npix,
                          FSS_WINDOWS, THRESHOLDS)
    return pl, lead_mean(pl)


@contextlib.contextmanager
def _amp():
    if HAS_AMP:
        with torch.autocast("cuda", dtype=torch.float16):
            yield
    else:
        yield


@torch.no_grad()
def run_eval(model, loader, mu, sigma, per_sample=False):
    model.eval(); acc = StatAccumulator(per_sample)
    for xi, xe, y in loader:
        xi = xi.to(DEVICE, non_blocking=True); xe = xe.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        with _amp():
            p = model(xi, xe)
        pm = denorm(p, mu, sigma); ym = denorm(y, mu, sigma)
        if not torch.isfinite(pm).all() or not torch.isfinite(ym).all():
            raise FloatingPointError("non-finite prediction or target during evaluation")
        acc.add(batch_stats(pm, ym), pm.shape[2] * pm.shape[3])
        del xi, xe, y, p, pm, ym
    free_gpu()
    return acc


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class ConvBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), _gn(co), nn.GELU(),
                                 nn.Conv2d(co, co, 3, padding=1), _gn(co), nn.GELU())

    def forward(self, x):
        return self.net(x)


class FrameEncoder(nn.Module):
    """U-Net encoder applied to ONE time step (weights shared over time)."""
    def __init__(self, ci, b):
        super().__init__()
        self.e1, self.e2 = ConvBlock(ci, b), ConvBlock(b, 2 * b)
        self.e3, self.e4 = ConvBlock(2 * b, 4 * b), ConvBlock(4 * b, 8 * b)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        s1 = self.e1(x); s2 = self.e2(self.pool(s1)); s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        return s1, s2, s3, s4


class TemporalFuse(nn.Module):
    """Skip connection over ALL time steps: (B*T,C,H,W) -> (B,T*C,H,W) -> 1x1 conv -> (B,C,H,W)."""
    def __init__(self, c, T):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(c * T, c, 1), _gn(c), nn.GELU())

    def forward(self, s, B, T):
        return self.proj(s.reshape(B, T * s.shape[1], s.shape[2], s.shape[3]))


class ConvLSTMCell(nn.Module):
    def __init__(self, ci, ch, k=3):
        super().__init__()
        self.ch = ch
        self.gates = nn.Conv2d(ci + ch, 4 * ch, k, padding=k // 2)
        with torch.no_grad():                       # forget-gate bias = 1 (Jozefowicz et al. 2015)
            self.gates.bias.zero_(); self.gates.bias[ch:2 * ch].fill_(1.0)

    def forward(self, x, h, c):
        i, f, g, o = self.gates(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class SequenceEncoder(nn.Module):
    """Encodes a sequence (B,T,C,H,W) along ITS OWN time axis: shared frame
    encoder, temporally fused skips, ConvLSTM over the bottleneck sequence."""
    def __init__(self, ci, b, T, use_ckpt):
        super().__init__()
        self.T, self.use_ckpt = T, use_ckpt
        self.enc = FrameEncoder(ci, b)
        self.f1, self.f2, self.f3 = TemporalFuse(b, T), TemporalFuse(2 * b, T), TemporalFuse(4 * b, T)
        self.cell = ConvLSTMCell(8 * b, 8 * b)

    def forward(self, x):
        B, T, C, Hh, Ww = x.shape
        if T != self.T:
            raise ValueError(f"sequence length {T} != {self.T}")
        xf = x.reshape(B * T, C, Hh, Ww)
        if self.use_ckpt and self.training and torch.is_grad_enabled():
            s1, s2, s3, s4 = grad_checkpoint(self.enc, xf, use_reentrant=False)
        else:
            s1, s2, s3, s4 = self.enc(xf)
        skips = (self.f1(s1, B, T), self.f2(s2, B, T), self.f3(s3, B, T))
        s4 = s4.reshape(B, T, *s4.shape[1:])
        h = torch.zeros(B, self.cell.ch, s4.shape[3], s4.shape[4], device=x.device, dtype=s4.dtype)
        c = torch.zeros_like(h)
        for t in range(T):
            h, c = self.cell(s4[:, t], h, c)
        return skips, h


def _mix(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 1), _gn(co), nn.GELU())


class NowcastNet(nn.Module):
    """Dual-stream ConvLSTM U-Net.  IMERG stream: 1 channel per half-hourly
    frame.  ERA5 stream (only if V>0): V channels per ERA5 time step.  The
    streams are fused at the three skip levels and at the bottleneck; the
    decoder predicts the 12 future frames directly."""
    def __init__(self, n_era5, b=None, be=None, use_ckpt=None):
        super().__init__()
        b = b or BASE_CH; be = be or ERA5_BASE_CH
        use_ckpt = GRAD_CHECKPOINT if use_ckpt is None else use_ckpt
        self.n_era5 = n_era5
        self.imerg = SequenceEncoder(1, b, IN_FRAMES, use_ckpt)
        if n_era5 > 0:
            self.era5 = SequenceEncoder(n_era5, be, ERA_T, use_ckpt)
            self.mix1, self.mix2, self.mix3 = _mix(b + be, b), _mix(2 * (b + be), 2 * b), _mix(4 * (b + be), 4 * b)
            self.mixb = ConvBlock(8 * (b + be), 8 * b)
        else:
            self.era5 = None
        self.u3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), ConvBlock(8 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), ConvBlock(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), ConvBlock(2 * b, b)
        self.head = nn.Conv2d(b, OUT_FRAMES, 1)

    def forward(self, x_imerg, x_era5=None):
        (k1, k2, k3), h = self.imerg(x_imerg.unsqueeze(2))                 # (B,T,1,H,W)
        if self.era5 is not None:
            if x_era5 is None or x_era5.ndim != 5 or x_era5.shape[1] != self.n_era5:
                raise ValueError(f"expected ERA5 input (B,{self.n_era5},T,H,W), got "
                                 f"{None if x_era5 is None else tuple(x_era5.shape)}")
            xe = x_era5.permute(0, 2, 1, 3, 4).contiguous()                  # (B,T,V,H,W)
            (e1, e2, e3), he = self.era5(xe)
            k1 = self.mix1(torch.cat([k1, e1], 1)); k2 = self.mix2(torch.cat([k2, e2], 1))
            k3 = self.mix3(torch.cat([k3, e3], 1)); h = self.mixb(torch.cat([h, he], 1))
        d = self.d3(torch.cat([self.u3(h), k3], 1))
        d = self.d2(torch.cat([self.u2(d), k2], 1))
        d = self.d1(torch.cat([self.u1(d), k1], 1))
        return self.head(d)


def build_model(n_era5, seed=None):
    if seed is not None:
        set_seed(seed)
    return NowcastNet(n_era5).to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING  (two checkpoints per run: best weights + last full state)
# ─────────────────────────────────────────────────────────────────────────────
def _grad_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=HAS_AMP)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=HAS_AMP)


def _optimizer(model):
    dec, nodec = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (nodec if p.ndim == 1 else dec).append(p)
    return torch.optim.AdamW([{"params": dec, "weight_decay": WEIGHT_DECAY},
                              {"params": nodec, "weight_decay": 0.0}], lr=LR)


def ckpt_paths(name):
    return (os.path.join(DIRS["ckpt"], f"{name}_best.pt"), os.path.join(DIRS["ckpt"], f"{name}_last.pt"),
            os.path.join(DIRS["ckpt"], f"{name}_status.json"))


def train_run(name, n_era5, tr_ds, va_ds, mu, sigma, seed, variables):
    best_p, last_p, stat_p = ckpt_paths(name)
    st = read_json(stat_p)
    if st and st.get("finished"):
        if st.get("variables") != variables:
            raise RuntimeError(f"{name} was trained with variables {st.get('variables')} but now "
                               f"{variables}; delete its checkpoints to retrain")
        return st
    model = build_model(n_era5, seed)
    opt = _optimizer(model)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 10)
    scaler = _grad_scaler()
    start, best, hist = 1, float("inf"), []
    if os.path.exists(last_p):
        ck = torch.load(last_p, map_location=DEVICE, weights_only=True)
        if ck.get("variables") != variables:
            raise RuntimeError(f"{name}: checkpoint variables differ; delete it to retrain")
        if "opt" not in ck:          # training had finished; only the status file was not yet written
            pd.DataFrame(ck["hist"]).to_csv(os.path.join(DIRS["logs"], f"{name}_history.csv"), index=False)
            st = {"finished": True, "best_val_rmse": ck["best"], "epochs": ck["epoch"],
                  "variables": variables, "seed": seed}
            atomic_json(stat_p, st)
            return st
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        fprint(f"  resumed {name} after epoch {ck['epoch']} (best val RMSE {best:.4f})")
        with open(os.path.join(DIRS["logs"], f"{name}.jsonl"), "w") as f:     # log = checkpointed history only
            for row in hist:
                f.write(json.dumps(row) + "\n")
        del ck
    fprint(f"\n  Training {name}  (ERA5 vars={n_era5}, seed={seed}, epochs {start}..{EPOCHS})")
    tr_ld = make_loader(tr_ds, train=True, seed=seed)
    va_ld = make_loader(va_ds, train=False)
    for ep in range(start, EPOCHS + 1):
        tr_ld.generator.manual_seed(seed * 1_000_003 + ep)          # reproducible order, also after resume
        model.train(); t_start = time.time(); tot, nb = 0.0, 0
        lr_ep = opt.param_groups[0]["lr"]
        for xi, xe, y in tr_ld:
            xi = xi.to(DEVICE, non_blocking=True); xe = xe.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with _amp():
                p = model(xi, xe)
            loss = F.mse_loss(p.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: non-finite training loss at epoch {ep}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += loss.item(); nb += 1
        sched.step()
        if nb == 0:
            raise RuntimeError(f"{name}: no training batches (dataset smaller than BATCH_SIZE?)")
        _, sc = scores_from_acc(run_eval(model, va_ld, mu, sigma))
        row = {"epoch": ep, "lr": lr_ep, "train_loss": tot / nb, "time_s": round(time.time() - t_start, 1)}
        row.update({f"val_{k}": float(v) for k, v in sc.items()})
        hist.append(row)
        with open(os.path.join(DIRS["logs"], f"{name}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        fss_txt = "  ".join(f"FSS{w}/{t:g}={sc[fss_key(w, t)]:.3f}" for t in THRESHOLDS for w in (FSS_WINDOWS[0], FSS_WINDOWS[-1]))
        fprint(f"  ep{ep:02d}/{EPOCHS} loss={row['train_loss']:.5f} valRMSE={sc['RMSE']:.4f} {fss_txt} "
               f"t={row['time_s']:.0f}s")
        if sc["RMSE"] < best:
            best = float(sc["RMSE"])
            atomic_torch_save(model.state_dict(), best_p)
        atomic_torch_save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                           "sched": sched.state_dict(), "scaler": scaler.state_dict(), "best": best,
                           "hist": hist, "variables": variables, "seed": seed}, last_p)
    # training finished: keep last-epoch weights, drop the optimizer state (disk/memory)
    atomic_torch_save({"epoch": EPOCHS, "model": model.state_dict(), "best": best, "hist": hist,
                       "variables": variables, "seed": seed}, last_p)
    pd.DataFrame(hist).to_csv(os.path.join(DIRS["logs"], f"{name}_history.csv"), index=False)
    st = {"finished": True, "best_val_rmse": best, "epochs": EPOCHS, "variables": variables, "seed": seed}
    atomic_json(stat_p, st)
    del model, opt, sched, scaler, tr_ld, va_ld
    free_gpu()
    return st


def ckpt_fingerprint(name):
    """Content hash of the best checkpoint.  Cached PFI and evaluation results
    are reused only if they were computed from exactly these weights."""
    import hashlib
    best_p, _, _ = ckpt_paths(name)
    h = hashlib.blake2b(digest_size=12)
    with open(best_p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_best(name, n_era5):
    best_p, _, _ = ckpt_paths(name)
    if not os.path.exists(best_p):
        raise FileNotFoundError(best_p)
    model = NowcastNet(n_era5).to(DEVICE)
    model.load_state_dict(torch.load(best_p, map_location=DEVICE, weights_only=True))
    return model.eval()


# ─────────────────────────────────────────────────────────────────────────────
# PERMUTATION FEATURE IMPORTANCE  (VAL split; Breiman 2001; McGovern et al. 2019)
# ─────────────────────────────────────────────────────────────────────────────
def pfi_features(era5_vars):
    """Individual features (IMERG + each ERA5 variable) and physical blocks
    (all variables of a category permuted jointly with ONE permutation)."""
    labels = [e.label for e in era5_vars]
    feats = [("IMERG", "variable", ["IMERG"], ["IMERG"])]
    feats += [(l, "variable", [v], [l]) for v, l in enumerate(labels)]
    for name, fn in list(ERA5_CATEGORIES.items()) + list(ERA5_WIND_SUB.items()):
        idx = [v for v, l in enumerate(labels) if fn(l)]
        if idx:
            feats.append((name, "block", idx, [labels[v] for v in idx]))
        elif name in ERA5_CATEGORIES:
            fprint(f"  note: no variable in {name} ({CAT_FORMAL[name]})")
    return feats


def _pfi_row(name, kind, members, base_pl, perm_pls):
    """Importance = loss of skill when the feature is permuted, lead-mean.
    dRMSE = RMSE_perm - RMSE_base ; dFSS = FSS_base - FSS_perm (both >0 = important)."""
    row = {"Feature": name, "Kind": kind, "Members": "|".join(members), "n_members": len(members)}
    d_r = np.array([pl["RMSE"] - base_pl["RMSE"] for pl in perm_pls])            # (R, L)
    row["Mean_dRMSE"] = float(np.nanmean(d_r))
    row["RepStd_dRMSE"] = float(np.nanstd(np.nanmean(d_r, 1), ddof=1)) if len(perm_pls) > 1 else 0.0
    for l, lab in enumerate(LEADS):
        row[f"dRMSE_{lab}"] = float(np.nanmean(d_r[:, l]))
    for w in FSS_WINDOWS:
        for t in THRESHOLDS:
            k = fss_key(w, t)
            d_f = np.array([base_pl[k] - pl[k] for pl in perm_pls])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                row[f"Mean_dFSS_w{w}_t{t:g}"] = float(np.nanmean(d_f))
                row[f"RepStd_dFSS_w{w}_t{t:g}"] = (float(np.nanstd(np.nanmean(d_f, 1), ddof=1))
                                                   if len(perm_pls) > 1 else 0.0)
                if w == PRIMARY_WINDOW:
                    for l, lab in enumerate(LEADS):
                        row[f"dFSS_w{w}_t{t:g}_{lab}"] = float(np.nanmean(d_f[:, l]))
    return row


def cached_pfi(name, fp):
    """Finished PFI table of this exact checkpoint, or None (stale tables are removed)."""
    final_p = os.path.join(DIRS["pfi"], f"{name}__pfi.csv")
    if not os.path.exists(final_p):
        return None
    df = pd.read_csv(final_p)
    if "Ckpt_hash" in df.columns and (df["Ckpt_hash"] == fp).all():
        return df
    fprint(f"  {name}: cached PFI belongs to different weights - recomputing")
    os.remove(final_p)
    return None


def run_pfi(name, model, va_ds, mu, sigma, era5_vars, fp):
    """Resumable at feature granularity (one CSV row appended per feature)."""
    final_p = os.path.join(DIRS["pfi"], f"{name}__pfi.csv")
    cached = cached_pfi(name, fp)
    if cached is not None:
        return cached
    part_p = final_p.replace(".csv", "_partial.csv")
    done = pd.read_csv(part_p) if os.path.exists(part_p) else pd.DataFrame()
    if len(done) and not ("Ckpt_hash" in done.columns and (done["Ckpt_hash"] == fp).all()):
        os.remove(part_p); done = pd.DataFrame()                     # partial run of other weights
    done_names = set(done["Feature"]) if len(done) else set()
    fprint(f"  PFI {name}: baseline ...")
    base_pl, base_lm = scores_from_acc(run_eval(model, make_loader(va_ds, False), mu, sigma))
    n = len(va_ds)
    perms = [np.random.default_rng([PFI_SEED, r]).permutation(n) for r in range(N_PFI_RPT)]
    for fname, kind, keys, members in pfi_features(era5_vars):
        if fname in done_names:
            continue
        perm_pls = []
        for r in range(N_PFI_RPT):
            va_ds.perm = {k: perms[r] for k in keys}
            pl, _ = scores_from_acc(run_eval(model, make_loader(va_ds, False), mu, sigma))
            perm_pls.append(pl)
        va_ds.perm = {}
        row = _pfi_row(fname, kind, members, base_pl, perm_pls)
        row["Ckpt_hash"] = fp
        pd.DataFrame([row]).to_csv(part_p, mode="a", header=not os.path.exists(part_p), index=False)
        fprint(f"    {fname:<22} dRMSE={row['Mean_dRMSE']:+.5f}  " +
               "  ".join(f"dFSS(w{PRIMARY_WINDOW},{t:g})={row[f'Mean_dFSS_w{PRIMARY_WINDOW}_t{t:g}']:+.5f}"
                         for t in PRIMARY_THRS))
    df = pd.read_csv(part_p)
    df["Baseline_RMSE"] = float(base_lm["RMSE"])
    os.replace(part_p, final_p)
    df.to_csv(final_p, index=False)
    return df


def aggregate_seeds(dfs):
    """Mean over seeds of every importance column; across-seed std (ddof=1)
    of the lead-mean importances; mean within-seed permutation std."""
    allx = pd.concat([d.assign(_seed=i) for i, d in enumerate(dfs)], ignore_index=True)
    num_cols = [c for c in allx.columns if c.startswith(("Mean_", "dRMSE_", "dFSS_", "RepStd_"))]
    g = allx.groupby(["Feature", "Kind", "Members", "n_members"], sort=False)
    out = g[num_cols].mean().reset_index()
    for c in [c for c in num_cols if c.startswith("Mean_")]:
        out["SeedStd_" + c[5:]] = g[c].std(ddof=1).values if len(dfs) > 1 else 0.0
    out["n_seeds"] = g.size().values
    return out


# ─────────────────────────────────────────────────────────────────────────────
# RANKING AND SELECTION  (TRAIN/VAL only)
# ─────────────────────────────────────────────────────────────────────────────
def _norm01(a):
    a = np.nan_to_num(np.asarray(a, float), nan=0.0)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(a)


def _thr_value(thrs):
    """'Threshold' column value: the number for a single threshold (as before), '1+5' for a joint set."""
    return float(thrs[0]) if len(thrs) == 1 else set_tag(thrs)


def _context_scores(tbl, labels, thrs, kind="variable"):
    """dRMSE (n,) and dFSS (n, n_thr) of the ERA5 variables (kind="variable") or of the
    physical categories (kind="block") in one PFI table (seed-aggregated table of a
    context, or the table of a single seed)."""
    sub = tbl[(tbl["Kind"] == kind) & (tbl["Feature"] != "IMERG")].set_index("Feature")
    missing = [l for l in labels if l not in sub.index]
    if missing:
        raise RuntimeError(f"PFI rows missing for {missing}")
    r = sub.loc[labels, "Mean_dRMSE"].to_numpy(float)
    f = np.column_stack([sub.loc[labels, f"Mean_dFSS_w{PRIMARY_WINDOW}_t{t:g}"].to_numpy(float) for t in thrs])
    return np.nan_to_num(r), np.nan_to_num(f)


def _combined(r, f):
    """COMBINED_W_RMSE x min-max(dRMSE) + the remaining weight split equally over the
    min-max(dFSS) of each threshold (single threshold: 0.5 / 0.5)."""
    wf = (1.0 - COMBINED_W_RMSE) / f.shape[1]
    return COMBINED_W_RMSE * _norm01(r) + sum(wf * _norm01(f[:, j]) for j in range(f.shape[1]))


def compute_rankings(agg_ctx, labels, thrs, kind="variable"):
    """RMSE-only, FSS-only and Combined rankings for a threshold set (combined score
    normalised within each context, see _combined), averaged over the 4 contexts.
    For a set of several thresholds Mean_dFSS is the mean over the thresholds, and
    the per-threshold values are given in Mean_dFSS_t<thr> / Std_dFSS_t<thr>.
    kind="block" ranks the physical categories instead of the variables."""
    R, Fs, C = [], [], []
    for key in agg_ctx:
        r, f = _context_scores(agg_ctx[key], labels, thrs, kind)
        R.append(r); Fs.append(f); C.append(_combined(r, f))
    R, C = np.array(R).T, np.array(C).T                                         # (n_var, n_ctx)
    Fs = np.stack(Fs, 1)                                                        # (n_var, n_ctx, n_thr)
    Fm = Fs.mean(2)                                                             # (n_var, n_ctx)
    sd = (lambda m: m.std(1, ddof=1)) if R.shape[1] > 1 else (lambda m: np.zeros(m.shape[0]))
    cols = {"Variable": labels, "Threshold": _thr_value(thrs),
            "Mean_dRMSE": R.mean(1), "Std_dRMSE": sd(R),
            "Mean_dFSS": Fm.mean(1), "Std_dFSS": sd(Fm)}
    if len(thrs) > 1:
        for j, t in enumerate(thrs):
            cols[f"Mean_dFSS_t{t:g}"] = Fs[:, :, j].mean(1); cols[f"Std_dFSS_t{t:g}"] = sd(Fs[:, :, j])
    cols.update({"Mean_combined": C.mean(1), "Std_combined": sd(C)})
    df = pd.DataFrame(cols)
    return {"rmse_only": df.sort_values("Mean_dRMSE", ascending=False).reset_index(drop=True),
            "fss_only": df.sort_values("Mean_dFSS", ascending=False).reset_index(drop=True),
            "combined": df.sort_values("Mean_combined", ascending=False).reset_index(drop=True)}


def compute_stability(pfi_seed, labels, thrs):
    """Selection frequency: in how many of the seed x context rankings (each seed's
    All-ERA5 model in each location-regime context, ranked by the combined score)
    the variable is in the Top-K (Meinshausen & Buhlmann 2010)."""
    cnt = np.zeros(len(labels), dtype=int); m = 0
    for key in pfi_seed:
        for tbl in pfi_seed[key]:
            sc = _combined(*_context_scores(tbl, labels, thrs))
            cnt[np.argsort(-sc, kind="stable")[:TOP_K]] += 1
            m += 1
    return pd.DataFrame({"Variable": labels, "Threshold": _thr_value(thrs), "Times_in_TopK": cnt,
                         "Rankings_total": m, "Selection_frequency": cnt / max(m, 1),
                         "Stability": [f"{c}/{m}" for c in cnt]}
                        ).sort_values(["Times_in_TopK", "Variable"], ascending=[False, True]).reset_index(drop=True)


def kendall_w(scores):
    """Kendall's coefficient of concordance for scores (n_items, m_raters); a higher
    score is a better rank.  Tie-corrected.  Returns W, chi2, df, p (p is NaN
    without scipy)."""
    n, m = scores.shape
    ranks = np.column_stack([pd.Series(-scores[:, j]).rank(method="average").to_numpy() for j in range(m)])
    s = float(((ranks.sum(1) - m * (n + 1) / 2.0) ** 2).sum())
    ties = sum(float((c ** 3 - c).sum()) for c in (np.unique(ranks[:, j], return_counts=True)[1] for j in range(m)))
    den = m * m * (n ** 3 - n) - m * ties
    if n < 2 or m < 2 or den <= 0:
        return np.nan, np.nan, n - 1, np.nan
    w = 12.0 * s / den
    chi2, dof = m * (n - 1) * w, n - 1
    try:
        from scipy.stats import chi2 as _chi2
        p = float(_chi2.sf(chi2, dof))
    except ImportError:
        p = np.nan
    return w, chi2, dof, p


def compute_kendall(agg_ctx, pfi_seed, labels, thrs, kind="variable"):
    """Agreement of the combined-score rankings (i) between the 4 contexts (seed
    means) and (ii) between all seed x context rankings, for the ERA5 variables
    (kind="variable") or the physical categories (kind="block")."""
    rows = []
    for raters, tables in (("contexts (seed mean)", list(agg_ctx.values())),
                           ("seed x context", [t for k in pfi_seed for t in pfi_seed[k]])):
        S = np.column_stack([_combined(*_context_scores(t, labels, thrs, kind)) for t in tables])
        w, chi2, dof, p = kendall_w(S)
        rows.append({"Items": "variables" if kind == "variable" else "categories",
                     "Thresholds": set_tag(thrs), "Raters": raters, "m_rankings": S.shape[1],
                     "n_items": S.shape[0], "Kendall_W": w, "Chi2": chi2, "df": dof, "p_value": p})
    return rows


def compute_category_ranking(agg_ctx, pfi_seed, cats, thrs):
    """Physical categories ranked with the same combined score as the variables
    (min-max over the categories).  Order: context-averaged combined score.
    Stability over the seed x context rankings: mean rank (1 = most important,
    ties averaged), its standard deviation, and the number of rankings in which
    the category is ranked first (a Top-K count is meaningless for 4 categories)."""
    rk = compute_rankings(agg_ctx, cats, thrs, kind="block")["combined"]
    ranks, first = [], []
    for key in pfi_seed:
        for tbl in pfi_seed[key]:
            sc = pd.Series(-_combined(*_context_scores(tbl, cats, thrs, kind="block")))
            ranks.append(sc.rank(method="average").to_numpy()); first.append(sc.rank(method="min").to_numpy() == 1)
    R, Fst, m = np.array(ranks), np.array(first), len(ranks)                    # (m, n_cat)
    st = pd.DataFrame({"Variable": cats, "Mean_rank": R.mean(0),
                       "Std_rank": R.std(0, ddof=1) if m > 1 else np.zeros(len(cats)),
                       "Times_ranked_first": Fst.sum(0), "Rankings_total": m,
                       "Ranked_first": [f"{c}/{m}" for c in Fst.sum(0)]})
    out = rk.merge(st, on="Variable").rename(columns={"Variable": "Category"})
    out.insert(1, "Category_name", [CAT_FORMAL.get(c, c) for c in out["Category"]])
    return out.sort_values("Mean_combined", ascending=False).reset_index(drop=True)


def select_top_k(rank_combined, stability):
    """One Top-K list for all contexts: variables ordered by the number of seed x
    context rankings in which they are in the Top-K, ties broken by the
    context-averaged combined score."""
    m = rank_combined.merge(stability[["Variable", "Times_in_TopK", "Rankings_total", "Selection_frequency"]],
                            on="Variable")
    m = m.sort_values(["Times_in_TopK", "Mean_combined"], ascending=[False, False]).reset_index(drop=True)
    return m["Variable"].tolist()[:TOP_K], m


# ─────────────────────────────────────────────────────────────────────────────
# FIGURES  (IEEE Transactions graphics guidelines)
# ─────────────────────────────────────────────────────────────────────────────
COL_W, PAGE_W, MAX_H = 3.5, 7.16, 8.5
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
         "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7"}
MODEL_STYLE = {   # colour + line style + marker -> distinguishable in grayscale print
    "IMERG_only":          dict(color=OKABE["black"], ls="-",  marker="o", label="IMERG only"),
    "AllVars_WITH_FUTURE": dict(color=OKABE["blue"],  ls="-",  marker="^", label="All ERA5, with future"),
    "AllVars_NO_FUTURE":   dict(color=OKABE["blue"],  ls="--", marker="v", label="All ERA5, without future"),
    "Top5_WITH_FUTURE":    dict(color=OKABE["red"],   ls="-",  marker="s", label="Top-5 ERA5, with future"),
    "Top5_NO_FUTURE":      dict(color=OKABE["red"],   ls="--", marker="D", label="Top-5 ERA5, without future"),
}
REGIME_STYLE = {"WITH_FUTURE": dict(color=OKABE["blue"], marker="o"),
                "NO_FUTURE":   dict(color=OKABE["red"],  marker="s")}
THR_STYLE = {1.0: dict(color=OKABE["sky"], marker="o"), 5.0: dict(color=OKABE["orange"], marker="s"),
             10.0: dict(color=OKABE["purple"], marker="^")}
LETTERS = "abcdefghijklmnopqrstuvwxyz"
RATE = "mm h$^{-1}$"


def setup_style():
    rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L",
                       "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.visible": False,
        "ytick.minor.visible": False, "legend.frameon": False, "axes.grid": True,
        "grid.linewidth": 0.3, "grid.color": "0.85", "grid.linestyle": "-",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 100,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.constrained_layout.use": False,
    })


def sublabel(ax, i, text="", offset=None):
    """IEEE: subfigure label '(a)' centred BELOW the panel, 8 pt Times."""
    if offset is None:
        offset = 24 if ax.get_xlabel() else 12
    ax.annotate(f"({LETTERS[i]})" + (f" {text}" if text else ""), xy=(0.5, 0), xycoords="axes fraction",
                xytext=(0, -offset), textcoords="offset points", ha="center", va="top",
                fontsize=8, annotation_clip=False)


def save_fig(fig, stem, caption, main=False):
    """main=True -> plots/main (paper figures); otherwise plots/supplementary."""
    pdir, cdir = (DIRS["plots_main"], DIRS["captions_main"]) if main else (DIRS["plots_supp"], DIRS["captions_supp"])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(pdir, f"{stem}.{ext}"), dpi=600)
    plt.close(fig)
    with open(os.path.join(cdir, f"{stem}.txt"), "w") as f:
        f.write(caption.strip() + "\n")
    gc.collect()


def km_label(w, km):
    return f"{km:.0f} km ({w} px)"


def _lead_axis(ax):
    ax.set_xticks(range(60, 361, 60)); ax.set_xlim(15, 375)
    ax.set_xlabel("Lead time (min)")


USEFUL_KW = dict(color="0.62", ls="-", lw=0.8)


def _legend_below(fig, keys, ncol=3, y=0.0, useful=False):
    handles = [Line2D([0], [0], color=MODEL_STYLE[k]["color"], ls=MODEL_STYLE[k]["ls"],
                      marker=MODEL_STYLE[k]["marker"], ms=3.5, lw=1.1, label=MODEL_STYLE[k]["label"]) for k in keys]
    if useful:
        handles.append(Line2D([0], [0], **USEFUL_KW, label="Useful FSS (0.5 + f$_0$/2)"))
    fig.legend(handles=handles, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y), frameon=False,
               handlelength=2.6, columnspacing=1.4)


def _legend_space(h, n_items, ncol):
    """(rect bottom, legend anchor y) as fractions of a figure of height h (in) for a
    legend of n_items in ncol columns below the panels.  0.30 in for a two-row
    legend, as in the page-width figures; 0.16 in per additional row."""
    pad = 0.30 + 0.16 * (math.ceil(n_items / ncol) - 2)
    return pad / h, (pad - 0.03) / h


def _fig_width(n_cols):
    """Page width for several panel columns, single-column width for one."""
    return PAGE_W if n_cols > 1 else COL_W


def plot_learning_curves(hists):
    """hists[loc][model_key] = list of DataFrames (one per seed)."""
    locs = list(hists)
    fig, axes = plt.subplots(len(locs), 2, figsize=(PAGE_W, 2.15 * len(locs) + 0.5), squeeze=False)
    i = 0
    for r, loc in enumerate(locs):
        for c, (col, ylab) in enumerate([("train_loss", "Training loss (normalised MSE)"),
                                         ("val_RMSE", f"Validation RMSE ({RATE})")]):
            ax = axes[r, c]
            for k in MODEL_KEYS:
                runs = [h for h in hists[loc].get(k, []) if h is not None and len(h)]
                if not runs:
                    continue
                L = min(len(h) for h in runs)
                M = np.array([h[col].to_numpy()[:L] for h in runs]); ep = runs[0]["epoch"].to_numpy()[:L]
                st = MODEL_STYLE[k]
                ax.plot(ep, M.mean(0), color=st["color"], ls=st["ls"], marker=st["marker"], markevery=2)
                if len(runs) > 1:
                    ax.fill_between(ep, M.min(0), M.max(0), color=st["color"], alpha=0.15, lw=0)
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylab)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
            sublabel(ax, i, LOC_LABELS[loc]); i += 1
    fig.tight_layout(h_pad=2.6, rect=(0, 0.06, 1, 1))
    _legend_below(fig, MODEL_KEYS, ncol=3, y=0.055)
    save_fig(fig, "S01_learning_curves",
             "Training loss and validation RMSE versus epoch. Lines: mean over training seeds; "
             "shading: range over seeds.")


def axis_scale(values, unit=""):
    """IEEE style: write a power of ten into the axis label, e.g. 'Decrease in FSS (10^-4)',
    instead of tiny tick labels or an offset multiplier.  Returns (factor, label suffix)."""
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    m = float(np.abs(v).max()) if v.size else 0.0
    if m == 0.0 or m >= 0.1:
        return 1.0, (f" ({unit})" if unit else "")
    e = int(np.floor(np.log10(m)))
    return 10.0 ** (-e), (f" (10$^{{{e}}}$ {unit})" if unit else f" (10$^{{{e}}}$)")


def _lollipop(ax, names, vals_by_regime, errs_by_regime, xlabel, unit=""):
    f, suffix = axis_scale(np.concatenate([np.abs(np.asarray(v, float)) + np.abs(np.asarray(e, float))
                                           for v, e in zip(vals_by_regime.values(), errs_by_regime.values())]), unit)
    vals_by_regime = {k: np.asarray(v, float) * f for k, v in vals_by_regime.items()}
    errs_by_regime = {k: np.asarray(v, float) * f for k, v in errs_by_regime.items()}
    xlabel = xlabel + suffix
    y = np.arange(len(names))
    regs = list(vals_by_regime)
    for ri, reg in enumerate(regs):
        off = (ri - 0.5 * (len(regs) - 1)) * 0.28
        v = np.asarray(vals_by_regime[reg], float); e = np.asarray(errs_by_regime[reg], float)
        st = REGIME_STYLE[reg]
        ax.hlines(y + off, 0, v, color=st["color"], lw=0.9)
        ax.errorbar(v, y + off, xerr=e, fmt="none", ecolor="0.3", elinewidth=0.6, capsize=1.5)
        ax.plot(v, y + off, ls="none", marker=st["marker"], color=st["color"], ms=3.2,
                label=REGIME_LONG[reg])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlabel(xlabel); ax.grid(axis="y", visible=False)


def plot_pfi_lollipop(agg, loc, thr, kind, wkm):
    """agg[(loc, regime)] -> seed-aggregated PFI table."""
    keys = [(loc, r) for r in REGIMES if (loc, r) in agg]
    base = agg[keys[0]]
    rows = base[(base["Kind"] == kind) & (base["Feature"] != ("IMERG" if kind == "variable" else "__"))]
    order = rows.sort_values("Mean_dRMSE")["Feature"].tolist()
    if not order:
        return
    names = [CAT_FORMAL.get(n, n) if kind == "block" else n for n in order]
    fcol = f"Mean_dFSS_w{PRIMARY_WINDOW}_t{thr:g}"
    h = min(MAX_H, max(2.2, 1.25 + 0.15 * len(order)))     # room for labels + legend below
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, h), sharey=True)
    for pi, (col, scol, xl, unit) in enumerate([
            ("Mean_dRMSE", "SeedStd_dRMSE", "Increase in RMSE when permuted", RATE),
            (fcol, "SeedStd_" + fcol[5:], "Decrease in FSS when permuted", "")]):
        vals, errs = {}, {}
        for k in keys:
            d = agg[k].set_index("Feature").reindex(order)
            vals[k[1]] = d[col].to_numpy(float); errs[k[1]] = d[scol].fillna(0).to_numpy(float)
        _lollipop(axes[pi], names, vals, errs, xl, unit)
        txt = "RMSE" if pi == 0 else f"FSS, {thr:g} {RATE}, {wkm[PRIMARY_WINDOW]:.0f} km"
        sublabel(axes[pi], pi, txt)
    axes[1].tick_params(labelleft=False)
    leg_h = 0.32 / h
    fig.tight_layout(w_pad=1.0, rect=(0, leg_h, 1, 1))
    handles = [Line2D([0], [0], color=REGIME_STYLE[r]["color"], marker=REGIME_STYLE[r]["marker"], ls="-",
                      ms=3.5, lw=0.9, label=REGIME_LONG[r]) for r in REGIMES]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, leg_h * 0.95), frameon=False)
    stem = f"S02_pfi_{'variables' if kind == 'variable' else 'categories'}_{loc}_thr{thr:g}"
    save_fig(fig, stem,
             f"{'Individual' if kind == 'variable' else 'Category (block)'} permutation importance on the "
             f"validation split, {LOC_LABELS[loc]}. (a) Increase in RMSE; (b) decrease in FSS at "
             f"{thr:g} mm/h within a {PRIMARY_WINDOW}-pixel (~{wkm[PRIMARY_WINDOW]:.0f} km) neighbourhood. "
             f"Points: mean over {len(SEEDS)} training seeds; bars: across-seed standard deviation.")


def plot_pfi_heatmap(agg, loc, regime, kind):
    d = agg[(loc, regime)]
    d = d[d["Kind"] == kind]
    era = d[d["Feature"] != "IMERG"].sort_values("Mean_dRMSE", ascending=False)
    imerg = d[d["Feature"] == "IMERG"]
    rows = pd.concat([era, imerg])
    if not len(rows):
        return
    M = rows[[f"dRMSE_{l}" for l in LEADS]].to_numpy(float)
    names = [CAT_FORMAL.get(n, n) if kind == "block" else n for n in rows["Feature"]]
    Me = M[:len(era)] if len(era) else M                 # colour scale from ERA5 rows; IMERG row may saturate
    fct, suffix = axis_scale(Me, RATE); M = M * fct
    vmax = max(np.nanmax(np.abs(Me * fct)), 1e-12)
    h = min(MAX_H, max(1.8, 0.9 + 0.15 * len(names)))
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.75, h))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(OUT_FRAMES)); ax.set_xticklabels([str(m) for m in LEAD_MIN])
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("Lead time (min)"); ax.grid(False)
    if len(imerg):
        ax.axhline(len(era) - 0.5, color="black", lw=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Increase in RMSE\nwhen permuted" + suffix)
    fig.tight_layout()
    save_fig(fig, f"S03_pfi_leadtime_{'variables' if kind == 'variable' else 'categories'}_{loc}_{regime}",
             f"Permutation importance (increase in RMSE) versus lead time, {LOC_LABELS[loc]}, "
             f"{REGIME_LONG[regime]}; mean over training seeds, validation split. The colour scale is set by "
             f"the ERA5 rows; the IMERG row (below the line) can exceed it and is then shown saturated.")


JOINT_STYLE = dict(color=OKABE["black"], marker="D")      # panel of a joint threshold set (1+5)


def plot_rankings(rankings, thresholds, joint=None):
    """One figure per ranking type for a group of thresholds (one panel each);
    `joint` (e.g. (1, 5)) adds the joint combined ranking as an extra panel of
    the combined figure."""
    for rtype, col, xl, unit in [("combined", "Mean_combined", "Combined importance score", ""),
                                 ("rmse_only", "Mean_dRMSE", "Increase in RMSE", RATE),
                                 ("fss_only", "Mean_dFSS", "Decrease in FSS", "")]:
        sets = [(t,) for t in thresholds] + ([tuple(joint)] if joint and rtype == "combined" else [])
        n = len(rankings[sets[0]][rtype])
        h = min(MAX_H, max(2.0, 0.9 + 0.15 * n))
        fig, axes = plt.subplots(1, len(sets), figsize=(_fig_width(len(sets)), h))
        axes = np.atleast_1d(axes)
        for i, ts in enumerate(sets):
            d = rankings[ts][rtype].iloc[::-1].reset_index(drop=True)
            y = np.arange(len(d))
            st = THR_STYLE.get(ts[0], dict(color="0.3", marker="o")) if len(ts) == 1 else JOINT_STYLE
            v = d[col].to_numpy(float); e = d[col.replace("Mean_", "Std_")].to_numpy(float)
            fct, suffix = axis_scale(np.abs(v) + np.abs(e), unit) if rtype != "combined" else (1.0, "")
            ax = axes[i]
            ax.hlines(y, 0, v * fct, color=st["color"], lw=0.9)
            ax.errorbar(v * fct, y, xerr=e * fct, fmt="none", ecolor="0.3", elinewidth=0.6, capsize=1.5)
            ax.plot(v * fct, y, ls="none", marker=st["marker"], color=st["color"], ms=3.2)
            ax.axvline(0, color="black", lw=0.6)
            ax.set_yticks(y); ax.set_yticklabels(d["Variable"]); ax.grid(axis="y", visible=False)
            ax.set_xlabel(xl + suffix)
            sublabel(ax, i, f"{' + '.join(f'{t:g}' for t in ts)} {RATE}")
        fig.tight_layout(w_pad=0.8)
        joint_txt = (f" The last panel is the joint ranking used for the Top-{TOP_K} selection: combined = "
                     f"{combined_formula(sets[-1])}." if len(sets[-1]) > 1 else "")
        save_fig(fig, f"S04_ranking_{rtype}_{group_tag(thresholds)}",
                 f"{ {'combined': 'Combined', 'rmse_only': 'RMSE-only', 'fss_only': 'FSS-only'}[rtype]} "
                 f"importance ranking of ERA5 variables at {'the FSS threshold of' if len(thresholds) == 1 else 'FSS thresholds of'} "
                 f"{thr_text(thresholds)} mm/h (neighbourhood "
                 f"{PRIMARY_WINDOW} pixels), averaged over the four location-regime contexts; bars: standard "
                 f"deviation across contexts. Combined = {combined_formula(thresholds[:1])}, normalised within "
                 f"each context.{joint_txt}")


def plot_stability(stab, kendall, thresholds, joint=None):
    """Selection frequency (Top-K count over the seed x context rankings) for a
    group of thresholds; `joint` adds the joint set (1+5) used for the selection."""
    sets = [(t,) for t in thresholds] + ([tuple(joint)] if joint else [])
    n = len(stab[sets[0]])
    h = min(MAX_H, max(2.0, 0.9 + 0.15 * n))
    fig, axes = plt.subplots(1, len(sets), figsize=(_fig_width(len(sets)), h))
    axes = np.atleast_1d(axes)
    for i, ts in enumerate(sets):
        d = stab[ts].sort_values(["Times_in_TopK", "Variable"], ascending=[True, False]).reset_index(drop=True)
        y = np.arange(len(d)); tot = int(d["Rankings_total"].iloc[0])
        shade = [str(0.85 - 0.6 * v / max(tot, 1)) for v in d["Times_in_TopK"]]
        ax = axes[i]
        ax.barh(y, d["Times_in_TopK"], color=shade, edgecolor="black", lw=0.4)
        ax.set_xticks(range(0, tot + 1, 2 if tot > 6 else 1)); ax.set_xlim(0, tot + 0.3)
        ax.set_yticks(y); ax.set_yticklabels(d["Variable"]); ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"Rankings in Top {TOP_K} (of {tot})")
        sublabel(ax, i, f"{' + '.join(f'{t:g}' for t in ts)} {RATE}")
    fig.tight_layout(w_pad=0.8)
    tot = int(stab[sets[0]]["Rankings_total"].iloc[0])
    kw = kendall[(kendall["Items"] == "variables") & (kendall["Raters"] == "seed x context")].set_index("Thresholds")
    w_txt = "; ".join(f"{set_tag(ts)} mm/h: W = {kw.loc[set_tag(ts), 'Kendall_W']:.2f}"
                      + (f" (p = {kw.loc[set_tag(ts), 'p_value']:.1e})" if np.isfinite(kw.loc[set_tag(ts), 'p_value']) else "")
                      for ts in sets if set_tag(ts) in kw.index)
    joint_txt = (f" Last panel: joint score used for the Top-{TOP_K} selection, combined = "
                 f"{combined_formula(sets[-1])}." if len(sets[-1]) > 1 else "")
    save_fig(fig, f"S05_selection_stability_{group_tag(thresholds)}",
             f"Selection stability: number of the {tot} rankings ({len(SEEDS)} training seeds x "
             f"{tot // max(len(SEEDS), 1)} location-regime contexts; each All-ERA5 model ranked separately by "
             f"combined importance, {combined_formula(thresholds[:1])}) in which each ERA5 variable is among the "
             f"Top {TOP_K}, for {'the FSS threshold of' if len(thresholds) == 1 else 'FSS thresholds of'} "
             f"{thr_text(thresholds)} mm/h (neighbourhood {PRIMARY_WINDOW} pixels).{joint_txt} "
             f"Agreement of the rankings (Kendall's coefficient of concordance): {w_txt}.")


def _band(ax, x, M, st, label=None, markevery=2):
    m = np.nanmean(M, 0)
    ax.plot(x, m, color=st["color"], ls=st["ls"], marker=st["marker"], markevery=markevery, label=label)
    if M.shape[0] > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            s = np.nanstd(M, 0, ddof=1)
        ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.15, lw=0)


def plot_test_continuous(lead_tbl, loc, wkm):
    d = lead_tbl[lead_tbl["Location"] == loc]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.5))
    for i, (met, yl) in enumerate([("RMSE", f"RMSE ({RATE})"), ("MAE", f"MAE ({RATE})")]):
        ax = axes[i]
        for k in MODEL_KEYS:
            M = _seed_matrix(d, k, met)
            if M is not None:
                _band(ax, LEAD_MIN, M, MODEL_STYLE[k])
        _lead_axis(ax); ax.set_ylabel(yl); sublabel(ax, i)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _legend_below(fig, MODEL_KEYS, ncol=3, y=0.11)
    save_fig(fig, f"S06_test_rmse_mae_{loc}",
             f"Held-out test error versus lead time, {LOC_LABELS[loc]}: (a) RMSE, (b) MAE. Lines: mean over "
             f"{len(SEEDS)} training seeds; shading: +/- 1 standard deviation across seeds.")


def _seed_matrix(d, k, met):
    sub = d[d["Model"] == k]
    if not len(sub) or met not in sub.columns:
        return None
    M = sub.pivot_table(index="Seed", columns="Lead_min", values=met).reindex(columns=LEAD_MIN)
    return M.to_numpy(float)


def plot_test_fss_grid(lead_tbl, loc, wkm, thresholds):
    d = lead_tbl[lead_tbl["Location"] == loc]
    nr, nc = len(thresholds), len(FSS_WINDOWS)
    h = 1.95 * nr + 0.6
    fig, axes = plt.subplots(nr, nc, figsize=(PAGE_W, h), sharex=True, sharey=True, squeeze=False)
    i = 0
    for r, t in enumerate(thresholds):
        for c, w in enumerate(FSS_WINDOWS):
            ax = axes[r, c]
            for k in MODEL_KEYS:
                M = _seed_matrix(d, k, fss_key(w, t))
                if M is not None:
                    _band(ax, LEAD_MIN, M, MODEL_STYLE[k], markevery=3)
            U = _seed_matrix(d, "IMERG_only", f"FSSuseful_t{t:g}")
            if U is not None:
                ax.plot(LEAD_MIN, np.nanmean(U, 0), **USEFUL_KW)
            ax.set_ylim(0, 1)
            _lead_axis(ax)
            if r < nr - 1:
                ax.set_xlabel("")
            if c == 0:
                ax.set_ylabel("FSS")
            sublabel(ax, i, f"{t:g} {RATE}, {wkm[w]:.0f} km", offset=24 if r == nr - 1 else 12); i += 1
    bottom, ly = _legend_space(h, len(MODEL_KEYS) + 1, 3)
    fig.tight_layout(h_pad=1.9, w_pad=0.6, rect=(0, bottom, 1, 1))
    _legend_below(fig, MODEL_KEYS, ncol=3, y=ly, useful=True)
    save_fig(fig, f"S07_test_fss_grid_{loc}_{group_tag(thresholds)}",
             f"Held-out test FSS versus lead time, {LOC_LABELS[loc]}, for "
             f"{'a threshold of' if nr == 1 else 'thresholds of'} {thr_text(thresholds)} mm/h"
             f"{'' if nr == 1 else ' (rows)'} and neighbourhoods of "
             + ", ".join(f"{w} pixels (~{wkm[w]:.0f} km)" for w in FSS_WINDOWS)
             + " (columns). Thin grey line: useful FSS = 0.5 + f0/2 (f0 = observed base rate). Lines: mean over "
               "seeds; shading: +/- 1 standard deviation.")


def plot_test_fss_vs_scale(sum_tbl, loc, wkm, thresholds):
    d = sum_tbl[sum_tbl["Location"] == loc]
    kms = [wkm[w] for w in FSS_WINDOWS]
    nc = len(thresholds); ncol_leg = 3 if nc > 1 else 2
    h = 2.45 + (0.16 * (math.ceil((len(MODEL_KEYS) + 1) / ncol_leg) - 2))     # extra legend row at column width
    fig, axes = plt.subplots(1, nc, figsize=(_fig_width(nc), h), sharey=True, squeeze=False)
    axes = axes[0]
    for i, t in enumerate(thresholds):
        ax = axes[i]
        for k in MODEL_KEYS:
            sub = d[d["Model"] == k]
            if not len(sub):
                continue
            M = np.array([[sub[sub["Seed"] == s][fss_key(w, t)].iloc[0] for w in FSS_WINDOWS]
                          for s in sorted(sub["Seed"].unique())], float)
            st = MODEL_STYLE[k]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                m = np.nanmean(M, 0)
                e = np.nanstd(M, 0, ddof=1) if M.shape[0] > 1 else np.zeros_like(m)
            ax.errorbar(kms, m, yerr=e, color=st["color"], ls=st["ls"], marker=st["marker"], capsize=1.5,
                        elinewidth=0.6)
        u = d[d["Model"] == "IMERG_only"][f"FSSuseful_t{t:g}"]
        if len(u):
            ax.axhline(float(u.mean()), **USEFUL_KW)
        ax.set_xticks(kms); ax.set_xticklabels([f"{k:.0f}" for k in kms])
        ax.set_xlabel("Neighbourhood length (km)"); ax.set_ylim(0, 1)
        if i == 0:
            ax.set_ylabel("FSS (mean over lead times)")
        sublabel(ax, i, f"{t:g} {RATE}")
    bottom, ly = _legend_space(h, len(MODEL_KEYS) + 1, ncol_leg)
    fig.tight_layout(rect=(0, bottom, 1, 1))
    _legend_below(fig, MODEL_KEYS, ncol=ncol_leg, y=ly, useful=True)
    save_fig(fig, f"S08_test_fss_vs_scale_{loc}_{group_tag(thresholds)}",
             f"Held-out test FSS (mean over 12 lead times) versus neighbourhood length, {LOC_LABELS[loc]}, "
             f"{'threshold' if nc == 1 else 'thresholds'} {thr_text(thresholds)} mm/h. "
             f"Neighbourhoods of {', '.join(str(w) for w in FSS_WINDOWS)} pixels correspond to "
             f"{', '.join(f'{wkm[w]:.0f}' for w in FSS_WINDOWS)} km. Error bars: standard deviation across seeds; "
             f"thin grey line: useful FSS.")


def plot_test_categorical(lead_tbl, loc, thresholds):
    d = lead_tbl[lead_tbl["Location"] == loc]
    mets = [("HSS", "HSS"), ("CSI", "CSI"), ("POD", "POD"), ("FAR", "FAR")]
    nc = len(thresholds); ncol_leg = 3 if nc > 1 else 2
    h = 1.7 * len(mets) + 0.6 + 0.16 * (math.ceil(len(MODEL_KEYS) / ncol_leg) - 2)
    fig, axes = plt.subplots(len(mets), nc, figsize=(_fig_width(nc), h), sharex=True, squeeze=False)
    i = 0
    for r, (m, yl) in enumerate(mets):
        for c, t in enumerate(thresholds):
            ax = axes[r, c]
            for k in MODEL_KEYS:
                M = _seed_matrix(d, k, f"{m}_t{t:g}")
                if M is not None:
                    _band(ax, LEAD_MIN, M, MODEL_STYLE[k], markevery=3)
            _lead_axis(ax)
            if r < len(mets) - 1:
                ax.set_xlabel("")
            ax.set_ylabel({"HSS": "Heidke skill score", "CSI": "Critical success index",
                           "POD": "Probability of detection", "FAR": "False alarm ratio"}[m] if c == 0 else "")
            sublabel(ax, i, f"{m}, {t:g} {RATE}", offset=24 if r == len(mets) - 1 else 12); i += 1
    bottom, ly = _legend_space(h, len(MODEL_KEYS), ncol_leg)
    fig.tight_layout(h_pad=1.9, w_pad=0.8, rect=(0, bottom, 1, 1))
    _legend_below(fig, MODEL_KEYS, ncol=ncol_leg, y=ly)
    save_fig(fig, f"S09_test_categorical_{loc}_{group_tag(thresholds)}",
             f"Held-out test categorical scores at the grid scale versus lead time, {LOC_LABELS[loc]}, "
             f"{'threshold' if nc == 1 else 'thresholds'} {thr_text(thresholds)} mm/h. "
             f"Undefined values (no forecast or observed events) are omitted.")


# ─────────────────────────────────────────────────────────────────────────────
# PAPER FIGURE MADE HERE (main folder) - the remaining paper figures and all
# tables are made by Part 2.  Main set for a 10-page article (text included):
#   Fig. 1  study domains + rain climatology                 (Part 2)
#   Fig. 2  network architecture                             (draw by hand)
#   Fig. 3  ERA5 variable AND category importance            (this script)
#   Fig. 4  test RMSE / FSS vs lead time, with persistence    (Part 2)
#   Fig. 5  test FSS vs neighbourhood length (km)             (Part 2)
#   Fig. 6  significance of all strategy comparisons         (Part 2)
#   Table I data, Table II test scores, Table III significance (Part 2)
# Every other figure is written to plots/supplementary.
# ─────────────────────────────────────────────────────────────────────────────
CTX_MARK = {"WITH_FUTURE": "filled", "NO_FUTURE": "open"}
LOC_STYLE_LIST = [dict(color=OKABE["blue"], marker="o"), dict(color=OKABE["red"], marker="s")]
CAT_STYLE = {"Category-1": dict(color=OKABE["blue"], ls="-", marker="o"),
             "Category-2": dict(color=OKABE["orange"], ls="--", marker="s"),
             "Category-3": dict(color=OKABE["red"], ls="-.", marker="^"),
             "Category-4": dict(color=OKABE["green"], ls=":", marker="D")}


def _ctx_dots(ax, agg, kind, order, col, unit, xlabel):
    """One row per feature, one marker per location-regime context (seed mean +/- seed std)."""
    ctx = list(agg); locs = list(dict.fromkeys(k[0] for k in ctx)); y = np.arange(len(order))
    V = {k: agg[k][agg[k]["Kind"] == kind].set_index("Feature").reindex(order) for k in ctx}
    scol = "SeedStd_" + col[5:]
    allv = np.concatenate([np.abs(V[k][col].to_numpy(float)) + np.abs(V[k][scol].fillna(0).to_numpy(float))
                           for k in ctx])
    f, suffix = axis_scale(allv, unit)
    for j, k in enumerate(ctx):
        st = LOC_STYLE_LIST[locs.index(k[0]) % 2]
        off = (j - (len(ctx) - 1) / 2) * 0.17
        v = V[k][col].to_numpy(float) * f; e = V[k][scol].fillna(0).to_numpy(float) * f
        ax.errorbar(v, y + off, xerr=e, fmt="none", ecolor=st["color"], elinewidth=0.5, capsize=1.2, alpha=0.8)
        ax.plot(v, y + off, ls="none", marker=st["marker"], ms=3.2, color=st["color"],
                mfc=st["color"] if CTX_MARK[k[1]] == "filled" else "white", mec=st["color"], mew=0.7)
    ax.axvline(0, color="black", lw=0.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel + suffix); ax.set_ylim(-0.7, len(order) - 0.3); ax.set_yticks(y)


def fig03_importance(agg, rankings, stab, top5, wkm_any, thresholds, main=True, cat_rank=None):
    """Fig. 3 for a group of thresholds.  Columns: RMSE importance, then FSS
    importance at each threshold; rows: individual ERA5 variables, physical
    categories.  main=True: the paper figure (1 and 5 mm/h); otherwise the
    supplementary twin for a separately plotted threshold (10 mm/h).
    cat_rank[ts]: category ranking of the same threshold set (row order + mean rank)."""
    ts = tuple(thresholds)
    order = rankings[ts]["combined"]["Variable"].tolist()[::-1]                # most important at top
    ctx = list(agg)
    crk = cat_rank.get(ts) if cat_rank else None
    if crk is not None:
        cats = crk["Category"].tolist()[::-1]                                  # most important at top
        mrank = crk.set_index("Category")["Mean_rank"]
        ncat_rk = int(crk["Rankings_total"].iloc[0])
    else:
        cats = [c for c in ERA5_CATEGORIES if any(((agg[k]["Kind"] == "block") & (agg[k]["Feature"] == c)).any()
                                                  for k in ctx)][::-1]
    cnt = stab[ts].set_index("Variable")["Times_in_TopK"]
    ntot = int(stab[ts]["Rankings_total"].iloc[0])
    fcols = [f"Mean_dFSS_w{PRIMARY_WINDOW}_t{t:g}" for t in thresholds]
    ncol = 1 + len(fcols)
    nv, nc = len(order), max(len(cats), 1)
    h = min(MAX_H, 1.9 + 0.16 * (nv + nc))
    fig, axes = plt.subplots(2, ncol, figsize=(PAGE_W, h), gridspec_kw=dict(height_ratios=[nv + 0.6, nc + 0.6]))
    brk, off = ("\n", 35) if ncol > 2 else (" ", None)          # narrower panels: two-line axis labels
    for r, (kind, rows) in enumerate([("variable", order), ("block", cats)]):
        if not rows:
            for c in range(ncol):
                axes[r, c].set_visible(False)
            continue
        what = "variables" if kind == "variable" else "categories"
        _ctx_dots(axes[r, 0], agg, kind, rows, "Mean_dRMSE", RATE, f"Increase in RMSE{brk}when permuted")
        sublabel(axes[r, 0], ncol * r, f"RMSE, {what}", offset=off)
        for c, (t, fcol) in enumerate(zip(thresholds, fcols), start=1):
            _ctx_dots(axes[r, c], agg, kind, rows, fcol, "", f"Decrease in FSS{brk}when permuted")
            axes[r, c].tick_params(labelleft=False)
            sublabel(axes[r, c], ncol * r + c, f"FSS, {t:g} {RATE}, {what}", offset=off)
        if kind == "variable":
            axes[r, 0].set_yticklabels([f"{v} ({int(cnt.get(v, 0))}/{ntot})" for v in rows])
            for tl, v in zip(axes[r, 0].get_yticklabels(), rows):
                if v in top5:
                    tl.set_fontweight("bold")
        else:
            axes[r, 0].set_yticklabels([f"{CAT_FORMAL[c]} ({mrank[c]:.1f})" if crk is not None else CAT_FORMAL[c]
                                        for c in rows])
    leg_h = 0.36 / h
    fig.tight_layout(w_pad=1.0, h_pad=2.2, rect=(0, leg_h, 1, 1))
    locs = list(dict.fromkeys(k[0] for k in ctx)); handles = []
    for k in ctx:
        st = LOC_STYLE_LIST[locs.index(k[0]) % 2]
        handles.append(Line2D([0], [0], ls="none", marker=st["marker"], color=st["color"], mec=st["color"],
                              mfc=st["color"] if CTX_MARK[k[1]] == "filled" else "white",
                              label=f"{LOC_LABELS[k[0]]}, {REGIME_LONG[k[1]].replace('ERA5 ', '')}"))
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, leg_h * 0.98), frameon=False)
    top_l = ", ".join(f"({LETTERS[c]})" for c in range(ncol))
    bot_l = ", ".join(f"({LETTERS[ncol + c]})" for c in range(ncol))
    sel_txt = (f"bold: selected Top-{TOP_K}" if main else
               f"bold: Top-{TOP_K} selected with {thr_text(PRIMARY_THRS)} mm/h (Fig. 3)")
    save_fig(fig, "Fig3_variable_and_category_importance" if main else
             f"S11_variable_and_category_importance_{group_tag(thresholds)}",
             "Permutation importance on the validation split for the All-ERA5 models in every location-regime "
             "context (filled: ERA5 with future; open: without future): increase in RMSE and decrease in FSS at "
             f"{thr_text(thresholds)} mm/h within a {PRIMARY_WINDOW}-pixel (~{wkm_any[PRIMARY_WINDOW]:.0f} km) "
             f"neighbourhood. {top_l} Individual ERA5 variables, ordered by the combined ranking "
             f"({combined_formula(thresholds)}, averaged over the contexts); the number in brackets is the number "
             f"of the {ntot} rankings ({len(SEEDS)} training seeds x {len(ctx)} location-regime contexts) in which the variable "
             f"is in the Top {TOP_K}; {sel_txt}. {bot_l} Physical "
             "categories (all variables of a category permuted jointly)"
             + (f", ordered by the same combined score computed over the categories; the number in brackets is "
                f"the mean rank over the {ncat_rk} rankings (1 = most important)" if crk is not None else "")
             + ". Points: mean over "
             f"{len(SEEDS)} training seeds; bars: across-seed standard deviation.", main=main)


def fig04_category_leadtime(agg):
    ctx = list(agg)
    locs = list(dict.fromkeys(k[0] for k in ctx))
    cats = [c for c in ERA5_CATEGORIES if any(((agg[k]["Kind"] == "block") & (agg[k]["Feature"] == c)).any() for k in ctx)]
    vals = {k: {c: agg[k].set_index("Feature").loc[c, [f"dRMSE_{l}" for l in LEADS]].to_numpy(float)
                for c in cats if c in agg[k]["Feature"].values} for k in ctx}
    f, suffix = axis_scale(np.concatenate([np.abs(v) for d in vals.values() for v in d.values()]), RATE)
    fig, axes = plt.subplots(len(locs), len(REGIMES), figsize=(PAGE_W, 2.0 * len(locs) + 0.55),
                             sharex=True, sharey=True, squeeze=False)
    i = 0
    for r, loc in enumerate(locs):
        for c_, reg in enumerate(REGIMES):
            ax = axes[r, c_]
            for cat in cats:
                if cat in vals.get((loc, reg), {}):
                    st = CAT_STYLE[cat]
                    ax.plot(LEAD_MIN, vals[(loc, reg)][cat] * f, color=st["color"], ls=st["ls"],
                            marker=st["marker"], markevery=2)
            ax.axhline(0, color="black", lw=0.6)
            _lead_axis(ax)
            if r < len(locs) - 1:
                ax.set_xlabel("")
            ax.set_ylabel(("Increase in RMSE" + suffix) if c_ == 0 else "")
            sublabel(ax, i, f"{LOC_LABELS[loc]}, {REGIME_LONG[reg]}", offset=24 if r == len(locs) - 1 else 12)
            i += 1
    fig.tight_layout(h_pad=1.9, rect=(0, 0.07, 1, 1))
    fig.legend(handles=[Line2D([0], [0], **CAT_STYLE[c], label=f"{CAT_FORMAL[c]} ({c})") for c in cats],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.065), frameon=False, handlelength=2.6)
    save_fig(fig, "S10_category_importance_leadtime",
             "Block permutation importance of the physical ERA5 categories (all variables of a category permuted "
             "jointly) versus lead time, validation split, mean over training seeds.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-plots", action="store_true")
    args, _ = ap.parse_known_args()
    setup_dirs(); setup_style()
    fprint("=" * 74)
    fprint(f"  NOWCASTING PIPELINE {VERSION} - PART 1 (comparison)   device={DEVICE}  AMP={HAS_AMP}")
    fprint(f"  seeds={SEEDS}  thresholds={THRESHOLDS} mm/h  FSS windows={FSS_WINDOWS} px  epochs={EPOCHS}")
    fprint("=" * 74)

    # ── variables, metadata ─────────────────────────────────────────────────
    loc_vars, norm, wkm, data_h = {}, {}, {}, {}
    for loc, root in LOCATION_ROOTS.items():
        evs = discover_era5_vars(root)
        loc_vars[loc] = {e.label: e for e in evs}
        norm[loc] = norm_stats(root)
        wkm[loc] = window_km(root)
        data_h[loc] = grid_hw(root)
        px, dy, dx = pixel_size_km(root)
        for sp in SPLITS:
            pos, _, ntot = valid_samples(root, sp)
            fprint(f"  [{loc}] {sp:5s}: {len(pos)} valid of {ntot} samples")
        fprint(f"  [{loc}] pixel {dy:.2f} km (N-S) x {dx:.2f} km (E-W) -> area-equivalent {px:.2f} km; "
               "FSS neighbourhoods: " + ", ".join(km_label(w, wkm[loc][w]) for w in FSS_WINDOWS))
    common = sorted(set.intersection(*[set(v) for v in loc_vars.values()]))
    for loc, v in loc_vars.items():
        extra = sorted(set(v) - set(common))
        if extra:
            fprint(f"  WARNING [{loc}] variables not available in every location are excluded: {extra}")
    if len(common) < TOP_K:
        raise RuntimeError(f"only {len(common)} common ERA5 variables (< Top-{TOP_K})")
    if len(common) == TOP_K:
        fprint(f"  WARNING: only {len(common)} ERA5 variables = TOP_K: every variable is in the Top-{TOP_K} of "
               "every ranking, so the selection-stability count carries no information")
    era5_all = {loc: [loc_vars[loc][l] for l in common] for loc in LOCATION_ROOTS}
    fprint(f"  {len(common)} ERA5 variables used everywhere: {common}")

    def datasets(loc, regime, evs):
        root = LOCATION_ROOTS[loc]
        return (NowcastDataset(root, "train", evs, regime), NowcastDataset(root, "val", evs, regime))

    hists = {loc: {k: [] for k in MODEL_KEYS} for loc in LOCATION_ROOTS}

    def _hist(name):
        p = os.path.join(DIRS["logs"], f"{name}_history.csv")
        return pd.read_csv(p) if os.path.exists(p) else None

    # ── PHASE 1: IMERG-only (once per location) and All-ERA5 models ─────────
    fprint("\n" + "-" * 74 + "\n  PHASE 1: IMERG-only and All-ERA5 models (TRAIN, model selection on VAL)\n" + "-" * 74)
    for loc in LOCATION_ROOTS:
        mu, sigma = norm[loc]
        tr, va = datasets(loc, "WITH_FUTURE", [])        # ERA5 regime irrelevant without ERA5
        for s in SEEDS:
            name = run_name(loc, None, "IMERG_only", s)
            train_run(name, 0, tr, va, mu, sigma, s, [])
            hists[loc]["IMERG_only"].append(_hist(name))
        del tr, va
        for regime in REGIMES:
            tr, va = datasets(loc, regime, era5_all[loc])
            for s in SEEDS:
                name = run_name(loc, regime, "AllVars", s)
                train_run(name, len(common), tr, va, mu, sigma, s, common)
                hists[loc][f"AllVars_{regime}"].append(_hist(name))
            del tr, va
        gc.collect()

    # ── PHASE 2: permutation importance on VAL (every AllVars seed) ─────────
    fprint("\n" + "-" * 74 + "\n  PHASE 2: permutation feature importance (VAL)\n" + "-" * 74)
    agg, pfi_seed = {}, {}
    for loc in LOCATION_ROOTS:
        mu, sigma = norm[loc]
        for regime in REGIMES:
            va = NowcastDataset(LOCATION_ROOTS[loc], "val", era5_all[loc], regime)
            per_seed = []
            for s in SEEDS:
                name = run_name(loc, regime, "AllVars", s)
                fp = ckpt_fingerprint(name)
                cached = cached_pfi(name, fp)
                if cached is not None:
                    per_seed.append(cached); continue
                model = load_best(name, len(common))
                per_seed.append(run_pfi(name, model, va, mu, sigma, era5_all[loc], fp))
                del model; free_gpu()
            pfi_seed[(loc, regime)] = per_seed
            agg[(loc, regime)] = aggregate_seeds(per_seed)
            agg[(loc, regime)].to_csv(os.path.join(DIRS["pfi"], f"{loc}__{regime}__pfi_seedagg.csv"), index=False)
            del va

    # ── PHASE 3: rankings, selection stability, Top-5 selection ─────────────
    fprint("\n" + "-" * 74 + "\n  PHASE 3: rankings and Top-5 selection (VAL importance only)\n" + "-" * 74)
    rank_sets = list(dict.fromkeys([(t,) for t in THRESHOLDS] + [PRIMARY_SET]))   # each threshold + joint 1+5
    rankings, stab, kw_rows = {}, {}, []
    # main physical categories present in every context (wind sub-categories are nested in Category-2: not ranked)
    cat_names = [c for c in ERA5_CATEGORIES
                 if all(((agg[k]["Kind"] == "block") & (agg[k]["Feature"] == c)).any() for k in agg)]
    if len(cat_names) < 2:
        fprint(f"  note: only {len(cat_names)} physical category available - categories are not ranked")
    cat_rank = {}
    for ts in rank_sets:
        rankings[ts] = compute_rankings(agg, common, ts)
        stab[ts] = compute_stability(pfi_seed, common, ts)
        kw_rows += compute_kendall(agg, pfi_seed, common, ts)
        for rt, df in rankings[ts].items():
            df.to_csv(os.path.join(DIRS["res"], f"ranking_{rt}_thr{set_tag(ts)}.csv"), index=False)
        stab[ts].to_csv(os.path.join(DIRS["res"], f"stability_thr{set_tag(ts)}.csv"), index=False)
        if len(cat_names) >= 2:
            cat_rank[ts] = compute_category_ranking(agg, pfi_seed, cat_names, ts)
            kw_rows += compute_kendall(agg, pfi_seed, cat_names, ts, kind="block")
            cat_rank[ts].to_csv(os.path.join(DIRS["res"], f"category_ranking_combined_thr{set_tag(ts)}.csv"),
                                index=False)
    kendall = pd.DataFrame(kw_rows)
    kendall.to_csv(os.path.join(DIRS["res"], "kendall_w.csv"), index=False)
    for _, r in kendall.iterrows():
        fprint(f"  Kendall's W {r['Items']:<10} {r['Thresholds']:>4} mm/h, {r['Raters']:<21} (m={r['m_rankings']:2d}, "
               f"n={r['n_items']}): W={r['Kendall_W']:.3f}  chi2={r['Chi2']:.1f}  p={r['p_value']:.2e}")
    if PRIMARY_SET in cat_rank:
        fprint(f"  Category ranking (combined, {set_tag(PRIMARY_SET)} mm/h): " + ", ".join(
            f"{r['Category_name']} (mean rank {r['Mean_rank']:.1f}, first in {r['Ranked_first']})"
            for _, r in cat_rank[PRIMARY_SET].iterrows()))
    top5, merged = select_top_k(rankings[PRIMARY_SET]["combined"], stab[PRIMARY_SET])
    merged.to_csv(os.path.join(DIRS["res"], "selection_table.csv"), index=False)
    sel_p = os.path.join(DIRS["res"], "selected_variables.json")
    prev = read_json(sel_p)
    if prev and prev.get("top5") != top5:
        raise RuntimeError(f"Top-5 changed from {prev.get('top5')} to {top5}; delete Top5 checkpoints "
                           f"and {sel_p} if this is intended")
    atomic_json(sel_p, {"top5": top5, "thresholds_mmh": PRIMARY_THRS, "window_px": PRIMARY_WINDOW,
                        "combined_score": combined_formula(PRIMARY_THRS),
                        "ranking": f"Top-{TOP_K} selection frequency over seed x context rankings, "
                                   "ties broken by the context-averaged combined score"})
    n_rk = int(stab[PRIMARY_SET]["Rankings_total"].iloc[0])
    fprint(f"  Top-{TOP_K} (combined, {set_tag(PRIMARY_SET)} mm/h, {PRIMARY_WINDOW} px, stability over "
           f"{n_rk} rankings): {top5}")

    # ── PHASE 4: Top-5 models ───────────────────────────────────────────────
    fprint("\n" + "-" * 74 + "\n  PHASE 4: Top-5 models\n" + "-" * 74)
    for loc in LOCATION_ROOTS:
        mu, sigma = norm[loc]
        evs = [loc_vars[loc][l] for l in top5]
        for regime in REGIMES:
            tr, va = datasets(loc, regime, evs)
            for s in SEEDS:
                name = run_name(loc, regime, "Top5", s)
                train_run(name, len(top5), tr, va, mu, sigma, s, top5)
                hists[loc][f"Top5_{regime}"].append(_hist(name))
            del tr, va

    # ── PHASE 5: evaluation (VAL summary + held-out TEST, per-sample stats) ─
    fprint("\n" + "-" * 74 + "\n  PHASE 5: evaluation (TEST used here for the first time)\n" + "-" * 74)
    sum_rows, lead_rows, manifest_files, t0_files = [], [], {}, {}
    for loc in LOCATION_ROOTS:
        root = LOCATION_ROOTS[loc]; mu, sigma = norm[loc]
        pos_te, t0_te, _ = valid_samples(root, "test")
        t0_p = os.path.join(DIRS["ps"], f"{loc}__test_samples.csv")
        pd.DataFrame({"pos": pos_te, "t0": t0_te}).to_csv(t0_p, index=False)
        t0_files[loc] = t0_p
        manifest_files[loc] = {}
        specs = [(None, "IMERG_only", [])] + \
                [(r, s, common if s == "AllVars" else top5) for s in ("AllVars", "Top5") for r in REGIMES]
        for regime, strat, labels in specs:
            mk = model_key(regime, strat)
            evs = [loc_vars[loc][l] for l in labels]
            reg = regime or "WITH_FUTURE"
            manifest_files[loc][mk] = {}
            va = te = None
            for s in SEEDS:
                name = run_name(loc, regime, strat, s)
                ps_p = os.path.join(DIRS["ps"], f"{name}__test.npz")
                ev_p = os.path.join(DIRS["eval"], f"{name}.json")
                fp = ckpt_fingerprint(name)
                old = read_json(ev_p)
                if old is not None and (old.get("ckpt_hash") != fp or old.get("variables") != labels):
                    fprint(f"  {name}: cached evaluation belongs to different weights - re-evaluating")
                    old = None
                if old is None or not os.path.exists(ps_p):
                    if va is None:
                        va = NowcastDataset(root, "val", evs, reg); te = NowcastDataset(root, "test", evs, reg)
                        if not np.array_equal(te.pos, pos_te):
                            raise RuntimeError("test sample sets differ between models")
                    model = load_best(name, len(evs))
                    va_pl, va_lm = scores_from_acc(run_eval(model, make_loader(va, False), mu, sigma))
                    acc = run_eval(model, make_loader(te, False), mu, sigma, per_sample=True)
                    arr = acc.arrays()
                    if arr["sse"].shape[0] != len(pos_te):
                        raise RuntimeError(f"{name}: {arr['sse'].shape[0]} test samples, expected {len(pos_te)}")
                    np.savez_compressed(ps_p + ".tmp.npz", **arr, npix=acc.npix, pos=pos_te)
                    os.replace(ps_p + ".tmp.npz", ps_p)
                    te_pl, te_lm = scores_from_acc(acc)
                    atomic_json(ev_p, {"val_lead_mean": {k: float(v) for k, v in va_lm.items()},
                                       "test_lead_mean": {k: float(v) for k, v in te_lm.items()},
                                       "test_per_lead": {k: [float(x) for x in v] for k, v in te_pl.items()},
                                       "val_per_lead": {k: [float(x) for x in v] for k, v in va_pl.items()},
                                       "n_test": int(len(pos_te)), "variables": labels, "ckpt_hash": fp})
                    del model, acc, arr; free_gpu()
                ev = read_json(ev_p)
                manifest_files[loc][mk][str(s)] = ps_p
                for split in ("val", "test"):
                    sum_rows.append({"Location": loc, "Model": mk, "Strategy": strat,
                                     "Regime": regime or "none", "Seed": s, "Split": split,
                                     **ev[f"{split}_lead_mean"]})
                for l in range(OUT_FRAMES):
                    lead_rows.append({"Location": loc, "Model": mk, "Seed": s, "Lead_min": LEAD_MIN[l],
                                      **{k: v[l] for k, v in ev["test_per_lead"].items()}})
            del va, te
    sums = pd.DataFrame(sum_rows); leads = pd.DataFrame(lead_rows)
    sums.to_csv(os.path.join(DIRS["res"], "scores_by_seed.csv"), index=False)
    leads.to_csv(os.path.join(DIRS["res"], "test_scores_by_lead_and_seed.csv"), index=False)
    metric_cols = [c for c in sums.columns if c not in ("Location", "Model", "Strategy", "Regime", "Seed", "Split")]
    g = sums.groupby(["Split", "Location", "Model"], sort=False)[metric_cols]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).reset_index()
    summary.to_csv(os.path.join(DIRS["res"], "scores_summary_mean_std_over_seeds.csv"), index=False)

    atomic_json(os.path.join(DIRS["res"], "part2_manifest.json"), {
        "version": VERSION, "locations": list(LOCATION_ROOTS), "loc_labels": LOC_LABELS,
        "regimes": REGIMES, "regime_long": REGIME_LONG, "model_keys": MODEL_KEYS,
        "model_labels": {k: MODEL_STYLE[k]["label"] for k in MODEL_KEYS}, "seeds": SEEDS,
        "thresholds": THRESHOLDS, "fss_windows": FSS_WINDOWS, "window_km": wkm,
        "primary_window": PRIMARY_WINDOW, "primary_thresholds": PRIMARY_THRS,
        "separate_thresholds": SEPARATE_THRS,
        "lead_minutes": LEAD_MIN, "files": manifest_files, "test_samples": t0_files, "top5": top5,
        "roots": LOCATION_ROOTS, "results_dir": os.path.abspath(DIRS["res"]),
        "pfi_seedagg": {f"{l}|{r}": os.path.abspath(os.path.join(DIRS["pfi"], f"{l}__{r}__pfi_seedagg.csv"))
                        for l in LOCATION_ROOTS for r in REGIMES},
        "top_k": TOP_K, "selection": {"combined_score": combined_formula(PRIMARY_THRS),
                                      "stability_rankings": n_rk,
                                      "kendall_w": os.path.abspath(os.path.join(DIRS["res"], "kendall_w.csv"))},
        "plot_dirs": {"main": os.path.abspath(DIRS["plots_main"]), "supplementary": os.path.abspath(DIRS["plots_supp"])},
        "caption_dirs": {"main": os.path.abspath(DIRS["captions_main"]),
                         "supplementary": os.path.abspath(DIRS["captions_supp"])}})

    # ── PHASE 6: figures (main Fig. 3 here; Figs 1, 4-6 and tables in Part 2) ─
    if not args.skip_plots:
        fprint("\n" + "-" * 74 + "\n  PHASE 6: figures\n" + "-" * 74)
        test_sum = sums[sums["Split"] == "test"]
        fig03_importance(agg, rankings, stab, top5, wkm[list(LOCATION_ROOTS)[0]], PRIMARY_THRS, main=True, cat_rank=cat_rank)
        for t in SEPARATE_THRS:
            fig03_importance(agg, rankings, stab, top5, wkm[list(LOCATION_ROOTS)[0]], [t], main=False, cat_rank=cat_rank)
        fig04_category_leadtime(agg)
        plot_learning_curves(hists)
        for loc in LOCATION_ROOTS:
            for t in THRESHOLDS:
                plot_pfi_lollipop(agg, loc, t, "variable", wkm[loc])
                plot_pfi_lollipop(agg, loc, t, "block", wkm[loc])
            for regime in REGIMES:
                plot_pfi_heatmap(agg, loc, regime, "variable")
                plot_pfi_heatmap(agg, loc, regime, "block")
        for grp in PLOT_GROUPS:
            joint = PRIMARY_SET if grp is PRIMARY_THRS and len(PRIMARY_SET) > 1 else None
            plot_rankings(rankings, grp, joint)
            plot_stability(stab, kendall, grp, joint)
        for loc in LOCATION_ROOTS:
            plot_test_continuous(leads, loc, wkm[loc])
            for grp in PLOT_GROUPS:
                plot_test_fss_grid(leads, loc, wkm[loc], grp)
                plot_test_fss_vs_scale(test_sum, loc, wkm[loc], grp)
                plot_test_categorical(leads, loc, grp)
        fprint(f"  main figure  -> {DIRS['plots_main']}\n  supplementary -> {DIRS['plots_supp']}")

    # ── report ──────────────────────────────────────────────────────────────
    fprint("\n" + "=" * 74 + "\n  TEST RESULTS (mean +/- std over seeds; lead-mean)\n" + "=" * 74)
    show = ["RMSE"] + [m for t in PRIMARY_THRS
                       for m in (fss_key(1, t), fss_key(PRIMARY_WINDOW, t), f"HSS_t{t:g}")]
    ts = summary[summary["Split"] == "test"]
    for _, r in ts.iterrows():
        fprint(f"  {r['Location']:<12} {r['Model']:<22} " +
               "  ".join(f"{m}={r[m + '_mean']:.4f}" + (f"+/-{r[m + '_std']:.4f}" if np.isfinite(r[m + '_std']) else "")
                         for m in show))
    fprint(f"\n  Top-{TOP_K}: {top5}")
    fprint(f"  Results  -> {DIRS['res']}\n  Figures  -> {DIRS['plots_main']} (main), {DIRS['plots_supp']} (supplementary)")
    fprint(f"  Next: python nowcast_v12_part2_significance.py --results {DIRS['res']}")


if __name__ == "__main__":
    main()

