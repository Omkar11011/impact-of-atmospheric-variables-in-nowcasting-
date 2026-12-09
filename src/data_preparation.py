#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os, sys, json, gc, pickle, logging, argparse, hashlib, shutil
from glob import glob
from datetime import datetime

import numpy as np
import pandas as pd
import h5py
import netCDF4 as nc4
import xarray as xr
import torch
from tqdm.auto import tqdm

try:
    import scipy  # noqa: F401  (xarray .interp needs it for the independent checks)
except ImportError:
    sys.exit("scipy is required for the alignment checks:  pip install scipy")

VERSION = "v5.25"

# ─────────────────────────────────────────────────────────────────────────────
# RUN SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
RUN_REGIONS = ["CMZ", "WesternGhat"]   # regions to build, in this order
SAVE_CHUNKS = False                    # False: no chunk files at all; True: also write & keep chunks

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
REGIONS = {
    "CMZ": dict(LAT_MIN=18.0, LAT_MAX=30.8, LON_MIN=74.0, LON_MAX=86.8,
                OUTPUT_DIR="/home/omkar/bilinear_coremonsoonzone6h_v525"),
    "WesternGhat": dict(LAT_MIN=8.0, LAT_MAX=20.8, LON_MIN=72.0, LON_MAX=84.8,
                        OUTPUT_DIR="/home/omkar/bilinear_westernghat6h_v525"),
}

CONFIG = {
    "IMERG_DIR": "/home/omkar/Desktop/Imerg/IMERG_data_half_houly_2000_2022_Final_Run",
    "ERA5_DIR":  "/home/omkar/Desktop/era5 reanalysis india",

    "TRAIN_YEARS": list(range(2000, 2016)),      # whole monsoon seasons, disjoint
    "VAL_YEARS":   list(range(2016, 2019)),
    "TEST_YEARS":  list(range(2019, 2023)),

    "JJAS": [6, 7, 8, 9],
    "IN_FRAMES": 12, "OUT_FRAMES": 12, "ERA_T": 12,
    "RAIN_THRESHOLD": 0.1,          # mm/h, domain mean of the newest input frame
    "MAX_RAIN": 150.0,              # mm/h cap before log1p
    "BLOCK": 500,                   # samples processed (and resumable) per block

    "IMERG_VAR_PREFERENCE": ["precipitation", "precipitationCal"],   # V07, V06
    "IMERG_MAX_MISSING_FRAC": 0.01,
    "ERA5_CROP_PAD_DEG": 0.5,
    "N_VERIFY": 3,                  # random samples per split in the final check
    "SEED": 0,
    "SAVE_CHUNKS": SAVE_CHUNKS,     # main() sets it again from the RUN SETTINGS value
}

SPLITS = ("train", "val", "test")
HALF = np.timedelta64(30, "m").astype("timedelta64[ns]")
HOUR = np.timedelta64(1, "h").astype("timedelta64[ns]")
HOUR_NS = int(HOUR.astype(np.int64))

_LEVEL_NAMES = ["pressure_level", "level", "plev", "isobaricInhPa"]
_TIME_NAMES  = ["valid_time", "time"]
_LAT_NAMES   = ["latitude", "lat"]
_LON_NAMES   = ["longitude", "lon"]
_SKIP_VARS   = set(_LEVEL_NAMES + _TIME_NAMES + _LAT_NAMES + _LON_NAMES + ["number", "expver"])

_FMT = "%(asctime)s | %(levelname)s | %(message)s"
logging.basicConfig(level=logging.INFO, format=_FMT, datefmt="%Y-%m-%d %H:%M:%S", force=True)
log = logging.getLogger("prep")


# ─────────────────────────────────────────────────────────────────────────────
# SMALL HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _mem():
    """Current process RSS and system MemAvailable in GB (Linux /proc), for the log."""
    try:
        rss = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmRSS")) / 1024**2
        av = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 1024**2
        return f"RSS {rss:.1f} GB, available {av:.1f} GB"
    except Exception:
        return "memory n/a"

def _total_ram_bytes():
    try: return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception: return 16 * 1024**3

def _dt(ns):  return np.datetime64(int(ns), "ns")
def _iso(ns): return str(np.datetime_as_string(_dt(ns), unit="m"))
def _first(names, pool): return next((n for n in names if n in pool), None)

def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)

def _load_json(path, default=None):
    if not os.path.exists(path): return default
    with open(path) as f: return json.load(f)

def _save_tensor(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(torch.from_numpy(np.ascontiguousarray(arr)), tmp)
    os.replace(tmp, path)

def _load_tensor(path):
    try: return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except TypeError: return torch.load(path, map_location="cpu")

def _full_ok(path, n):
    if not os.path.exists(path): return False
    try: return _load_tensor(path).shape[0] == n
    except Exception: return False

def _blocks(n):
    c = CONFIG["BLOCK"]
    return [(a, min(a + c, n)) for a in range(0, n, c)]

def _nan_rows(t):
    """Sample positions with a NaN in pixel (0, 0) of any time step.  A frame or
    sample that could not be read is written as all-NaN, so one pixel per frame
    is enough; with a memory-mapped tensor this reads very little data."""
    return set(np.flatnonzero(torch.isnan(t[:, :, 0, 0, 0]).any(dim=1).numpy()).tolist())

class RunningStats:
    """Chan et al. parallel mean/variance (float64)."""
    def __init__(self): self.n = 0; self.mean = 0.0; self.M2 = 0.0
    def update(self, a):
        x = np.asarray(a, np.float64).ravel(); nb = x.size
        if nb == 0: return
        mb = x.mean(); M2b = float(((x - mb) ** 2).sum())
        if self.n == 0: self.n, self.mean, self.M2 = nb, mb, M2b; return
        d = mb - self.mean; n = self.n + nb
        self.mean += d * nb / n; self.M2 += M2b + d * d * self.n * nb / n; self.n = n
    def finalize(self):
        if self.n < 2: raise RuntimeError("not enough data for statistics")
        sd = float(np.sqrt(self.M2 / (self.n - 1)))
        return float(self.mean), (sd if sd > 1e-8 else 1.0)

def _cyclical(frame_times_ns):
    t = pd.DatetimeIndex(np.asarray(frame_times_ns, dtype="datetime64[ns]"))
    hrs = t.hour + t.minute / 60.0; doy = t.dayofyear
    return np.stack([np.sin(2*np.pi*hrs/24), np.cos(2*np.pi*hrs/24),
                     np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)], -1).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# BLOCK STORE  — fills final (N, ...) arrays block by block, resumable
# ─────────────────────────────────────────────────────────────────────────────
class BlockStore:
    """arrays: name -> (final_pt_path, chunk_dir, per-sample shape).
    SAVE_CHUNKS False: each block goes into a temporary memory-mapped .npy in
    work_dir; finalize() turns it into the final .pt and deletes the .npy.
    SAVE_CHUNKS True : each block is also saved as chunk_dir/{name}_{c}.pt;
    finalize() merges the chunks (which are kept).
    The list of samples that could not be read is kept per block in work_dir
    and, once asked for, also saved next to the final .pt files
    (invalid_samples.json) so it survives the removal of work_dir."""
    def __init__(self, work_dir, n, arrays):
        self.work, self.n, self.arrays = work_dir, n, arrays
        self.blocks = _blocks(n); self._mm = {}
        os.makedirs(work_dir, exist_ok=True)

    def finished(self):
        return all(_full_ok(fin, self.n) for fin, _, _ in self.arrays.values())

    def done(self, c):
        return os.path.exists(os.path.join(self.work, f"block_{c}.done"))

    def _memmap(self, name):
        if name not in self._mm:
            shape = (self.n,) + tuple(self.arrays[name][2])
            p = os.path.join(self.work, f"{name}.npy")
            if os.path.exists(p):
                mm = np.lib.format.open_memmap(p, mode="r+")
                if mm.shape != shape: raise RuntimeError(f"{p}: shape {mm.shape} != {shape}")
            else:
                mm = np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=shape)
            self._mm[name] = mm
        return self._mm[name]

    def put(self, c, data, bad):
        a, b = self.blocks[c]
        for name, arr in data.items():
            if arr.shape[0] != b - a: raise RuntimeError(f"{name}: block {c} has {arr.shape[0]} rows")
            if CONFIG["SAVE_CHUNKS"]:
                _save_tensor(arr, os.path.join(self.arrays[name][1], f"{name}_{c}.pt"))
            else:
                mm = self._memmap(name); mm[a:b] = arr; mm.flush()
        _save_json(os.path.join(self.work, f"block_{c}_invalid.json"), sorted(int(x) for x in bad))
        with open(os.path.join(self.work, f"block_{c}.done"), "w") as f: f.write("ok")

    def finalize(self):
        for name, (fin, cdir, _) in self.arrays.items():
            if _full_ok(fin, self.n): continue
            missing = [c for c in range(len(self.blocks)) if not self.done(c)]
            if missing: raise RuntimeError(f"{fin}: blocks {missing[:5]} not written")
            if CONFIG["SAVE_CHUNKS"]:
                merge_chunks(cdir, name, fin, self.n)
            else:
                p = os.path.join(self.work, f"{name}.npy")
                if not os.path.exists(p): raise RuntimeError(f"{p} missing; delete the region folder and rerun")
                mm = self._memmap(name)
                _save_tensor(np.asarray(mm), fin)
                del mm; self._mm.pop(name, None); gc.collect()
                os.remove(p)

    def _invalid_file(self):
        fin = next(iter(self.arrays.values()))[0]
        return os.path.join(os.path.dirname(fin), "invalid_samples.json")

    def _invalid_from_work(self):
        bad = set()
        for c in range(len(self.blocks)):
            p = os.path.join(self.work, f"block_{c}_invalid.json")
            if not os.path.exists(p):
                raise RuntimeError(f"{p} missing; cannot tell which samples are invalid. "
                                   "Delete the region folder and rerun.")
            bad |= set(int(x) for x in _load_json(p))
        return bad

    def invalid(self):
        p = self._invalid_file()
        if os.path.exists(p): return set(int(x) for x in _load_json(p))
        bad = self._invalid_from_work()
        _save_json(p, sorted(bad))                 # kept next to the final .pt files
        return bad

def merge_chunks(src_dir, prefix, out_path, n):
    parts = [os.path.join(src_dir, f"{prefix}_{c}.pt") for c in range(len(_blocks(n)))]
    missing = [p for p in parts if not os.path.exists(p)]
    if missing: raise RuntimeError(f"missing chunks: {missing[:3]}")
    first = torch.load(parts[0], map_location="cpu")
    full = torch.empty((n,) + tuple(first.shape[1:]), dtype=first.dtype); pos = 0
    for p in parts:                                   # numeric chunk order
        t = torch.load(p, map_location="cpu"); full[pos:pos + len(t)] = t; pos += len(t); del t
    if pos != n: raise RuntimeError(f"{out_path}: merged {pos} samples, expected {n}")
    _save_tensor(full.numpy(), out_path); del full; gc.collect()


# ─────────────────────────────────────────────────────────────────────────────
# IMERG
# ─────────────────────────────────────────────────────────────────────────────
def parse_imerg_start(fp):
    """3B-HHR.MS.MRG.3IMERG.YYYYMMDD-SHHMMSS-EHHMMSS.MMMM.Vxx.HDF5[.SUB].nc4
    -> frame START time (UTC, datetime64[ns]) or None."""
    b = os.path.basename(fp)
    if not b.startswith("3B-HHR"): return None
    p = b.split(".")
    try:
        day, s = p[4].split("-")[0], p[4].split("-")[1]
        if not s.startswith("S"): return None
        t = datetime.strptime(day + s[1:7], "%Y%m%d%H%M%S")
        if int(p[5]) != t.hour * 60 + t.minute: return None     # minute-of-day must agree
        return np.datetime64(t, "ns")
    except Exception:
        return None

def list_imerg_files():
    years = set(CONFIG["TRAIN_YEARS"]) | set(CONFIG["VAL_YEARS"]) | set(CONFIG["TEST_YEARS"])
    recs = {}; n_unparsed = 0; dup = []
    for fp in sorted(glob(os.path.join(CONFIG["IMERG_DIR"], "**", "*.nc4"), recursive=True)):
        t = parse_imerg_start(fp)
        if t is None: n_unparsed += 1; continue
        ts = pd.Timestamp(t)
        if ts.month not in CONFIG["JJAS"] or ts.year not in years: continue
        k = int(t.astype(np.int64)); sub = fp.endswith(".SUB.nc4")
        if k in recs and recs[k][1] == sub:                     # two files of the same kind
            dup.append((recs[k][0], fp)); continue
        if k not in recs or (recs[k][1] and not sub):          # prefer full file over subset
            recs[k] = (fp, sub)
    if dup:
        raise RuntimeError(f"{len(dup)} IMERG times have two files of the same kind "
                           f"(mixed versions or copies?), e.g. {dup[0][0]}  and  {dup[0][1]}")
    keys = sorted(recs)
    log.info(f"IMERG: {len(keys)} JJAS frames listed ({n_unparsed} unparsed names ignored)")
    return np.array(keys, dtype=np.int64), [recs[k][0] for k in keys]

def _pick_precip_var(hf):
    keys = list(hf.keys())
    for k in CONFIG["IMERG_VAR_PREFERENCE"]:
        if k in keys: return k
    raise KeyError(f"no calibrated IMERG precipitation variable among {keys}")

def _dim_names(ds, nlat, nlon):
    names = []
    for i, dim in enumerate(ds.dims):
        nm = ""
        try:
            if len(dim): nm = dim[0].name.split("/")[-1].lower()
        except Exception: pass
        nm = nm or (dim.label or "").lower()
        names.append("lat" if "lat" in nm else "lon" if "lon" in nm else
                     "time" if ("time" in nm or ds.shape[i] == 1) else "")
    if all(names) and sorted(n for n in names if n != "time") == ["lat", "lon"]:
        return names
    if nlat == nlon:                         # sizes cannot tell; IMERG layout is (time, lon, lat)
        return ["time", "lon", "lat"][-ds.ndim:]
    return ["lat" if s == nlat else "lon" if s == nlon else "time" for s in ds.shape]

class ImergReader:
    """Reads only one region's box; float32 mm/h with row 0 = north."""
    def __init__(self, ref_file, region):
        self.region = region; self.box = REGIONS[region]
        with h5py.File(ref_file, "r") as hf:
            self.var = _pick_precip_var(hf)
            units = hf[self.var].attrs.get("units", b"")
            units = units.decode() if isinstance(units, bytes) else str(units)
            lat = hf["lat"][()].astype(np.float64); lon = hf["lon"][()].astype(np.float64)
        if "mm" not in units.lower() or "h" not in units.lower():
            raise ValueError(f"IMERG units {units!r} are not a rate in mm/hr")
        if not (np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)):
            raise ValueError("IMERG lat/lon must be ascending")
        y, x = self._box_idx(lat, lon)
        if len(y) == 0 or len(x) == 0: raise ValueError(f"{region}: box outside IMERG grid")
        self.lat_asc = lat[y]; self.lon = lon[x]
        self.lat_t = self.lat_asc[::-1].copy(); self.lon_t = self.lon.copy()     # lat N -> S
        self.H, self.W = len(self.lat_t), len(self.lon_t); self.units = units
        self._layout = {}                    # array shape -> dimension names (cached)
        if self.H % 8 or self.W % 8:
            raise ValueError(f"{region}: grid {self.H}x{self.W} must be divisible by 8 for the U-Net")
        log.info(f"[{region}] IMERG variable '{self.var}' [{units}]  grid {self.H}x{self.W}  "
                 f"lat {self.lat_t[0]:.3f}..{self.lat_t[-1]:.3f}  lon {self.lon_t[0]:.3f}..{self.lon_t[-1]:.3f}")

    def _box_idx(self, lat, lon):
        b = self.box
        return (np.flatnonzero((lat >= b["LAT_MIN"]) & (lat <= b["LAT_MAX"])),
                np.flatnonzero((lon >= b["LON_MIN"]) & (lon <= b["LON_MAX"])))

    def read_hf(self, hf):
        if self.var not in hf: raise KeyError(f"{self.var} missing")
        lat = hf["lat"][()]; lon = hf["lon"][()]
        y, x = self._box_idx(lat, lon)
        if (len(y) != self.H or len(x) != self.W or np.any(np.diff(y) != 1) or np.any(np.diff(x) != 1)
                or not np.allclose(lat[y], self.lat_asc, atol=1e-4)
                or not np.allclose(lon[x], self.lon, atol=1e-4)):
            raise ValueError("grid differs from reference")
        ds = hf[self.var]
        key = (ds.shape, len(lat), len(lon))
        if key not in self._layout: self._layout[key] = _dim_names(ds, len(lat), len(lon))
        names = self._layout[key]
        sl = tuple(slice(y[0], y[-1] + 1) if n == "lat" else slice(x[0], x[-1] + 1) if n == "lon" else 0
                   for n in names)
        a = np.asarray(ds[sl], dtype=np.float64)
        fill = ds.attrs.get("_FillValue")
        if [n for n in names if n in ("lat", "lon")] == ["lon", "lat"]: a = a.T
        a = a[::-1, :]                                            # row 0 = north
        miss = ~np.isfinite(a) | (a < 0)
        if fill is not None: miss |= np.isclose(a, float(np.ravel(fill)[0]))
        frac = float(miss.mean())
        if frac > CONFIG["IMERG_MAX_MISSING_FRAC"]: raise ValueError(f"{frac:.2%} missing pixels")
        return np.where(miss, 0.0, a).astype(np.float32)

    def read(self, fp):
        with h5py.File(fp, "r") as hf: return self.read_hf(hf)

def build_pools(readers, paths):
    """One pass over the IMERG files for all regions: domain mean of every
    readable frame.  Cached per region and saved every 5000 files."""
    state = {}
    for r, rd in readers.items():
        key = hashlib.sha1(("|".join(paths) + rd.var + json.dumps(
            [rd.box[k] for k in ("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX")] +
            [CONFIG["IMERG_MAX_MISSING_FRAC"]])).encode()).hexdigest()
        cp = os.path.join(REGIONS[r]["OUTPUT_DIR"], "cache", "imerg_pool.npz")
        st = dict(key=key, cp=cp, ok=np.zeros(len(paths), bool), means=np.full(len(paths), np.nan),
                  done=0, reasons={})
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=False)
            if str(z["key"]) == key:
                st.update(ok=z["ok"].copy(), means=z["means"].copy(), done=int(z["done"]))
        state[r] = st
    start = min(st["done"] for st in state.values())

    def _save(upto):
        log.info(f"IMERG pool progress: {upto}/{len(paths)} files (checkpoint saved)")
        for st in state.values():
            st["done"] = max(st["done"], upto)
            os.makedirs(os.path.dirname(st["cp"]), exist_ok=True)
            tmp = st["cp"] + ".tmp.npz"
            np.savez(tmp, key=np.array(st["key"]), ok=st["ok"], means=st["means"], done=np.array(st["done"]))
            os.replace(tmp, st["cp"])

    if start < len(paths):
        for i in tqdm(range(start, len(paths)), desc="IMERG pool (all regions)", initial=start, total=len(paths)):
            try:
                with h5py.File(paths[i], "r") as hf:
                    for r, rd in readers.items():
                        st = state[r]
                        if i < st["done"]: continue
                        try:
                            a = rd.read_hf(hf); st["means"][i] = float(a.mean()); st["ok"][i] = True
                        except Exception as e:
                            k = str(e).split(":")[0][:60]; st["reasons"][k] = st["reasons"].get(k, 0) + 1
            except Exception as e:
                for st in state.values():
                    k = f"unreadable file ({type(e).__name__})"; st["reasons"][k] = st["reasons"].get(k, 0) + 1
            if (i + 1) % 5000 == 0: _save(i + 1)
        _save(len(paths))
    for r, st in state.items():
        log.info(f"[{r}] IMERG pool: {int(st['ok'].sum())} readable frames, "
                 f"{len(paths) - int(st['ok'].sum())} rejected {st['reasons'] or ''}")
    return {r: (st["ok"], st["means"]) for r, st in state.items()}

def _imerg_reference(fp, var, lat_t, lon_t):
    """Independent read with xarray coordinate selection (verification only)."""
    with xr.open_dataset(fp, decode_times=False, mask_and_scale=True) as ds:
        da = ds[var]
        for d in da.dims:
            if d not in ("lat", "lon"): da = da.isel({d: 0})
        da = da.sel(lat=lat_t, lon=lon_t, method="nearest", tolerance=1e-3).transpose("lat", "lon")
        a = np.asarray(da.values, np.float64)
    return np.where(np.isfinite(a) & (a >= 0), a, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# ERA5
# ─────────────────────────────────────────────────────────────────────────────
def _era5_subdirs():
    base = CONFIG["ERA5_DIR"]
    out = [e.path for e in sorted(os.scandir(base), key=lambda e: e.name)
           if e.is_dir() and glob(os.path.join(e.path, "**", "*.nc"), recursive=True)]
    if not out: raise FileNotFoundError(f"no ERA5 sub-directories with .nc files under {base}")
    return out

def scan_era5():
    """Times / coordinates / variables of every ERA5 file, read once.  Only
    variables with time, latitude and longitude dimensions are kept."""
    files = {}
    for sd in _era5_subdirs():
        label = os.path.basename(sd).replace(" ", "_")
        for fp in tqdm(sorted(glob(os.path.join(sd, "**", "*.nc"), recursive=True)), desc=f"scan {label}"):
            try:
                with nc4.Dataset(fp, "r") as ds:
                    tn = _first(_TIME_NAMES, ds.variables)
                    tv = ds.variables[tn]
                    raw = nc4.num2date(tv[:], units=tv.units, calendar=getattr(tv, "calendar", "standard"),
                                       only_use_cftime_datetimes=False, only_use_python_datetimes=True)
                    times = np.array([np.datetime64(t, "ns") for t in np.atleast_1d(raw)]).astype(np.int64)
                    latn = _first(_LAT_NAMES, ds.variables); lonn = _first(_LON_NAMES, ds.variables)
                    lvn = _first(_LEVEL_NAMES, ds.variables)
                    files[fp] = dict(
                        label=label, tn=tn, lvn=lvn, times=times, tset=set(times.tolist()),
                        lat=np.asarray(ds.variables[latn][:], np.float64),
                        lon=np.asarray(ds.variables[lonn][:], np.float64),
                        levels=np.asarray(ds.variables[lvn][:], np.float64) if lvn else None,
                        vars={v: list(ds.variables[v].dimensions) for v in ds.variables
                              if v not in _SKIP_VARS
                              and tn in ds.variables[v].dimensions
                              and _first(_LAT_NAMES, ds.variables[v].dimensions) is not None
                              and _first(_LON_NAMES, ds.variables[v].dimensions) is not None})
            except Exception as e:
                log.warning(f"ERA5 scan skip {fp}: {e}")
    if not files: raise RuntimeError("no readable ERA5 files")
    return files

def era5_groups(files):
    """One group per (sub-directory, variable, level); a level uses only the
    files that contain it."""
    by_var = {}
    for fp, f in files.items():
        for v in f["vars"]: by_var.setdefault((f["label"], v), []).append(fp)
    if not by_var: raise RuntimeError("no ERA5 variable with time/latitude/longitude dimensions found")
    groups, tsets = [], {}
    for (label, v), fps in sorted(by_var.items()):
        has_lv = [files[fp]["lvn"] is not None and files[fp]["lvn"] in files[fp]["vars"][v] for fp in fps]
        if any(has_lv) and not all(has_lv):
            raise RuntimeError(f"{label}/{v}: level dimension present in some files only")
        if all(has_lv):
            by_level = {}
            for fp in fps:
                for lv in np.round(files[fp]["levels"], 3).tolist():
                    by_level.setdefault(float(lv), []).append(fp)
            items = [(f"{label}__{v}_lev{int(lv) if float(lv).is_integer() else f'{lv:.1f}'}", lv, lfps)
                     for lv, lfps in sorted(by_level.items())]
        else:
            items = [(f"{label}__{v}", None, fps)]
        for gk, lv, gfps in items:
            groups.append(dict(gk=gk, label=label, var=v, level=lv, files=gfps))
            tsets[gk] = set().union(*[files[fp]["tset"] for fp in gfps])
    if len({g["gk"] for g in groups}) != len(groups): raise RuntimeError("duplicate ERA5 group names")
    for g in groups:
        log.info(f"ERA5 {g['gk']}: {len(g['files'])} files, {len(tsets[g['gk']])} hourly times")
    common = set.intersection(*tsets.values())
    log.info(f"ERA5: {len(groups)} variable/level groups, {len(common)} times common to all")
    return groups, common

def _bilinear_weights(src_lat_asc, src_lon, tgt_lat_asc, tgt_lon):
    if not (src_lat_asc[0] <= tgt_lat_asc.min() and tgt_lat_asc.max() <= src_lat_asc[-1] and
            src_lon[0] <= tgt_lon.min() and tgt_lon.max() <= src_lon[-1]):
        raise ValueError("target grid not inside ERA5 crop (increase ERA5_CROP_PAD_DEG)")
    def _idx_frac(src, tgt):
        i = np.clip(np.searchsorted(src, tgt) - 1, 0, len(src) - 2)
        return i, (tgt - src[i]) / (src[i + 1] - src[i])
    r0, fy = _idx_frac(src_lat_asc, tgt_lat_asc)
    c0, fx = _idx_frac(src_lon, tgt_lon)
    return dict(R0=r0[:, None], C0=c0[None, :], FY=fy[:, None], FX=fx[None, :])

def _bilinear_apply(src, Wt):
    """src (T, Hs, Ws), latitude ascending -> (T, H, W), latitude ascending."""
    R0, C0, FY, FX = Wt["R0"], Wt["C0"], Wt["FY"], Wt["FX"]
    return ((1 - FY) * (1 - FX) * src[:, R0, C0] + FY * (1 - FX) * src[:, R0 + 1, C0] +
            (1 - FY) * FX * src[:, R0, C0 + 1] + FY * FX * src[:, R0 + 1, C0 + 1])

class Era5Index:
    def __init__(self, group, files, box):
        self.g = group; self.files = files
        ref = files[group["files"][0]]
        for fp in group["files"][1:]:
            if not (np.array_equal(files[fp]["lat"], ref["lat"]) and np.array_equal(files[fp]["lon"], ref["lon"])):
                raise RuntimeError(f"{group['gk']}: lat/lon grid differs between files ({fp})")
        lat, lon = ref["lat"], ref["lon"]
        self.desc = bool(lat[0] > lat[-1])                        # ERA5 is usually N -> S
        lat_asc = lat[::-1] if self.desc else lat
        if np.any(np.diff(lat_asc) <= 0) or np.any(np.diff(lon) <= 0):
            raise RuntimeError(f"{group['gk']}: non-monotonic ERA5 coordinates")
        pad = CONFIG["ERA5_CROP_PAD_DEG"]
        yi = np.flatnonzero((lat_asc >= box["LAT_MIN"] - pad) & (lat_asc <= box["LAT_MAX"] + pad))
        xi = np.flatnonzero((lon >= box["LON_MIN"] - pad) & (lon <= box["LON_MAX"] + pad))
        if len(yi) < 2 or len(xi) < 2: raise RuntimeError(f"{group['gk']}: ERA5 does not cover the box")
        self.lat_asc = lat_asc[yi[0]:yi[-1] + 1]; self.lon = lon[xi[0]:xi[-1] + 1]
        n = len(lat)
        self.lat_slice = slice(n - 1 - yi[-1], n - yi[0]) if self.desc else slice(yi[0], yi[-1] + 1)
        self.lon_slice = slice(xi[0], xi[-1] + 1)
        self.map = {}
        for fp in group["files"]:
            f = files[fp]; lv = None
            if group["level"] is not None:
                d = np.abs(f["levels"] - group["level"]); lv = int(np.argmin(d))
                if d[lv] > 1e-3: raise RuntimeError(f"{group['gk']}: level missing in {fp}")
            for ti, t in enumerate(f["times"].tolist()):
                if t in self.map:
                    raise RuntimeError(f"{group['gk']}: {_iso(t)} is stored twice "
                                       f"({self.map[t][0]} and {fp}); remove the duplicate")
                self.map[t] = (fp, ti, lv)
        self.cube = None; self.row = {}

    def _read(self, fp, tsel, lv):
        """Read time selection `tsel` (list or slice) of one file on the cropped grid
        -> (nt, Hs, Ws) float64, latitude ascending.  Used by fetch AND preload, so
        both give identical values."""
        f = self.files[fp]
        with nc4.Dataset(fp, "r") as ds:
            v = ds.variables[self.g["var"]]; dims = list(v.dimensions)
            idx = []
            for d in dims:
                if d == f["tn"]: idx.append(tsel)
                elif f["lvn"] is not None and d == f["lvn"]: idx.append(lv)
                elif d in _LAT_NAMES: idx.append(self.lat_slice)
                elif d in _LON_NAMES: idx.append(self.lon_slice)
                else: idx.append(slice(None))
            arr = np.ma.filled(np.ma.asarray(v[tuple(idx)], dtype=np.float64), np.nan)
        kept = [d for d in dims if not (f["lvn"] is not None and d == f["lvn"])]
        order = [kept.index(f["tn"]), kept.index(_first(_LAT_NAMES, kept)), kept.index(_first(_LON_NAMES, kept))]
        extra = [i for i in range(len(kept)) if i not in order]
        if any(arr.shape[i] != 1 for i in extra):
            raise RuntimeError(f"{self.g['gk']}: unexpected extra dimension {[kept[i] for i in extra]}")
        arr = np.transpose(arr, order + extra)
        arr = arr.reshape(arr.shape[:3])
        return arr[:, ::-1, :] if self.desc else arr

    def preload(self, hours_ns, max_frac=0.25):
        """Read every needed hour of this variable/level ONCE (one contiguous read
        per file) into RAM.  Afterwards fetch() never opens a file.  Skipped (with
        a warning) if it would need more than `max_frac` of the machine's RAM."""
        hours = np.unique(np.asarray(hours_ns, np.int64))
        hours = hours[[int(h) in self.map for h in hours]]
        nbytes = hours.size * len(self.lat_asc) * len(self.lon) * 8
        if nbytes > max_frac * _total_ram_bytes():
            log.warning(f"{self.g['gk']}: preload needs {nbytes/1e9:.1f} GB - reading per sample instead (slow)")
            return
        cube = np.full((hours.size, len(self.lat_asc), len(self.lon)), np.nan, np.float64)
        by_file = {}
        for i, h in enumerate(hours.tolist()):
            fp, ti, lv = self.map[h]
            by_file.setdefault(fp, []).append((ti, i, lv))
        for fp, ents in by_file.items():
            ents.sort(); t0, t1 = ents[0][0], ents[-1][0]
            slab = self._read(fp, slice(t0, t1 + 1), ents[0][2])
            for ti, i, _ in ents: cube[i] = slab[ti - t0]
            del slab
        self.cube = cube; self.row = {h: i for i, h in enumerate(hours.tolist())}
        log.info(f"{self.g['gk']}: {hours.size} hours preloaded from {len(by_file)} files "
                 f"({nbytes/1e9:.2f} GB; {_mem()})")

    def release(self):
        self.cube = None; self.row = {}; gc.collect()

    def fetch(self, hours_ns):
        """Raw ERA5 on the cropped grid, (T, Hs, Ws), latitude ascending."""
        hs = [int(h) for h in hours_ns]
        if self.cube is not None and all(h in self.row for h in hs):
            out = self.cube[[self.row[h] for h in hs]]
            if not np.isfinite(out).all(): raise ValueError(f"{self.g['gk']}: missing values")
            return out
        out = np.empty((len(hs), len(self.lat_asc), len(self.lon)), np.float64)
        by_file = {}
        for pos, h in enumerate(hs):
            e = self.map.get(h)
            if e is None: raise KeyError(f"{self.g['gk']}: no field at {_iso(h)}")
            by_file.setdefault(e[0], []).append((e[1], pos, e[2]))
        for fp, ents in by_file.items():
            ents.sort()
            arr = self._read(fp, [e[0] for e in ents], ents[0][2])
            for k, (_, pos, _) in enumerate(ents): out[pos] = arr[k]
        if not np.isfinite(out).all(): raise ValueError(f"{self.g['gk']}: missing values")
        return out

def era5_on_grid(index, Wt, hours_ns):
    """(T, H, W) float64 on the IMERG grid, row 0 = north."""
    return _bilinear_apply(index.fetch(hours_ns), Wt)[:, ::-1, :]

def _era5_reference(group, files, hour_ns, lat_t, lon_t):
    """Independent value at one hour: xarray bilinear interpolation of the raw file."""
    for fp in group["files"]:
        if int(hour_ns) not in files[fp]["tset"]: continue
        with xr.open_dataset(fp) as ds:
            da = ds[group["var"]]
            tn = _first(_TIME_NAMES, da.dims)
            da = da.sel({tn: _dt(hour_ns)})
            lvn = _first(_LEVEL_NAMES, da.dims)
            if lvn is not None: da = da.sel({lvn: group["level"]}, method="nearest")
            latn = _first(_LAT_NAMES, da.dims); lonn = _first(_LON_NAMES, da.dims)
            for d in da.dims:
                if d not in (latn, lonn): da = da.isel({d: 0})
            da = da.sortby(latn).sortby(lonn)
            da = da.interp({latn: xr.DataArray(lat_t, dims="y"), lonn: xr.DataArray(lon_t, dims="x")},
                           method="linear")
            return np.asarray(da.transpose("y", "x").values, np.float64)
    return None

def check_era5_alignment(group, files, hour_ns, stored, lat_t, lon_t, where, common):
    """stored (H, W) in physical units.  Must equal the independent value at
    the claimed hour and match it better than the hours before/after.
    NaN anywhere counts as a failure."""
    ref = _era5_reference(group, files, hour_ns, lat_t, lon_t)
    if ref is None: raise RuntimeError(f"{where}: reference field not found")
    if not np.isfinite(ref).all(): raise RuntimeError(f"{where} {_iso(hour_ns)}: reference field has NaN")
    scale = max(float(np.abs(ref).max()), float(ref.std()), 1e-6)
    err = float(np.abs(stored - ref).max())
    if not np.isfinite(err) or err > 1e-4 * scale:
        raise RuntimeError(f"ALIGNMENT CHECK FAILED {where} {_iso(hour_ns)}: max|diff|={err:.4g} (scale {scale:.4g})")
    for dh in (-1, 1):
        h2 = int(hour_ns) + dh * HOUR_NS
        if h2 not in common: continue
        ref2 = _era5_reference(group, files, h2, lat_t, lon_t)
        if ref2 is None or float(np.abs(ref2 - ref).max()) <= 1e-6 * scale:
            continue                                   # hours indistinguishable: test not informative
        if float(np.abs(stored - ref2).max()) < err:
            raise RuntimeError(f"ALIGNMENT CHECK FAILED {where}: field at {_iso(h2)} matches better than "
                               f"the claimed {_iso(hour_ns)}")
    return err / scale


# ─────────────────────────────────────────────────────────────────────────────
# SAMPLES AND SPLITS
# ─────────────────────────────────────────────────────────────────────────────
def era5_hours(t0_ns):
    """(c12 hours, no-future positions into c12) for one sample."""
    t0 = _dt(t0_ns)
    H0 = t0.astype("datetime64[h]").astype("datetime64[ns]")
    c12 = np.array([H0 + j * HOUR for j in range(CONFIG["ERA_T"])]).astype(np.int64)
    nf = []
    for k in range(CONFIG["IN_FRAMES"]):
        fs = t0 + k * HALF
        hk = fs.astype("datetime64[h]").astype("datetime64[ns]")
        if not (hk <= fs < t0 + CONFIG["IN_FRAMES"] * HALF):      # causal: before issue time
            raise RuntimeError(f"no-future hour {hk} not before issue time for t0={t0}")
        nf.append(int((hk - H0) // HOUR))
    if not (0 <= min(nf) and max(nf) < CONFIG["ERA_T"]):
        raise RuntimeError(f"no-future positions {nf} outside C_12 for t0={t0}")
    return c12, nf

def build_samples(region, times, paths, ok, means, era_common):
    IN, OUT = CONFIG["IN_FRAMES"], CONFIG["OUT_FRAMES"]; L = IN + OUT
    good = ok & np.r_[np.diff(times) == int(HALF.astype(np.int64)), False]   # frame i -> i+1 contiguous
    samples, n, i = [], len(times), 0
    cnt = dict(gap=0, dry=0, no_era5=0)
    while i + L <= n:
        if not (good[i:i + L - 1].all() and ok[i + L - 1]): cnt["gap"] += 1; i += 1; continue
        if means[i + IN - 1] < CONFIG["RAIN_THRESHOLD"]: cnt["dry"] += 1; i += 1; continue
        c12, nf = era5_hours(times[i])
        if not all(int(h) in era_common for h in c12): cnt["no_era5"] += 1; i += 1; continue
        samples.append(dict(t0=int(times[i]), frame_times=times[i:i + L].copy(),
                            paths=list(paths[i:i + L]), c12=c12, nf=nf))
        i += L
    log.info(f"[{region}] samples: {len(samples)} non-overlapping windows (start positions rejected: "
             f"gaps {cnt['gap']}, dry {cnt['dry']}, ERA5 missing {cnt['no_era5']})")
    return samples

def split_by_year(region, samples):
    yrs = {sp: set(CONFIG[f"{sp.upper()}_YEARS"]) for sp in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b and yrs[a] & yrs[b]: raise ValueError(f"{a} and {b} years overlap")
    out = {sp: [] for sp in SPLITS}
    for s in samples:
        y = pd.Timestamp(_dt(s["t0"])).year
        sp = next((k for k in SPLITS if y in yrs[k]), None)
        if sp is not None: out[sp].append(s)
    for sp in SPLITS:
        if not out[sp]: raise RuntimeError(f"[{region}] no samples in {sp} years {sorted(yrs[sp])}")
        ss = out[sp]
        log.info(f"[{region}] {sp:5s}: {len(ss):6d} samples  {_iso(ss[0]['t0'])} -> "
                 f"{_iso(ss[-1]['frame_times'][-1] + int(HALF.astype(np.int64)))}")
    return out

def check_manifest(out, region, split_samples, reader):
    payload = {"version": VERSION, "region": region,
               "box": [reader.box[k] for k in ("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX")],
               "rules": [CONFIG[k] for k in ("RAIN_THRESHOLD", "MAX_RAIN", "IN_FRAMES", "OUT_FRAMES",
                                             "ERA_T", "IMERG_MAX_MISSING_FRAC", "BLOCK", "SAVE_CHUNKS")],
               "imerg_var": reader.var,
               "samples": {sp: [s["t0"] for s in ss] for sp, ss in split_samples.items()}}
    h = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    mp = os.path.join(out, "manifest.json"); old = _load_json(mp)
    if old is not None and old["hash"] != h:
        raise RuntimeError(f"{out} was built with a different configuration or sample list "
                           "(or a different SAVE_CHUNKS setting). Delete that folder and rerun.")
    if old is None: _save_json(mp, {"hash": h, "created": datetime.now().isoformat()})


# ─────────────────────────────────────────────────────────────────────────────
# WRITERS
# ─────────────────────────────────────────────────────────────────────────────
def imerg_stats(reader, train, out):
    p = os.path.join(out, "IMERG", "norm_stats.json"); st = _load_json(p)
    if st: return st["mean"], st["std"]
    rs = RunningStats(); bad = 0
    for s in tqdm(train, desc=f"[{reader.region}] IMERG stats (train)"):
        for fp in s["paths"]:
            try: rs.update(np.log1p(np.clip(reader.read(fp), 0, CONFIG["MAX_RAIN"])))
            except Exception: bad += 1
    mu, sd = rs.finalize()
    _save_json(p, {"mean": mu, "std": sd, "transform": "log1p_zscore", "variable": reader.var,
                   "clip_max_mmhr": CONFIG["MAX_RAIN"], "frames_failed": bad})
    log.info(f"[{reader.region}] IMERG stats  mu={mu:.6f}  sigma={sd:.6f}")
    return mu, sd

def imerg_store(out, split, n, H, W):
    IN, OUT = CONFIG["IN_FRAMES"], CONFIG["OUT_FRAMES"]
    full = os.path.join(out, "IMERG", f"{split}_FULL"); cdir = os.path.join(out, "IMERG", split)
    return BlockStore(os.path.join(out, "_work", "IMERG", split), n, {
        "X_12": (os.path.join(full, "X_12_full.pt"), cdir, (IN, 1, H, W)),
        "Y_12": (os.path.join(full, "Y_12_full.pt"), cdir, (OUT, 1, H, W)),
        "T_cyclical": (os.path.join(full, "T_cyclical_full.pt"), cdir, (IN + OUT, 4))})

def era5_store(out, gk, split, n, H, W):
    vd = os.path.join(out, "ERA5_PL", gk); nd = vd + "_nofuture"
    return BlockStore(os.path.join(out, "_work", "ERA5", gk, split), n, {
        "C_12": (os.path.join(vd, f"{split}_FULL", "C_12_full.pt"), os.path.join(vd, split),
                 (CONFIG["ERA_T"], 1, H, W)),
        "X_12_repeat": (os.path.join(nd, f"{split}_FULL", "X_12_repeat_full.pt"), os.path.join(nd, split),
                        (CONFIG["IN_FRAMES"], 1, H, W))})

def write_imerg(reader, split, samples, mu, sd, out):
    IN, OUT = CONFIG["IN_FRAMES"], CONFIG["OUT_FRAMES"]
    store = imerg_store(out, split, len(samples), reader.H, reader.W)
    if store.finished(): return
    for c, (a, b) in enumerate(store.blocks):
        if store.done(c): continue
        n = b - a
        X = np.full((n, IN, 1, reader.H, reader.W), np.nan, np.float32)
        Y = np.full((n, OUT, 1, reader.H, reader.W), np.nan, np.float32)
        T = np.empty((n, IN + OUT, 4), np.float32); bad = []
        for j, s in enumerate(tqdm(samples[a:b], desc=f"[{reader.region}] IMERG {split} {c+1}/{len(store.blocks)}",
                                   leave=False)):
            okj = True
            for k, fp in enumerate(s["paths"]):
                try:
                    z = (np.log1p(np.clip(reader.read(fp), 0, CONFIG["MAX_RAIN"])) - mu) / sd
                except Exception as e:
                    log.warning(f"IMERG read failed {fp}: {e}"); okj = False; continue
                if k < IN: X[j, k, 0] = z
                else:      Y[j, k - IN, 0] = z
            T[j] = _cyclical(s["frame_times"])
            if not okj: bad.append(a + j)
        store.put(c, {"X_12": X, "Y_12": Y, "T_cyclical": T}, bad)
        del X, Y, T; gc.collect()
    store.finalize()

def process_era5_group(g, files, split_samples, reader, out, common):
    vd = os.path.join(out, "ERA5_PL", g["gk"])
    stores = {sp: era5_store(out, g["gk"], sp, len(ss), reader.H, reader.W) for sp, ss in split_samples.items()}
    stats_path = os.path.join(vd, "norm_stats.json"); st = _load_json(stats_path)
    if st and all(s.finished() for s in stores.values()):
        return {"mean": st["mean"], "std": st["std"], "transform": "zscore"}

    idx = Era5Index(g, files, reader.box)
    Wt = _bilinear_weights(idx.lat_asc, idx.lon, reader.lat_t[::-1].copy(), reader.lon_t)

    # independent alignment check before any heavy work
    last_err = None
    for s in split_samples["train"][:3]:
        try: f = era5_on_grid(idx, Wt, s["c12"][[0, -1]])
        except Exception as e: last_err = e; continue
        check_era5_alignment(g, files, s["c12"][0], f[0], reader.lat_t, reader.lon_t, g["gk"], common)
        check_era5_alignment(g, files, s["c12"][-1], f[1], reader.lat_t, reader.lon_t, g["gk"], common)
        break
    else:
        raise RuntimeError(f"{g['gk']}: no training sample could be read for the alignment check "
                           f"(last error: {last_err!r})")

    # read every needed hour of this group once (instead of once per sample and pass)
    idx.preload(np.concatenate([s["c12"] for ss in split_samples.values() for s in ss]))

    if st:
        mu, sd = st["mean"], st["std"]
    else:
        rs = RunningStats(); bad = 0
        for s in tqdm(split_samples["train"], desc=f"[{reader.region}] stats {g['gk']}", leave=False):
            try: rs.update(era5_on_grid(idx, Wt, s["c12"]))
            except Exception: bad += 1
        mu, sd = rs.finalize()
        _save_json(stats_path, {"mean": mu, "std": sd, "transform": "zscore", "stats_split": "train",
                                "samples_failed": bad})

    for split, samples in split_samples.items():
        store = stores[split]
        if store.finished(): continue
        for c, (a, b) in enumerate(store.blocks):
            if store.done(c): continue
            n = b - a
            C = np.full((n, CONFIG["ERA_T"], 1, reader.H, reader.W), np.nan, np.float32)
            NF = np.full((n, CONFIG["IN_FRAMES"], 1, reader.H, reader.W), np.nan, np.float32)
            bad = []
            for j, s in enumerate(samples[a:b]):
                try:
                    z = ((era5_on_grid(idx, Wt, s["c12"]) - mu) / sd).astype(np.float32)
                except Exception as e:
                    log.warning(f"{g['gk']} {split} sample {a+j}: {e}"); bad.append(a + j); continue
                C[j, :, 0] = z
                NF[j, :, 0] = z[s["nf"]]
            store.put(c, {"C_12": C, "X_12_repeat": NF}, bad)
            del C, NF; gc.collect()
        store.finalize()
    idx.release()
    return {"mean": mu, "std": sd, "transform": "zscore"}


# ─────────────────────────────────────────────────────────────────────────────
# METADATA, VERIFICATION, FIGURE
# ─────────────────────────────────────────────────────────────────────────────
def build_metadata(out, region, reader, groups, split_samples, norm):
    IN = CONFIG["IN_FRAMES"]; mbs = {}; sid = 0; half = int(HALF.astype(np.int64))
    for sp, ss in split_samples.items():
        n = len(ss)
        bad_im = imerg_store(out, sp, n, reader.H, reader.W).invalid()
        bad_era = set()
        for g in groups: bad_era |= era5_store(out, g["gk"], sp, n, reader.H, reader.W).invalid()
        recs = []
        for pos, s in enumerate(ss):
            ft = s["frame_times"]
            recs.append({
                "sample_id": sid, "split": sp, "pos": pos,
                "imerg_start": _iso(ft[0]), "imerg_end": _iso(ft[-1] + half),
                "issue_time": _iso(ft[IN - 1] + half),
                "imerg_x_times": [_iso(t) for t in ft[:IN]],
                "imerg_y_times": [_iso(t) for t in ft[IN:]],
                "imerg_files": s["paths"],
                "era5_c12_times": [_iso(h) for h in s["c12"]],
                "era5_nofuture_times": [_iso(s["c12"][k]) for k in s["nf"]],
                "year": int(pd.Timestamp(_dt(ft[0])).year), "month": int(pd.Timestamp(_dt(ft[0])).month),
                "imerg_valid": pos not in bad_im, "era5_valid": pos not in bad_era})
            sid += 1
        mbs[sp] = recs
    md = {
        "dataset_version": f"{VERSION}-6h-bilinear-audited",
        "region": region, "imerg_variable": reader.var, "imerg_units": reader.units,
        "box": {k: reader.box[k] for k in ("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX")},
        "lat_grid": reader.lat_t.tolist(), "lon_grid": reader.lon_t.tolist(),
        "grid_convention": "row 0 = northernmost latitude; IMERG 0.1 deg cell centres",
        "tensor_layout": "(N, T, 1, H, W)",
        "splits": {sp: {"years": CONFIG[f"{sp.upper()}_YEARS"], "n": len(mbs[sp])} for sp in SPLITS},
        "sample_selection": (f"non-overlapping windows of {IN}+{CONFIG['OUT_FRAMES']} half-hourly IMERG frames, "
                             f"JJAS, newest input frame domain-mean >= {CONFIG['RAIN_THRESHOLD']} mm/h, "
                             f"all ERA5 hours available"),
        "era5_tensors": {
            "with_future": ("C_12: ERA5 valid at H0, H0+1h, ..., H0+11h; H0 = first input frame start floored "
                            "to the hour (hourly over 12 h, so C_12[j] is not at the time of X_12[j])"),
            "no_future": "X_12_repeat: step k = ERA5 at the latest full hour <= start of IMERG input frame k",
            "group_dirs": [g["gk"] for g in groups],
        },
        "inverse": {"IMERG": "rain = expm1(z*sigma + mu)", "ERA5": "value = z*sigma + mu"},
        "normalization_stats": norm,
        "metadata_by_split": mbs,
        "invalid_sample_counts": {sp: sum(1 for r in mbs[sp] if not (r["imerg_valid"] and r["era5_valid"]))
                                  for sp in SPLITS},
        "config": {**CONFIG, **reader.box}, "processing_date": datetime.now().isoformat(),
    }
    tmp = os.path.join(out, "complete_metadata.pkl.tmp")
    with open(tmp, "wb") as f: pickle.dump(md, f)
    os.replace(tmp, os.path.join(out, "complete_metadata.pkl"))
    return md

def final_verification(out, md, reader, groups, files, era_common):
    rng = np.random.default_rng(CONFIG["SEED"]); IN = CONFIG["IN_FRAMES"]
    mu_i = md["normalization_stats"]["IMERG_precip"]["mean"]; sd_i = md["normalization_stats"]["IMERG_precip"]["std"]
    worst = 0.0
    for sp in SPLITS:
        recs = md["metadata_by_split"][sp]
        X = _load_tensor(os.path.join(out, "IMERG", f"{sp}_FULL", "X_12_full.pt"))
        Y = _load_tensor(os.path.join(out, "IMERG", f"{sp}_FULL", "Y_12_full.pt"))
        if X.shape[0] != len(recs) or Y.shape[0] != len(recs):
            raise RuntimeError(f"{sp}: tensor length != metadata length")

        # every sample: NaN in the tensors <=> flagged invalid in the metadata
        nan_im = _nan_rows(X) | _nan_rows(Y)
        flag_im = {r["pos"] for r in recs if not r["imerg_valid"]}
        if nan_im != flag_im:
            raise RuntimeError(f"{sp}: IMERG NaN samples {sorted(nan_im)[:5]} != samples flagged invalid "
                               f"{sorted(flag_im)[:5]} ({len(nan_im)} vs {len(flag_im)})")
        nan_era = set()
        for g in groups:
            C = _load_tensor(os.path.join(out, "ERA5_PL", g["gk"], f"{sp}_FULL", "C_12_full.pt"))
            NF = _load_tensor(os.path.join(out, "ERA5_PL", g["gk"] + "_nofuture", f"{sp}_FULL", "X_12_repeat_full.pt"))
            if C.shape[0] != len(recs) or NF.shape[0] != len(recs):
                raise RuntimeError(f"{g['gk']} {sp}: tensor length != metadata length")
            nan_era |= _nan_rows(C) | _nan_rows(NF)
            del C, NF
        flag_era = {r["pos"] for r in recs if not r["era5_valid"]}
        if nan_era != flag_era:
            raise RuntimeError(f"{sp}: ERA5 NaN samples {sorted(nan_era)[:5]} != samples flagged invalid "
                               f"{sorted(flag_era)[:5]} ({len(nan_era)} vs {len(flag_era)})")

        # random valid samples: re-derive from the raw files
        valid = [r["pos"] for r in recs if r["imerg_valid"] and r["era5_valid"]]
        if not valid: raise RuntimeError(f"{sp}: no valid samples")
        pick = rng.choice(valid, size=min(CONFIG["N_VERIFY"], len(valid)), replace=False)
        for pos in pick:
            r = recs[int(pos)]
            for k in (0, IN - 1, IN, 2 * IN - 1):
                fp = r["imerg_files"][k]
                claimed = r["imerg_x_times" if k < IN else "imerg_y_times"][k % IN]
                if parse_imerg_start(fp) != np.datetime64(claimed):
                    raise RuntimeError(f"{sp} pos {pos}: file time does not match metadata time")
                ref = np.clip(_imerg_reference(fp, reader.var, reader.lat_t, reader.lon_t), 0, CONFIG["MAX_RAIN"])
                exp = (np.log1p(ref) - mu_i) / sd_i
                got = (X if k < IN else Y)[int(pos), k % IN, 0].numpy().astype(np.float64)
                e = float(np.abs(got - exp).max())
                if not np.isfinite(e) or e > 1e-4:
                    raise RuntimeError(f"IMERG VERIFY FAILED {sp} pos {pos} frame {k}: max|diff|={e:.3g}")
            for g in groups:
                st = md["normalization_stats"][f"ERA5_PL_{g['gk']}"]
                C = _load_tensor(os.path.join(out, "ERA5_PL", g["gk"], f"{sp}_FULL", "C_12_full.pt"))
                NF = _load_tensor(os.path.join(out, "ERA5_PL", g["gk"] + "_nofuture", f"{sp}_FULL", "X_12_repeat_full.pt"))
                for j in (0, CONFIG["ERA_T"] - 1):
                    h = int(np.datetime64(r["era5_c12_times"][j], "ns").astype(np.int64))
                    stored = C[int(pos), j, 0].numpy().astype(np.float64) * st["std"] + st["mean"]
                    worst = max(worst, check_era5_alignment(g, files, h, stored, reader.lat_t, reader.lon_t,
                                                            f"{g['gk']} {sp} C_12[{j}]", era_common))
                for k in (0, IN - 1):
                    h = int(np.datetime64(r["era5_nofuture_times"][k], "ns").astype(np.int64))
                    if h > int(np.datetime64(r["issue_time"], "ns").astype(np.int64)):
                        raise RuntimeError("no-future frame is valid after issue time")
                    stored = NF[int(pos), k, 0].numpy().astype(np.float64) * st["std"] + st["mean"]
                    worst = max(worst, check_era5_alignment(g, files, h, stored, reader.lat_t, reader.lon_t,
                                                            f"{g['gk']} {sp} nofuture[{k}]", era_common))
                del C, NF
        del X, Y
    log.info(f"[{reader.region}] FINAL VERIFICATION PASSED  (worst relative ERA5 difference {worst:.2e})")

def save_verification_figure(out, md, reader, groups, files):
    """Raw vs stored for one validation sample (IMERG newest input frame and
    one ERA5 field), like the old verify() figure.  Never stops the run."""
    try:
        from matplotlib.figure import Figure
        IN = CONFIG["IN_FRAMES"]; recs = md["metadata_by_split"]["val"]
        r = next(x for x in recs if x["imerg_valid"] and x["era5_valid"]); pos = r["pos"]
        si = md["normalization_stats"]["IMERG_precip"]
        X = _load_tensor(os.path.join(out, "IMERG", "val_FULL", "X_12_full.pt"))
        im_stored = np.expm1(X[pos, IN - 1, 0].numpy() * si["std"] + si["mean"])
        im_raw = np.clip(_imerg_reference(r["imerg_files"][IN - 1], reader.var, reader.lat_t, reader.lon_t),
                         0, CONFIG["MAX_RAIN"])
        g = next((x for x in groups if x["gk"].endswith("t_lev850")), groups[0])
        se = md["normalization_stats"][f"ERA5_PL_{g['gk']}"]
        C = _load_tensor(os.path.join(out, "ERA5_PL", g["gk"], "val_FULL", "C_12_full.pt"))
        e_stored = C[pos, 0, 0].numpy() * se["std"] + se["mean"]
        h0 = int(np.datetime64(r["era5_c12_times"][0], "ns").astype(np.int64))
        e_raw = _era5_reference(g, files, h0, reader.lat_t, reader.lon_t)
        ext = [reader.lon_t[0], reader.lon_t[-1], reader.lat_t[-1], reader.lat_t[0]]
        fig = Figure(figsize=(12, 10)); axs = fig.subplots(2, 2)
        for ax, d, ttl, cm, vr in [
            (axs[0, 0], im_raw, f"IMERG raw  {r['imerg_x_times'][IN-1]}", "Blues", (0, 20)),
            (axs[0, 1], im_stored, f"IMERG stored  corr={np.corrcoef(im_raw.ravel(), im_stored.ravel())[0,1]:.4f}",
             "Blues", (0, 20)),
            (axs[1, 0], e_raw, f"ERA5 {g['gk']} raw (bilinear)  {r['era5_c12_times'][0]}", "viridis", None),
            (axs[1, 1], e_stored, f"ERA5 stored  corr={np.corrcoef(e_raw.ravel(), e_stored.ravel())[0,1]:.4f}",
             "viridis", None)]:
            kw = dict(vmin=vr[0], vmax=vr[1]) if vr else {}
            img = ax.imshow(d, origin="upper", extent=ext, cmap=cm, **kw)
            ax.set_title(ttl, fontsize=9); ax.set_xlabel("lon"); ax.set_ylabel("lat"); fig.colorbar(img, ax=ax)
        fig.suptitle(f"{reader.region}: raw vs stored (validation sample {pos})")
        fig.tight_layout(); fig.savefig(os.path.join(out, "verify_alignment.png"), dpi=130)
        log.info(f"[{reader.region}] figure: {os.path.join(out, 'verify_alignment.png')}")
    except Exception as e:
        log.warning(f"[{reader.region}] verification figure skipped: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# ONE REGION
# ─────────────────────────────────────────────────────────────────────────────
def build_region(region, reader, times, paths, pool, files, groups, era_common):
    out = REGIONS[region]["OUTPUT_DIR"]; os.makedirs(out, exist_ok=True)
    root = logging.getLogger()
    for h in [h for h in root.handlers if isinstance(h, logging.FileHandler)]:
        root.removeHandler(h); h.close()
    fh = logging.FileHandler(os.path.join(out, "prepare.log")); fh.setFormatter(logging.Formatter(_FMT))
    root.addHandler(fh)
    try:
        log.info(f"===== {VERSION}  region={region}  output={out}  SAVE_CHUNKS={CONFIG['SAVE_CHUNKS']} =====")

        ok, means = pool
        samples = build_samples(region, times, paths, ok, means, era_common)
        split_samples = split_by_year(region, samples)
        check_manifest(out, region, split_samples, reader)

        mu, sd = imerg_stats(reader, split_samples["train"], out)
        norm = {"IMERG_precip": {"mean": mu, "std": sd, "transform": "log1p_zscore",
                                 "variable": reader.var, "clip_max_mmhr": CONFIG["MAX_RAIN"]}}
        for sp, ss in split_samples.items(): write_imerg(reader, sp, ss, mu, sd, out)
        for i, g in enumerate(groups):
            log.info(f"[{region}] ERA5 group {i+1}/{len(groups)}: {g['gk']}  ({_mem()})")
            norm[f"ERA5_PL_{g['gk']}"] = process_era5_group(g, files, split_samples, reader, out, era_common)

        md = build_metadata(out, region, reader, groups, split_samples, norm)
        final_verification(out, md, reader, groups, files, era_common)
        save_verification_figure(out, md, reader, groups, files)

        # mark complete BEFORE removing temporary files (the invalid-sample lists
        # are already saved next to the final tensors by build_metadata)
        _save_json(os.path.join(out, "DATASET_COMPLETE.json"),
                   {"version": VERSION, "finished": datetime.now().isoformat(),
                    "samples": {sp: len(md["metadata_by_split"][sp]) for sp in SPLITS},
                    "invalid": md["invalid_sample_counts"], "era5_groups": len(groups)})
        for d in (os.path.join(out, "_work"), os.path.join(out, "cache")):   # temporary files
            if os.path.isdir(d): shutil.rmtree(d)
        for sp in SPLITS:
            r = md["metadata_by_split"][sp]
            log.info(f"[{region}] {sp:5s}: {len(r)} samples ({md['invalid_sample_counts'][sp]} invalid)  "
                     f"{r[0]['imerg_start']} -> {r[-1]['imerg_end']}")
        log.info(f"[{region}] DONE  {out}")
    finally:
        root.removeHandler(fh); fh.close()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main(regions=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=sorted(REGIONS), default=None)
    args, _ = ap.parse_known_args()                       # ignores Jupyter's own arguments
    regions = [args.region] if args.region else list(regions or RUN_REGIONS)
    bad = [r for r in regions if r not in REGIONS]
    if bad: raise ValueError(f"unknown region(s) {bad}; choose from {sorted(REGIONS)}")
    CONFIG["SAVE_CHUNKS"] = bool(SAVE_CHUNKS)
    if CONFIG["ERA_T"] != CONFIG["IN_FRAMES"]:
        raise ValueError("ERA_T must equal IN_FRAMES (12 hourly ERA5 fields, 12 input frames)")

    todo = []
    for r in regions:
        flag = os.path.join(REGIONS[r]["OUTPUT_DIR"], "DATASET_COMPLETE.json")
        if os.path.exists(flag): log.info(f"[{r}] already complete ({flag}); delete the folder to rebuild")
        else: todo.append(r)
    if not todo: return
    log.info(f"{VERSION}: building {todo}  |  years train {CONFIG['TRAIN_YEARS'][0]}-{CONFIG['TRAIN_YEARS'][-1]}, "
             f"val {CONFIG['VAL_YEARS'][0]}-{CONFIG['VAL_YEARS'][-1]}, "
             f"test {CONFIG['TEST_YEARS'][0]}-{CONFIG['TEST_YEARS'][-1]}  |  SAVE_CHUNKS={CONFIG['SAVE_CHUNKS']}")

    h5v = getattr(h5py.version, "hdf5_version", "?"); ncv = getattr(nc4, "__hdf5libversion__", "?")
    log.info(f"HDF5 library: h5py {h5v}, netCDF4 {ncv}  |  {_mem()}")
    if h5v != ncv:
        log.warning("h5py and netCDF4 use DIFFERENT HDF5 libraries. Mixing them in one process can crash "
                    "the interpreter (kernel dies with no Python error). Fix: install both from conda-forge "
                    "in one environment (conda install -c conda-forge h5py netcdf4 hdf5) or run from a terminal.")
    times, paths = list_imerg_files()
    if len(paths) == 0: raise FileNotFoundError("no IMERG files")
    ref = next((p for p in paths if not p.endswith(".SUB.nc4")), paths[0])
    readers = {r: ImergReader(ref, r) for r in todo}
    files = scan_era5()
    groups, era_common = era5_groups(files)
    pools = build_pools(readers, paths)
    for r in todo:
        build_region(r, readers[r], times, paths, pools[r], files, groups, era_common)
        gc.collect()
    log.info("ALL REGIONS DONE")


if __name__ == "__main__":
    main()

