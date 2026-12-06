'''
Process the data for NN usage and
bring the text file data into binary form for faster processing.
'''

import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch
from collections import OrderedDict


def preprocess(lc_file, tic, flares, out_dir, max_gap=10/1440):
    lc = pd.read_csv(lc_file, sep=r"\s+", comment="#", header=None).to_numpy()
    lc = lc[~np.isnan(lc[:, 1])]
    time, flux = lc[:, 0], lc[:, 1]

    # Segment boundaries at gaps > max_gap.
    bounds = np.r_[0, np.where(np.diff(time) > max_gap)[0] + 1, len(time)]
    
    # Normalize each segment separately with median/MAD.
    for a, b in zip(bounds[:-1], bounds[1:]):
        med = np.median(flux[a:b])
        mad = 1.4826 * np.median(np.abs(flux[a:b] - med)) + 1e-8
        flux[a:b] = (flux[a:b] - med)/mad
    
    labels = np.zeros(len(time),dtype=np.uint8)
    sel = flares.tic == tic
    for ts, te in zip(flares.timeS[sel], flares.timeE[sel]):
        labels[(time >= ts) & (time <= te)] = 1
    
    np.save(os.path.join(out_dir, f"{tic}_flux.npy"), flux.astype(np.float32))
    np.save(os.path.join(out_dir, f"{tic}_labels.npy"), labels)
    np.save(os.path.join(out_dir, f"{tic}_time.npy"), time)        # float64, for evaluation
    np.save(os.path.join(out_dir, f"{tic}_bounds.npy"), bounds)


class LazySeriesDataset(Dataset):
    '''
    Index of (tic, start, segment end) windows; data is read from the cache on access.
    If t_max is given, only data with time <= t_max (BTJD) is used, e.g. to stay
    within the time range covered by the flare catalogue.
    '''

    def __init__(self, tics, cache_dir, window=2048, stride=1024, keep_neg=1.0, seed=0,
                 t_max=None):
        self.cache_dir, self.window, self.keep_neg = cache_dir, window, keep_neg
        self.rng = np.random.default_rng(seed)
        self.pos, self.neg = [], []
        self.arrays = OrderedDict()      # in __init__, replaces self.arrays = {}
        self.max_open = 256

        for tic in tics:
            labels = np.load(os.path.join(cache_dir, f"{tic}_labels.npy"))
            bounds = np.load(os.path.join(cache_dir, f"{tic}_bounds.npy"))
            if t_max is not None:
                # Cut at the first point after t_max; a segment crossing t_max is shortened.
                time = np.load(os.path.join(cache_dir, f"{tic}_time.npy"), mmap_mode="r")
                n = int(np.searchsorted(time, t_max, side="right"))
                if n == 0:
                    continue
                bounds = np.r_[bounds[bounds < n], n]
            for a, b in zip(bounds[:-1], bounds[1:]):
                starts = list(range(a, max(b - window, a) + 1, stride))
                if b - window > starts[-1]:
                    starts.append(b - window)
                for i in starts:
                    target = self.pos if labels[i:min(i + window, b)].any() else self.neg
                    target.append((tic, i, min(i + window, b)))
        self.resample()
    
    def resample(self):
        '''Draw a new random subset of flare-free windows; call once per epoch.'''
        n = int(round(self.keep_neg * len(self.neg)))
        keep = self.rng.choice(len(self.neg), size=n, replace=False)
        self.index = self.pos + [self.neg[k] for k in keep]
    
    def _get(self, tic, name):
        key = (tic, name)
        if key in self.arrays:
            self.arrays.move_to_end(key)
        else:
            if len(self.arrays) >= self.max_open:
                self.arrays.popitem(last=False)   # drops the oldest map, which closes its file
            path = os.path.join(self.cache_dir, f"{tic}_{name}.npy")
            self.arrays[key] = np.load(path, mmap_mode="r")
        return self.arrays[key]
    
    def __len__(self):
        return len(self.index)
    
    def __getitem__(self, k):
        tic, i, seg_end = self.index[k]
        end = min(i + self.window, seg_end)
        flux = np.zeros(self.window, dtype=np.float32)
        labels = np.zeros(self.window, dtype=np.float32)
        flux[:end - i] = self._get(tic, "flux")[i:end]
        labels[:end - i] = self._get(tic, "labels")[i:end]
        return torch.from_numpy(flux)[None], torch.from_numpy(labels)[None]


def load_flares(path="data/flares.dat"):
    raw = pd.read_csv(path, sep="|", skiprows=10, header=None, usecols=[0, 2, 3, 4, 5],
                      comment="#", skipinitialspace=True, engine="python")
    raw.columns = ["tic", "timeS", "timeP", "timeE", "amp"]
    raw["tic"] = pd.to_numeric(raw["tic"].str.replace("TIC", ""), errors="coerce")
    return raw.dropna(subset=["tic"])


if __name__ == "__main__":
    from multiprocessing import Pool
    flares = load_flares()
    os.makedirs("cache", exist_ok=True)
    jobs = []
    for f in sorted(os.listdir("data")):
        if not f.startswith("lc_"):
            continue
        tic = int(f[3:-4])
        if os.path.exists(os.path.join("cache", f"{tic}_bounds.npy")):
            continue
        jobs.append((os.path.join("data", f), tic, flares, "cache"))
    with Pool(8) as pool:
        pool.starmap(preprocess, jobs)
