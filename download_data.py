# Download the light curves.

import re
import time as time_module
import numpy as np
import os
import lightkurve as lk
from astroquery.mast import Observations
from concurrent.futures import ThreadPoolExecutor

MAX_DOWNLOAD_RETRIES = 3
CHUNK_SIZE = 25  # TICs processed (queried, downloaded, saved, cleaned up) per batch.

# Read the flares data.
print("Read the flares data.")
flare_data = np.genfromtxt(
    os.path.join("data", "flares.dat"),
    delimiter="|",
    skip_header=10,
    dtype=None,
    encoding="utf-8",
    missing_values="-",
    filling_values=np.nan,
    autostrip=True,
    usecols=[0, 2, 3, 4, 5, 6, 7, 8],
    converters={0: lambda s: int(re.sub(r"\D", "", s))},
    max_rows=32978,
)

tic_ids = flare_data[:, 0].astype(np.int64)
timeS = flare_data[:, 1]
timeP = flare_data[:, 2]
timeE = flare_data[:, 3]
amp = flare_data[:, 4]
t_eff = flare_data[:, 5]
rad = flare_data[:, 6]
mass = flare_data[:, 7]


# Get the light curves to the flares.
print("Get all the light curves.")

download_dir = os.path.join("data", "mast")
os.makedirs(download_dir, exist_ok=True)

# Only fetch TICs we don't already have a saved light curve for.
needed_tics = sorted(
    {
        int(tic_id)
        for tic_id in np.unique(tic_ids)
        if not os.path.exists(os.path.join("data", "lc_{0}.dat".format(tic_id)))
    }
)

def _download_row(row, obsid_to_tic):
    # Transient network errors (DNS hiccups, timeouts) on a single file
    # must not abort the whole batch, so retry a few times and, failing
    # that, skip just that file.
    tic_id = obsid_to_tic[row["obsID"][0]]
    for attempt in range(1, MAX_DOWNLOAD_RETRIES + 1):
        try:
            manifest = Observations.download_products(
                row, download_dir=download_dir, cache=True
            )
            return tic_id, manifest["Local Path"][0]
        except Exception as e:
            print(
                "Download failed for TIC {0} (attempt {1}/{2}): {3}".format(
                    tic_id, attempt, MAX_DOWNLOAD_RETRIES, e
                )
            )
            if attempt < MAX_DOWNLOAD_RETRIES:
                time_module.sleep(2**attempt)
    return tic_id, None


for chunk_start in range(0, len(needed_tics), CHUNK_SIZE):
    tic_chunk = needed_tics[chunk_start : chunk_start + CHUNK_SIZE]

    # One batched MAST query per chunk, instead of one query per TIC.
    print(
        "Querying MAST for TICs {0}-{1} of {2}.".format(
            chunk_start + 1, chunk_start + len(tic_chunk), len(needed_tics)
        )
    )
    obs = Observations.query_criteria(
        target_name=tic_chunk,
        obs_collection="TESS",
        dataproduct_type="timeseries",
        provenance_name="SPOC",
        t_exptime=[19, 21],  # 20s cadence.
    )

    if len(obs) == 0:
        continue

    obsid_to_tic = dict(zip(obs["obsid"], obs["target_name"]))

    products = Observations.get_product_list(obs)
    products = Observations.filter_products(
        products, productSubGroupDescription="FAST-LC"
    )

    # Download this chunk's product files in parallel instead of sequentially.
    print("Downloading {0} light curve files.".format(len(products)))
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(
            executor.map(
                lambda row: _download_row(row, obsid_to_tic),
                [products[i : i + 1] for i in range(len(products))],
            )
        )

    # Group downloaded file paths by TIC, dropping files that never succeeded.
    paths_by_tic = {}
    for tic_id, path in results:
        if path is not None:
            paths_by_tic.setdefault(int(tic_id), []).append(path)

    # Stitch each TIC's sectors together, save, and clean up its raw FITS
    # files immediately, so only this chunk's data is ever on disk at once.
    for tic_id, paths in paths_by_tic.items():
        print("Saving light curve for TIC {0}.".format(tic_id))
        lc_collection = lk.LightCurveCollection([lk.read(path) for path in paths])
        lc = lc_collection.stitch()  # Combine sectors into one light curve.

        time = lc.time.value
        flux = lc.flux.value

        header = "time                   flux"
        np.savetxt(
            os.path.join("data", "lc_{0}.dat".format(tic_id)),
            np.array([time, flux]).T,
            header=header,
        )

        for path in paths:
            os.remove(path)

    # Remove now-empty download directories left behind by the FITS cleanup.
    for root, _, _ in os.walk(download_dir, topdown=False):
        if not os.listdir(root):
            os.rmdir(root)
