'''
Flare detection script that uses trained model.
'''

import torch
import sys
from flare_net import FlareNet, plot_events
import numpy as np
import matplotlib.pylab as plt
import os
from preprocess import load_flares

def detect(model, flux, time, bounds, thr, min_len=2, max_gap=2):
    '''Return (t_start, t_end, t_peak, peak_flux) for each detected flare.'''
    events = []
    model.eval()
    with torch.inference_mode():
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 2:
                continue
            lg = model(torch.from_numpy(flux[a:b].copy())[None, None])[0, 0].numpy()
            idx = np.where(lg > thr)[0]
            if len(idx) == 0:
                continue
            # Consecutive points above threshold, allowing gaps of up to max_gap points.
            for ev in np.split(idx, np.where(np.diff(idx) > max_gap + 1)[0] + 1):
                if len(ev) < min_len:
                    continue
                s, e = a + ev[0], a + ev[-1]
                pk = s + np.argmax(flux[s:e + 1])
                events.append((time[s], time[e], time[pk], flux[pk]))
    return events

if __name__ == "__main__":
# Load the model.
    checkpoint = torch.load('results/detector.pth')
    model = FlareNet()
    model.load_state_dict(checkpoint["state"])
    val_thr = checkpoint["threshold"]

    file_name = sys.argv[1]
    # Prepare the data.
    tic = int(os.path.basename(file_name)[3:-4])
    try:
        flux = np.load(f"cache/{tic}_flux.npy")
        time = np.load(f"cache/{tic}_time.npy")
        bounds = np.load(f"cache/{tic}_bounds.npy")
    except FileNotFoundError:
        print(f"Cache files for TIC {tic} not found.")
        sys.exit(1)
    events = detect(model, flux, time, bounds, val_thr)
    print(f"TIC {tic}: {len(events)} flares detected")
    print("   t_start      t_end     t_peak   peak (sigma)")
    for ts, te, tp, pk in events:
        print(f"{ts:10.4f} {te:10.4f} {tp:10.4f} {pk:10.1f}")

    plt.ioff()
    flares = load_flares("data/flares.dat")
    fig = plot_events(tic, flux, time, events, flares)
    if fig is not None:
        fig.savefig("fig/events_{0}.pdf".format(tic))
        fig.savefig("fig/events_{0}.png".format(tic))
        plt.close(fig)