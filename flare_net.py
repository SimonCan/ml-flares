'''
Functions used for our flare detection neural network.
'''

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pylab as plt


class FlareNet(nn.Module):
    def __init__(self, ch=32, k=5, dilations=(1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        layers = []
        c_in = 1
        for d in dilations:
            # "same" padding for a dilations kernel keeps the length unchanged
            layers += [nn.Conv1d(c_in, ch, k, padding=d * (k // 2), dilation=d), nn.ReLU()]
            c_in = ch
        layers.append(nn.Conv1d(ch, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def evaluate(model, loader, loss_fn, thr=0.0, max_cases=0, seed=0):
    '''
    Run the model over a loader without updating it.

    Returns the mean loss per window, point counts at threshold `thr`, logit
    histograms of flare and quiet points (for the threshold sweep), and up to
    `max_cases` randomly chosen windows with false positives and with false negatives.
    Each case is ((tic, start, end), flux, labels, logits).
    The loader must not shuffle, so that batch order matches loader.dataset.index.
    '''
    rng = np.random.default_rng(seed)
    hist_pos = torch.zeros(len(EDGES) - 1)
    hist_neg = torch.zeros(len(EDGES) - 1)
    loss_sum, n, tp, fp, fn = 0.0, 0, 0, 0, 0
    cases = {"fp": [], "fn": []}
    seen = {"fp": 0, "fn": 0}
    k0 = 0    # dataset index of the first window in the current batch

    model.eval()
    with torch.no_grad():
        for flux, labels in loader:
            logits = model(flux)
            loss_sum += loss_fn(logits, labels).item() * len(flux)
            n += len(flux)
            pred = logits > thr
            true = labels > 0.5
            tp += (pred & true).sum().item()
            fp += (pred & ~true).sum().item()
            fn += (~pred & true).sum().item()
            lg = logits.clamp(EDGES[0].item(), EDGES[-1].item() - 1e-4)
            hist_pos += torch.histc(lg[true], len(EDGES) - 1, EDGES[0].item(), EDGES[-1].item())
            hist_neg += torch.histc(lg[~true], len(EDGES) - 1, EDGES[0].item(), EDGES[-1].item())

            if max_cases > 0:
                # Errors per window, so that a case is one window rather than a whole batch.
                n_err = {"fp": (pred & ~true).sum(dim=(1, 2)), "fn": (~pred & true).sum(dim=(1, 2))}
                for j in range(len(flux)):
                    for kind in ("fp", "fn"):
                        if n_err[kind][j] == 0:
                            continue
                        # Reservoir sampling: a uniform random sample over the whole set.
                        seen[kind] += 1
                        case = (loader.dataset.index[k0 + j], flux[j, 0], labels[j, 0], logits[j, 0])
                        if len(cases[kind]) < max_cases:
                            cases[kind].append(case)
                        else:
                            r = rng.integers(seen[kind])
                            if r < max_cases:
                                cases[kind][r] = case
            k0 += len(flux)

    return {"loss": loss_sum / max(n, 1), "tp": tp, "fp": fp, "fn": fn,
            "hist_pos": hist_pos, "hist_neg": hist_neg,
            "fp_cases": cases["fp"], "fn_cases": cases["fn"]}


def prf(tp, fp, fn):
    '''Precision, recall and F1 from counts.'''
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def sweep(hist_pos, hist_neg):
    '''Threshold with the best F1, with its precision, recall and F1.'''
    tp_c = hist_pos.flip(0).cumsum(0).flip(0)    # points at or above each bin edge
    fp_c = hist_neg.flip(0).cumsum(0).flip(0)
    prec_c = tp_c / (tp_c + fp_c).clamp(min=1)
    rec_c = tp_c / hist_pos.sum().clamp(min=1)
    f1_c = 2 * prec_c * rec_c / (prec_c + rec_c).clamp(min=1e-12)
    best = f1_c.argmax()
    return EDGES[best].item(), prec_c[best].item(), rec_c[best].item(), f1_c[best].item()


def plot_cases(cases, thr, title):
    '''Plot windows with flux, catalogue flares and detections.'''
    n = len(cases)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.8 * n), squeeze=False)
    for ax, ((tic, i, end), fl, lab, lg) in zip(axes[:, 0], cases):
        fl, lab, lg = fl[:end - i].numpy(), lab[:end - i].numpy(), lg[:end - i].numpy()
        x = np.arange(len(fl))
        ax.plot(x, fl, lw=0.5, color="k")
        ax.fill_between(x, fl.min(), fl.max(), where=lab > 0.5, color="tab:blue", alpha=0.3,
                        label="catalogue flare")
        ax.fill_between(x, fl.min(), fl.max(), where=lg > thr, color="tab:red", alpha=0.3,
                        label="detected")
        ax.set_title(f"TIC {tic}, points {i}-{end}", fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_events(tic, flux, time, events, flares, pad=0.05, max_plots=6):
    '''Plot each detected event (red) with catalogue flares (blue), +-pad days around it.'''
    cat = flares[flares.tic == tic]
    n = min(len(events), max_plots)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(8, 1.8 * n), squeeze=False)
    for ax, (ts, te, tp, pk) in zip(axes[:, 0], events):
        m = (time >= ts - pad) & (time <= te + pad)
        ax.plot(time[m], flux[m], lw=0.6, color="k")
        for a, b in zip(cat.timeS, cat.timeE):
            if b >= ts - pad and a <= te + pad:
                ax.axvspan(a, b, color="tab:blue", alpha=0.3, label="catalogue flare")
        ax.axvspan(ts, te, color="tab:red", alpha=0.3, label="detected")
        ax.set_title(f"TIC {tic}, peak {pk:.1f} sigma at BTJD {tp:.4f}", fontsize=8)
    axes[-1, 0].set_xlabel("time (BTJD)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[0, 0].legend(by_label.values(), by_label.keys(), fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


EDGES = torch.linspace(-20, 20, 401)    # logit bins for the threshold sweep

# The flare catalogue (Zhang et al. 2024) ends at BTJD 3041; later data has no labels.
T_MAX = 3041.0
