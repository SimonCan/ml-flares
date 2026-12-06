'''
Neural network training to find superflares in TESS time series.
'''

import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from preprocess import LazySeriesDataset, load_flares
from flare_net import FlareNet, evaluate, prf, sweep, plot_cases, EDGES, T_MAX
import matplotlib.pylab as plt
        

N_STARS = 1300
N_TRAIN = 700
N_VAL = 300
N_EPOCHS = 20

if __name__ == "__main__":
    tic_list = [int(f[3:-4]) for f in sorted(os.listdir("data")) if f.startswith("lc_")][:N_STARS]

    torch.manual_seed(0)
    ds_train = LazySeriesDataset(tic_list[:N_TRAIN], "cache", keep_neg=0.05, seed=0, t_max=T_MAX)
    ds_val = LazySeriesDataset(tic_list[N_TRAIN:N_TRAIN+N_VAL], "cache", keep_neg=1.0, seed=0, t_max=T_MAX)
    ds_test = LazySeriesDataset(tic_list[N_TRAIN+N_VAL:], "cache", keep_neg=1.0, seed=0, t_max=T_MAX)
    loader_train = DataLoader(ds_train, batch_size=64, shuffle=True, num_workers=4)
    loader_val = DataLoader(ds_val, batch_size=64, num_workers=4)
    loader_test = DataLoader(ds_test, batch_size=64, num_workers=4)
    frac = np.mean([ds_train[k][1].mean().item() for k in range(len(ds_train))])

    # Define the training.
    model = FlareNet()
    pos_weight = torch.tensor([min((1 - frac) / frac, 100.0)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)

    # Train the NN.
    best_f1 = -1.0
    log = open("results/training.log", "w")
    for epoch in range(N_EPOCHS):
        ds_train.resample()
        # Training.
        model.train()
        train_loss = 0.0
        n_train = 0
        for flux, labels in loader_train:
            loss = loss_fn(model(flux), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(flux)
            n_train += len(flux)
        train_loss /= n_train

        # Check against validation data.
        val = evaluate(model, loader_val, loss_fn, thr=0.0)
        p0, r0, f0 = prf(val["tp"], val["fp"], val["fn"])
        val_thr, pb, rb, fb = sweep(val["hist_pos"], val["hist_neg"])
        print(f"epoch = {epoch:2d}  train loss = {train_loss:.4f}  val loss = {val['loss']:.4f}  "
            f"thr0: P = {p0:.3f} R = {r0:.3f} F1 = {f0:.3f}  "
            f"best thr = {val_thr:.1f}: P = {pb:.3f} R = {rb:.3f} F1 = {fb:.3f}")
        log.write(f"epoch = {epoch:2d}  train loss = {train_loss:.4f}  val loss = {val['loss']:.4f}  "
            f"thr0: P = {p0:.3f} R = {r0:.3f} F1 = {f0:.3f}  "
            f"best thr = {val_thr:.1f}: P = {pb:.3f} R = {rb:.3f} F1 = {fb:.3f}\n")
        log.flush()

        # Save the model parameters together with the threshold chosen on validation data.
        if fb > best_f1:
            best_f1 = fb
            torch.save({"state": model.state_dict(), "threshold": val_thr}, 'results/detector.pth')
        
        sched.step()
    log.close()

    # Check against test data at the validation threshold, and collect some errors.
    best = torch.load("results/detector.pth")
    model.load_state_dict(best["state"])
    val_thr = best["threshold"]
    test = evaluate(model, loader_test, loss_fn, thr=val_thr, max_cases=20)
    p, r, f = prf(test["tp"], test["fp"], test["fn"])
    _, p_opt, r_opt, f_opt = sweep(test["hist_pos"], test["hist_neg"])
    print(f"test  loss = {test['loss']:.4f}  flare points = {int(test['hist_pos'].sum())}  "
        f"thr = {val_thr:.1f} (from validation): P = {p:.3f} R = {r:.3f} F1 = {f:.3f}  "
        f"[optimistic, thr tuned on test: F1 = {f_opt:.3f}]")
    np.savetxt("results/test_summary.txt",
           [[val_thr, p, r, f, f_opt, test["hist_pos"].sum()]],
           header="threshold  P  R  F1  F1_optimistic  n_flare_points",
           fmt=["%.2f", "%.3f", "%.3f", "%.3f", "%.3f", "%d"])
    np.savetxt("results/test_hist.dat",
            np.c_[EDGES[:-1].numpy(), test["hist_pos"].numpy(), test["hist_neg"].numpy()],
            header=f"logit_bin_start  n_flare_points  n_quiet_points   (threshold from validation = {val_thr:.2f})",
            fmt=["%.2f", "%d", "%d"])

    # Show a few cases of false positives and false negatives.
    plt.ioff()
    fig = plot_cases(test["fp_cases"][:6], val_thr, "Windows with false positives")
    if fig is not None:
        fig.savefig("fig/false_positives.pdf")
        fig.savefig("fig/false_positives.png")
        plt.close(fig)
    fig = plot_cases(test["fn_cases"][:6], val_thr, "Windows with false negatives")
    if fig is not None:
        fig.savefig("fig/false_negatives.pdf")
        fig.savefig("fig/false_negatives.png")
        plt.close(fig)
