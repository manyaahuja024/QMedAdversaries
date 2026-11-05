import copy, time
import numpy as np
import torch
import torch.nn.functional as F
from src.training.evaluation import predict_logits


def _weighted_loss(logits, y, w):
    # exactly the specified objective  L = -(1/N) sum_i w_{y_i} log p(y_i|x_i)
    # (note: F.cross_entropy(weight=..) default would divide by sum of weights instead of N)
    return F.cross_entropy(logits, y, weight=w, reduction="none").mean()


def train_model(model, data, tcfg, cw, device, seed, log=print):
    model.to(device)
    xtr, ytr = torch.tensor(data.train.x()), torch.tensor(data.train.y)
    xva, yva = torch.tensor(data.val.x()), torch.tensor(data.val.y)
    cw = cw.to(device); params = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.Adam if tcfg["optimizer"] == "adam" else torch.optim.AdamW)(
        params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3) if tcfg.get("plateau_scheduler") else None
    g = torch.Generator().manual_seed(seed); bs = tcfg["batch_size"]
    best, best_state, best_epoch, bad, hist = float("inf"), None, 0, 0, []
    t0 = time.perf_counter()
    for ep in range(1, tcfg["max_epochs"] + 1):
        model.train(); perm = torch.randperm(len(xtr), generator=g); tl, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue                         # BatchNorm needs >1 sample
            xb, yb = xtr[idx].to(device), ytr[idx].to(device)
            loss = _weighted_loss(model(xb), yb, cw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tl += loss.item() * len(idx); n += len(idx)
        lv = predict_logits(model, xva.numpy(), device)
        vloss = float(_weighted_loss(lv, yva, cw.cpu())); vacc = float((lv.argmax(1) == yva).float().mean())
        hist.append(dict(epoch=ep, train_loss=tl / max(n, 1), val_weighted_loss=vloss, val_acc=vacc,
                         lr=opt.param_groups[0]["lr"], elapsed_s=time.perf_counter() - t0))
        if sched: sched.step(vloss)
        if vloss < best - 1e-6:
            best, best_epoch, bad = vloss, ep, 0; best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        log(f"    ep{ep:02d} train={tl/max(n,1):.4f} val_wl={vloss:.4f} val_acc={vacc:.3f}{' *' if bad == 0 else ''}")
        if bad >= tcfg["patience"]: break
    last_state = copy.deepcopy(model.state_dict()); model.load_state_dict(best_state)
    return dict(best_epoch=best_epoch, best_val_loss=best, epochs_run=len(hist), train_time_s=time.perf_counter() - t0,
                history=hist), best_state, last_state
