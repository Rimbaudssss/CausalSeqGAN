"""Out-of-fold behaviour estimates and supported short-window targets."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


class Behaviour(nn.Module):
    def __init__(self, d, na, nt):
        super().__init__()
        self.a = nn.Embedding(na, 16)
        self.t = nn.Embedding(nt + 1, 4)
        self.rnn = nn.GRU(d + 22, 32, batch_first=True)
        self.head = nn.Linear(32, nt)

    def forward(self, x, a, t, y, m, lag):
        prev_t = F.pad(t + 1, (1, 0))[:, : a.shape[1]]
        history = torch.stack([F.pad(v, (lag, 0))[:, : a.shape[1]] for v in (y, m)], dim=-1)
        features = torch.cat(
            (x[:, None].expand(-1, a.shape[1], -1), self.a(a), self.t(prev_t), history), dim=-1
        )
        return self.head(self.rnn(features)[0])


def sustained(t, y, m, prop, length, params, groups=None):
    rows = []
    windows = {}
    for start in range(t.shape[1] - length + 1):
        for arm in range(prop.shape[-1]):
            ok = np.ones(len(y), bool)
            prob = np.ones(len(y))
            targets = []
            for j in range(start, start + length):
                ok &= (m[:, j] > 0) & (t[:, j] == arm)
                prob *= prop[:, j, arm]
                raw = 1 / np.maximum(prob[ok], 1e-15)
                w = np.minimum(raw, params["clip"])
                ess = w.sum() ** 2 / (w @ w) if ok.any() else 0.0
                target = np.average(y[ok, j], weights=w) if ok.any() else None
                grouped = w
                if groups is not None:
                    _, ix = np.unique(groups[ok], return_inverse=True)
                    grouped = np.bincount(ix, weights=w)
                cluster_ess = grouped.sum() ** 2 / (grouped @ grouped) if ok.any() else 0.0
                valid = len(grouped) >= params["min_arm"] and cluster_ess >= params["min_ess"]
                rows.append(
                    dict(
                        start=start,
                        arm=arm,
                        end=j,
                        matched=int(ok.sum()),
                        students=len(grouped),
                        student_ess=cluster_ess,
                        ess=ess,
                        target=target,
                        supported=valid,
                        clipped=int((raw > w).sum()),
                    )
                )
                if valid:
                    targets.append(float(target))
            if len(targets) == length:
                windows.setdefault(start, {})[arm] = targets
    return windows, pd.DataFrame(rows)


def build(data, cfg, out, device):
    params = cfg["history_reference"]
    train, test = data["train_idx"], data["test_idx"]
    # All outcome arrays used for estimation come from training students.
    lag = 2 if data["name"] in ("assist09", "statics") else 1
    if data["name"] == "oulad":
        lag = data["A"].shape[1]
    nt = int(data["T"].max() + 1)

    def tensors(idx):
        return tuple(
            torch.as_tensor(
                data[k][idx], dtype=torch.long if k in ("A", "T") else torch.float32, device=device
            )
            for k in ("X", "A", "T", "Y", "M")
        )

    training = tensors(train)
    testing = tensors(test) if nt == 3 else None
    shape = (data["A"].shape[1], nt)
    fitted = np.full((len(train), *shape), np.nan, dtype="f")
    external = np.zeros((len(test), *shape), dtype="f")
    rng = np.random.default_rng(cfg["split_seed"])
    group = data["learner_group"][train]
    groups = rng.permutation(np.unique(group))
    folds = np.empty(len(train), int)
    for fold, held in enumerate(np.array_split(groups, params["folds"])):
        torch.manual_seed(cfg["split_seed"] + fold)
        hold = np.isin(group, held)
        folds[hold] = fold
        model = Behaviour(data["X"].shape[1], int(data["A"].max() + 1), nt).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.004)
        for _ in range(params["epochs"]):
            for batch in chunks(rng.permutation(np.flatnonzero(~hold)), 512):
                X, A, T, Y, M = [v[batch] for v in training]
                logits = model(X, A, T, Y, M, lag)
                loss = F.cross_entropy(logits.transpose(1, 2), T, reduction="none")
                opt.zero_grad()
                ((loss * M).sum() / M.sum().clamp(min=1)).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            for batch in chunks(np.flatnonzero(hold), 1024):
                fitted[batch] = model(*(v[batch] for v in training), lag).softmax(-1).cpu().numpy()
            if testing is not None:
                for batch in chunks(np.arange(len(test)), 1024):
                    external[batch] += (
                        model(*(v[batch] for v in testing), lag).softmax(-1).cpu().numpy()
                        / params["folds"]
                    )
    assert np.isfinite(fitted).all()
    np.savez(out / "propensity.npz", train_oof=fitted, test=external if nt == 3 else [], fold=folds)
    length = 1 if data["name"] in cfg["obs"] else 2
    windows, rows = sustained(
        *(data[k][train] for k in ("T", "Y", "M")), fitted, length, params, group
    )
    rows.to_csv(out / "alignment.csv", index=False)
    return windows, external


def chunks(indices, size):
    for start in range(0, len(indices), size):
        yield indices[start : start + size]
