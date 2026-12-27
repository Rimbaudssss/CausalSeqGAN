"""Probe action information in pre-action states and test the coupled GRU prefix."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .fit import tensors, write
from .reference import chunks


@torch.no_grad()
def states(model, data, indices, device, seed, limit=60000):
    # Sample valid positions before unrolling so long logs cannot exhaust host memory.
    rows, step = np.nonzero(data["M"][indices] > 0)
    if not len(rows):
        raise ValueError("No valid probe positions")
    if len(rows) > limit:
        keep = np.sort(np.random.default_rng(seed).choice(len(rows), limit, replace=False))
        rows, step = rows[keep], step[keep]
    selected, local = np.unique(rows, return_inverse=True)
    features = []
    for sub in chunks(np.arange(len(selected)), 512):
        ids = indices[selected[sub]]
        x, a, t, y, m = tensors(data, ids, device)
        eps = torch.randn(*t.shape, model.cfg.d_eps, device=device)
        if data["name"] in ("oulad", "assist09", "statics"):
            ro = model.rollout(x=x, a=a, t_obs=t, mask=m, eps=eps, stochastic_y=False)
        else:
            ro = model.teacher_forcing(x=x, a=a, t=t, y=y, mask=m, eps=eps)
        sl = slice(*np.searchsorted(local, [sub[0], sub[-1] + 1]))
        i = torch.as_tensor(local[sl] - sub[0], device=device)
        k = torch.as_tensor(step[sl], device=device)
        features.append(ro["k"][i, k].cpu().numpy())
    return np.concatenate(features), data["T"][indices[rows], step].astype(int)


def probe(x, y, xt, yt, n_actions):
    if x.shape[1] == 0:
        return {"status": "absent"}
    if not np.array_equal(np.unique(y), np.arange(n_actions)):
        return {"status": "missing_train_action"}
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=1.0, max_iter=500).fit(scaler.transform(x), y)
    pred = clf.predict_proba(scaler.transform(xt))
    auc = None
    if len(np.unique(yt)) == n_actions:
        auc = float(
            roc_auc_score(
                yt, pred[:, 1] if n_actions == 2 else pred, multi_class="ovr", average="macro"
            )
        )
    return dict(
        status="ok" if auc is not None else "missing_test_action",
        width=x.shape[1],
        auc=auc,
        accuracy=float(np.mean(pred.argmax(1) == yt)),
        log_loss=float(log_loss(yt, pred, labels=clf.classes_)),
    )


@torch.enable_grad()
def prefix_checks(model, data, device):
    ids = np.asarray(data["test_idx"])[:128]
    x, a, t, _, m = tensors(data, ids, device)
    eps = torch.randn(*t.shape, model.cfg.d_eps, device=device)
    steps = t.shape[1]
    starts = [0, 5, 10, 20] if steps > 20 else np.unique(np.linspace(0, steps - 1, 4, dtype=int))
    params = [p for p in model.parameters() if p.requires_grad]
    rows = {}
    for mode in ("train", "eval"):
        model.train(mode == "train")
        for k in starts:
            k = int(k)
            use = m[:, k].bool()
            if not bool(use.any()):
                raise ValueError("Missing intervention opportunities for prefix check")
            kwargs = dict(
                x=x[use], a=a[use], t_obs=t[use], mask=m[use], eps=eps[use], stochastic_y=False
            )
            factual = model.rollout(**kwargs)["k"]
            changed = (t[use, k] + 1) % model.cfg.t_vocab_size
            counter = model.rollout(**kwargs, do_t={k: changed})["k"]
            # K_k is the state available immediately before T_k, including K_0 when k=0.
            delta = factual[:, : k + 1] - counter[:, : k + 1]
            loss = delta.square().mean()
            grad = torch.autograd.grad(loss, params, allow_unused=True)
            norm = (
                torch.stack([g.detach().square().sum() for g in grad if g is not None]).sum().sqrt()
            )
            positive = (factual[:, k + 1] - counter[:, k + 1]).detach().abs()
            rows[f"{mode}_t{k}"] = dict(
                n=int(use.sum()),
                prefix_loss=float(loss.detach()),
                max_state_difference=float(delta.detach().abs().max()),
                gradient_norm=float(norm),
                next_state_difference=float(positive.mean()),
                next_state_changed_fraction=float((positive.amax(1) > 0).float().mean()),
            )
    return rows


def evaluate(model, data, device, out, seed, check_prefix=False):
    train, test = (np.asarray(data[key]) for key in ("train_idx", "test_idx"))
    groups = data.get("learner_group", np.arange(len(data["T"])))
    if np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("Probe students appear on both sides of split")
    training = model.training
    device = torch.device(device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices), threadpool_limits(limits=2):
            torch.manual_seed(371_059 + int(seed))
            x, y = states(model, data, train, device, 371_060)
            xt, yt = states(model, data, test, device, 371_061)
            n = model.cfg.t_vocab_size
            cut = model.d_k_c
            result = dict(
                n_train=len(y),
                n_test=len(yt),
                actions=n,
                train_counts=np.bincount(y, minlength=n).tolist(),
                test_counts=np.bincount(yt, minlength=n).tolist(),
                history="model" if data["name"] in ("oulad", "assist09", "statics") else "observed",
                k_c=probe(x[:, :cut], y, xt[:, :cut], yt, n),
                k_s=probe(x[:, cut:], y, xt[:, cut:], yt, n),
            )
            if check_prefix:
                result["prefix"] = prefix_checks(model, data, device)
    finally:
        model.train(training)
    write(out / "probes.json", result)
    return result
