"""Training and paired rollouts for binary student responses."""

import json
import time

import numpy as np
import torch

from .model.trajectory import CausalSeqGAN, Critic


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def batch(data, split, device):
    ids = data[split + "_idx"]
    return tuple(
        torch.as_tensor(
            data[k][ids], device=device, dtype=torch.long if k in ("A", "T") else torch.float32
        )
        for k in ("X", "A", "T", "Y", "M")
    )


@torch.no_grad()
def check(model, v):
    x, a, t, y, m = [w[:128] for w in v]
    j = a.shape[1] // 2
    q = model(x, a, t, y, m)[1]
    flipped = y.clone()
    flipped[:, j:] = 1 - y[:, j:]
    a2, t2, m2 = [w.clone() for w in (a, t, m)]
    for w in (a2, t2, m2):
        w[:, j + 1 :] = 0
    p = model(x, a2, t2, flipped, m2)[1]
    delta = float((p[:, : j + 1] - q[:, : j + 1]).abs().max())
    assert delta < 1.0e-5
    u = torch.rand_like(y)
    sim, fake, _ = model.simulate(x, a, t, u, observational=True)
    tf = model(x, a, t, fake, m)[1]
    error = float((sim - tf).abs().max())
    assert error < 2.0e-5, error
    do = model.simulate(x, a, t, u)[0]
    alt = model.simulate(x, a2, t2, u)[0]
    delta_do = float((do[:, : j + 1] - alt[:, : j + 1]).abs().max())
    assert delta_do < 1.0e-5
    return dict(prefix=delta, intervention_prefix=delta_do, replay_error=error)


def fit(
    data,
    seed,
    out,
    device,
    *,
    epochs=32,
    lr=0.025,
    adv=0.15,
    batchsize=1024,
    capture=True,
    last_epoch=False,
):
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    torch.manual_seed(seed)
    is_cuda = torch.device(device).type == "cuda"
    train = batch(data, "train", device)
    valid = batch(data, "val", device)
    x, a, t, y, mask = train
    dims = (x.shape[1], int(a.max()) + 1, int(t.max()) + 1)
    gen = CausalSeqGAN(*dims).to(device)
    disc = Critic(dims[-1]).to(device)
    rate = torch.tensor(lr, device=device)
    optimizer = torch.optim.AdamW(
        gen.parameters(), lr=rate, weight_decay=0.025, fused=is_cuda, capturable=is_cuda
    )
    critic = torch.optim.AdamW(disc.parameters(), lr=0.007, fused=is_cuda, capturable=is_cuda)
    history = []
    best = float("inf")

    def step(ix):
        xb, ab, tb, yb, mb = [v[ix] for v in train]
        loss, p, context = gen(xb, ab, tb, yb, mb)
        if adv > 0:
            d, g = disc(context, p, yb, mb)
            critic.zero_grad(set_to_none=True)
            d.backward()
            critic.step()
            loss = loss + adv * g
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 2.0)
        optimizer.step()

    graphs = {}
    stream = torch.cuda.Stream() if is_cuda else None
    for epoch in range(1, epochs + 1):
        gen.train()
        rate.fill_(lr * (0.05 + 0.475 * (1 + np.cos(np.pi * (epoch - 1) / epochs))))
        for ix in torch.randperm(len(x), device=device).split(batchsize):
            if not is_cuda:
                step(ix)
                continue
            if not capture or epoch == 1:
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    step(ix)
                torch.cuda.current_stream().wait_stream(stream)
                continue
            if len(ix) not in graphs:
                idx = ix.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    step(idx)
                graphs[len(ix)] = graph, idx
            graph, idx = graphs[len(ix)]
            idx.copy_(ix)
            graph.replay()
        gen.eval()
        with torch.no_grad():
            nll, p, _ = gen(*valid)
            brier = (((p - valid[3]) ** 2) * valid[4]).sum() / valid[4].sum()
            score = float(nll)
            assert np.isfinite(score)
            history.append(dict(epoch=epoch, nll=score, brier=float(brier)))
            if (not last_epoch and score < best) or (last_epoch and epoch == epochs):
                best = score
                state = {k: v.clone() for k, v in gen.state_dict().items()}
                chosen = epoch
        if epoch in (1, 10, 20, epochs):
            print(
                "epoch", epoch, history[-1], "s", round(time.perf_counter() - start, 2), flush=True
            )
    gen.load_state_dict(state)
    gen.eval()
    checks = check(gen, valid)
    torch.save(dict(model=state, dims=dims), out / "generator.pt")
    report = dict(
        seed=seed,
        lr=lr,
        adv=adv,
        epochs=epochs,
        chosen=chosen,
        val=history[chosen - 1],
        history=history,
        checks=checks,
        latent=gen.hidden.tolist(),
        transition=float(gen.mix.sigmoid().detach()),
        arm=gen.arm.weight.tolist(),
        write=gen.write.weight.flatten().tolist(),
        params=sum(p.numel() for p in gen.parameters()),
        sec=time.perf_counter() - start,
    )
    save(out / "fit.json", report)
    return gen


def reload_gen(folder, device):
    s = torch.load(folder / "generator.pt", map_location=device, weights_only=True)
    gen = CausalSeqGAN(*s["dims"]).to(device)
    state = s["model"]
    if s.get("variant", "transfer") != "transfer":
        raise ValueError("Unexpected checkpoint architecture")
    gen.load_state_dict(state)
    return gen.eval()


@torch.no_grad()
def simulate(gen, x, a, t, draws, seed, policy=None, obs=False, sample=False, latent=None):
    l = t.shape[1] if policy is None else 20
    idx = torch.arange(len(x), device=x.device).repeat(draws)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    u = torch.rand(len(idx), l, generator=rng, device=x.device)
    res, costs = [], []
    for start in range(0, len(idx), 32768):
        ids = idx[start : start + 32768]
        v = u[start : start + 32768]
        z = None if latent is None else latent[start : start + 32768, :l]
        prob, samp, cost = gen.simulate(
            x[ids], a[ids, :l], t[ids, :l], v, policy=policy, observational=obs, latent=z
        )
        res.append(samp if sample else prob)
        costs.append(cost.float())
    pred = torch.cat(res).reshape(draws, len(x), l).mean(0)
    costs = torch.cat(costs)
    if policy is not None:
        assert int(costs.max()) <= 10
    assert bool(((pred >= 0) & (pred <= 1)).all())
    return pred.cpu().numpy(), costs.reshape(draws, len(x)).mean(0).cpu().numpy()


@torch.no_grad()
def sample_states(gen, n, l, draws):
    device = gen.grid.device
    rng = torch.Generator(device=device).manual_seed(937141)
    u = torch.rand(draws, n, l, device=device, generator=rng)
    u[:, :, 0] = (u[:, :, 0] + torch.arange(draws, device=device)[:, None]) / draws
    u = u.flatten(0, 1)
    cdf = gen.transition().cumsum(-1)
    state = torch.searchsorted(gen.prior.cumsum(0), u[:, 0].contiguous()).clamp_max(
        len(gen.grid) - 1
    )
    path = [state]
    for j in range(1, l):
        state = (cdf[state] < u[:, j, None]).sum(1).clamp_max(len(gen.grid) - 1)
        path.append(state)
    return gen.grid[torch.stack(path, 1)]


def predict(gen, data, draws=20, times=(0, 5, 10), coupled=True):
    from scripts.revision.irt import fixed_paths

    device = gen.grid.device
    x, a, t = [
        torch.as_tensor(
            data[k][data["test_idx"]],
            device=device,
            dtype=(torch.float32 if k == "X" else torch.long),
        )
        for k in ("X", "A", "T")
    ]
    n, l = a.shape
    latent = sample_states(gen, n, l, draws) if coupled else None
    pulse = np.zeros((n, len(times), gen.actions, l), dtype="f")
    for j, k in enumerate(times):
        if not 0 <= k < l:
            raise ValueError("Pulse index outside the rollout")
        for arm in range(gen.actions):
            forced = t.clone()
            forced[:, k] = arm
            pr = simulate(gen, x, a, forced, draws, 23017, latent=latent)[0]
            pulse[:, j, arm, : l - k] = pr[:, k:]
    fixed = []
    for path in fixed_paths(l):
        forced = torch.tensor(path, device=device).expand(n, l)
        fixed.append(simulate(gen, x, a, forced, draws, 23017, latent=latent)[0])
    fixed = np.stack(fixed, 1)
    assert np.allclose(fixed[:, 0, :10], fixed[:, 3, :10], rtol=0, atol=1.0e-6)
    assert np.allclose(fixed[:, 1, :10], fixed[:, 2, :10], rtol=0, atol=1.0e-6)
    result = dict(pulse=pulse, fixed=fixed)
    if gen.actions == 3 and l >= 20:
        pairs = [simulate(gen, x, a, t, draws, 23017, policy=j, latent=latent) for j in range(4)]
        result.update(
            budget=np.stack([v for v, _ in pairs], 1), cost=np.stack([c for _, c in pairs], 1)
        )
    return result
