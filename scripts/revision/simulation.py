"""An action is taken before each binary response. Only the realised past is available."""

import numpy as np
import torch

from src.data import SequenceBatch
from src.eval.dr_eval import _predict_factual
from src.model.causalseqgan import CausalSeqGAN

from .fit import tensors
from .irt import fixed_paths
from .reference import chunks


class Budget:
    def __init__(self, policy):
        self.policy = policy
        self.left = None

    def act(self, state, *, t_index, x, a_t, prev_y):
        if self.left is None:
            self.left = torch.full((len(x),), 10, dtype=torch.long, device=x.device)
            self.errors = torch.zeros_like(self.left)
        if t_index:
            self.errors = (self.errors + 1) * (prev_y.flatten() == 0)
        if self.policy in (0, 1):
            action = torch.full_like(self.left, int((t_index < 10) == (self.policy == 0)))
        else:
            action = self.errors.clamp(max=self.policy - 1)
        action = torch.minimum(action, self.left)
        self.left = self.left - action
        return action


@torch.no_grad()
def simulate(
    wrapper, data, ids, device, draws, seed, *, causal=True, policy=None, forced=None, sample=False
):
    diffusion = wrapper.name == "diffusion"
    if diffusion and policy is not None:
        raise ValueError("Diffusion cannot update actions from past responses")
    if sample and draws != 1:
        raise ValueError("A sample requires exactly one draw")
    torch.manual_seed(seed)
    length = data["A"].shape[1] if policy is None else 20
    all_preds = []
    costs = []
    model = wrapper.model
    # Every arm sees the same block sizes, random seed and MC draw order.
    indices = np.tile(np.arange(len(ids)), draws)
    for pos in chunks(indices, 1024 if diffusion else 4096):
        rows = ids[pos]
        x = torch.as_tensor(data["X"][rows], dtype=torch.float32, device=device)
        a = torch.as_tensor(data["A"][rows, :length], dtype=torch.long, device=device)
        m = torch.as_tensor(data["M"][rows, :length], dtype=torch.float32, device=device)
        t = None
        if policy is None:
            actions = data["T"][rows] if forced is None else forced[pos]
            t = torch.as_tensor(actions, dtype=torch.long, device=device)
        kwargs = {"causal_only": causal} if isinstance(model, CausalSeqGAN) else {}
        result = model.rollout(
            x=x,
            a=a,
            mask=m,
            t_obs=t,
            policy=Budget(policy) if policy is not None else None,
            stochastic_y=sample or not diffusion,
            **kwargs,
        )
        pred = result["y"] if diffusion or sample else result["y_logits"].sigmoid()
        all_preds.append(pred.reshape(len(rows), length).cpu().numpy())
        costs.append(result["t"].sum(dim=1).cpu().numpy())
    cost = np.concatenate(costs)
    if policy is not None and np.any(cost > 10):
        raise ValueError("Policy exceeded its budget")
    pred = np.concatenate(all_preds).reshape(draws, len(ids), length).mean(0)
    if not (np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1):
        raise ValueError("Invalid response probabilities")
    return pred, cost.reshape(draws, len(ids)).mean(0)


@torch.no_grad()
def factual(wrapper, data, device, draws):
    if wrapper.name == "diffusion":
        return None
    ids = np.arange(len(data["X"]))
    if data["name"] == "oulad":
        return simulate(wrapper, data, ids, device, draws, 8000, causal=False)[0]
    outputs = []
    for i, batch in enumerate(chunks(ids, 1024)):
        values = tensors(data, batch, device)
        length = values[1].shape[1]
        p = _predict_factual(wrapper, SequenceBatch(*values), horizon=length - 1)
        if i == 0:
            x, a, t, y, m = values
            j = length // 2
            changed = y.clone()
            changed[:, j:] = 1 - changed[:, j:]
            alt = _predict_factual(wrapper, SequenceBatch(x, a, t, changed, m), horizon=length - 1)
            torch.testing.assert_close(p[:, : j + 1], alt[:, : j + 1], rtol=1e-5, atol=1e-6)
        outputs.append(p.cpu().numpy())
    return np.concatenate(outputs)


def oracle_predictions(wrapper, data, cfg, device):
    ids = data["test_idx"]
    observed = data["T"][ids]
    nt = int(data["T"].max() + 1)
    n, length = observed.shape

    def run(**kwargs):
        return simulate(wrapper, data, ids, device, cfg["draws"], 23017, **kwargs)

    pulse = np.zeros((n, len(cfg["t0"]), nt, length), dtype="f")
    for i, t0 in enumerate(cfg["t0"]):
        for arm in range(nt):
            forced = observed.copy()
            forced[:, t0] = arm
            p, _ = run(forced=forced)
            pulse[:, i, arm, : length - t0] = p[:, t0:]
    fixed = [run(forced=np.broadcast_to(seq, observed.shape))[0] for seq in fixed_paths(length)]
    result = {"pulse": pulse, "fixed": np.stack(fixed, axis=1)}
    if wrapper.name == "diffusion":
        # Joint denoising is not causal. Never provide assignments past the decision horizon.
        for k in cfg["horizons"]:
            if k >= length:
                continue
            shorter = {**data, "A": data["A"][:, :k]}
            unique = {}
            slices = []
            for seq in fixed_paths(k):
                signature = tuple(seq)
                if signature not in unique:
                    unique[signature] = simulate(
                        wrapper,
                        shorter,
                        ids,
                        device,
                        cfg["draws"],
                        23017,
                        forced=np.broadcast_to(seq, (n, k)),
                    )[0]
                slices.append(unique[signature])
            result[f"fixed_{k}"] = np.stack(slices, axis=1)
    if nt == 3 and wrapper.name != "diffusion":
        budget = [run(policy=j) for j in range(4)]
        result["budget"] = np.stack([p for p, c in budget], axis=1)
        result["cost"] = np.stack([c for p, c in budget], axis=1)
    return result
