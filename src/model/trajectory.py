"""Sequential Bernoulli generator with a filtered learner state and conditional critic."""

import torch
from torch import nn
from torch.nn import functional as F


def shift(a):
    return torch.cat((torch.zeros_like(a[:, :1]), a[:, :-1]), 1)


class CausalSeqGAN(nn.Module):
    """Filter naturally assigned actions and simulate externally imposed teaching policies."""

    def __init__(self, dx, items, actions):
        super().__init__()
        self.actions = actions
        self.dx = dx
        self.item = nn.Embedding(items, dx + 2)
        nn.init.normal_(self.item.weight, std=0.03)
        self.profile = nn.Linear(dx, 2)
        self.time_load = nn.Parameter(torch.zeros(2))
        self.ordered = actions > 2
        width = 1 if self.ordered else actions - 1
        self.assignment = nn.Linear(3, width, bias=False)
        self.inertia = nn.Parameter(torch.zeros(width))
        self.arm = nn.Embedding(actions, 3)
        nn.init.zeros_(self.arm.weight)
        self.act_response = nn.Parameter(torch.zeros(width))
        if self.ordered:
            self.gaps = nn.Parameter(torch.zeros(actions - 2))
        self.forget = nn.Parameter(torch.tensor(2.5))
        self.write = nn.Embedding(actions, 1)
        nn.init.zeros_(self.write.weight)
        self.read_feedback = nn.Parameter(torch.zeros(()))
        self.hidden = nn.Parameter(torch.tensor([0.45, -0.35]))
        self.mix = nn.Parameter(torch.tensor(-1.5))
        nodes = torch.linspace(-3.0, 3.0, 11)
        prior = (-0.5 * nodes.square()).softmax(0)
        edge = prior[:-1] * prior[1:] / (prior[:-1] + prior[1:])
        graph = torch.diag(edge, 1) + torch.diag(edge, -1)
        graph -= torch.diag(graph.sum(1))
        self.register_buffer("grid", nodes)
        self.register_buffer("prior", prior)
        self.register_buffer("move", graph / prior[:, None])
        self.register_buffer("identity", torch.eye(len(nodes)))
        self.register_buffer("order", torch.arange(1, actions).float())
        self.register_buffer("code", torch.eye(actions))
        self.sensitivity = nn.Embedding(actions, 1)
        nn.init.zeros_(self.sensitivity.weight)

    def transition(self):
        return self.identity + self.mix.sigmoid() * self.move

    def features(self, x, a, time):
        item = self.item(a)
        v = item[..., 2:]
        dot = (v * x[:, None, :]).sum(-1)
        s = self.profile(x)[:, None, :] + item[..., :2] + time[..., None] * self.time_load
        return v, dot, s[..., 0] + dot, s[..., 1]

    def effects(self, base, transfer, t):
        arm = self.arm(t)
        return base + transfer + arm[..., 0] + arm[..., 1] * base.tanh() + arm[..., 2] * transfer

    def amount(self, t, y, base):
        gain = self.write(t)[..., 0]
        gain = gain + self.sensitivity(t)[..., 0] * base.tanh()
        return gain + self.read_feedback * (y - 0.5)

    def assign(self, scores, slope):
        if self.ordered:
            cut = F.pad(F.softplus(self.gaps).cumsum(0), (1, 0))
            survival = (scores[..., None] + slope * self.grid[:, None] - cut).sigmoid()
            return F.pad(survival, (1, 0), value=1.0) - F.pad(survival, (0, 1))
        return F.pad(
            scores[..., None, :] + slope * self.grid[:, None] * self.order, (1, 0)
        ).softmax(-1)

    def emissions(self, x, a, t, y):
        _, l = a.shape
        time = torch.arange(l, device=a.device).float()[None, :] / 30.0
        v, dot, base, tendency = self.features(x, a, time)
        prev = shift(2 * y - 1)
        prev_t = shift(t.float())
        z = torch.stack([tendency, dot, prev], -1)
        assignment = self.assignment(z) + self.act_response + self.inertia * prev_t[..., None]
        transfer = torch.zeros_like(base)
        values = self.amount(t, y, base)[..., None] * v
        discount = self.forget.sigmoid() ** torch.arange(l, device=y.device)
        old = (
            shift((values / discount[None, :, None]).cumsum(1))
            * discount[None, :, None]
            / self.forget.sigmoid()
        )
        transfer = (v * old).sum(-1)
        logits = self.effects(base, transfer, t)
        slope = self.hidden
        yt = logits[..., None] + slope[0] * self.grid
        tt = self.assign(assignment, slope[1])
        action_weight = tt.gather(
            -1, t[:, :, None, None].expand(-1, -1, len(self.grid), 1)
        ).squeeze(-1)
        return action_weight, yt.sigmoid(), base, dot

    def forward(self, x, a, t, y, mask):
        action, prob, base, dot = self.emissions(x, a, t, y)
        trans = self.transition()
        alpha = self.prior.expand(len(x), -1)
        conditional = []
        evidence = []
        obs = torch.where(y[..., None] > 0.5, prob, 1 - prob)
        emission = action * obs
        for j in range(a.shape[1]):
            act = alpha * action[:, j]
            conditional.append((act * prob[:, j]).sum(1) / act.sum(1).clamp_min(1e-9))
            joint = alpha * emission[:, j]
            mass = joint.sum(1, keepdim=True).clamp_min(1e-9)
            evidence.append(mass.log())
            alpha = (joint / mass) @ trans
        p = torch.stack(conditional, 1)
        loss = -(torch.cat(evidence, 1) * mask).sum() / mask.sum().clamp_min(1.0)
        context = torch.cat(
            (
                self.code[t],
                torch.stack((base.detach(), dot.detach(), shift(y), shift(t.float())), 2),
            ),
            2,
        )
        return loss, p, context

    @torch.no_grad()
    def simulate(self, x, a, t, uniform, policy=None, observational=False, latent=None):
        n, l = a.shape
        v, dot, base, tendency = self.features(
            x, a, torch.arange(l, device=a.device).float()[None, :] / 30.0
        )
        trans = self.transition()
        belief = self.prior.expand(n, -1)
        state = x.new_zeros(x.shape)
        slope = self.hidden
        prev = x.new_zeros(n)
        prev_t = x.new_zeros(n)
        if policy is not None and (self.actions != 3 or policy not in range(4)):
            raise ValueError("Budget policies require three ordered actions and index 0 to 3")
        left = torch.full((n,), 10, dtype=torch.long, device=x.device)
        errors = torch.zeros_like(left)
        cost = torch.zeros_like(left)
        ps, ys = [], []
        for j in range(l):
            if policy is None:
                act = t[:, j]
            else:
                if policy < 2:
                    requested = torch.full_like(left, int((j < 10) == (policy == 0)))
                else:
                    requested = errors.clamp(max=policy - 1)
                act = torch.minimum(requested, left)
                left = left - act
                cost = cost + act
            if observational:
                raw = self.assignment(torch.stack([tendency[:, j], dot[:, j], prev], 1))
                scores = raw + self.act_response + self.inertia * prev_t[:, None]
                ta = self.assign(scores, slope[1])
                lik = ta.gather(-1, act[:, None, None].expand(-1, len(self.grid), 1)).squeeze(-1)
                belief = belief * lik
                belief = belief / belief.sum(1, keepdim=True).clamp_min(1e-9)
            transfer = (v[:, j] * state).sum(-1)
            logits = self.effects(base[:, j], transfer, act)
            if latent is None:
                prob = (logits[:, None] + slope[0] * self.grid).sigmoid()
                p = (belief * prob).sum(1)
            else:
                assert not observational
                p = (logits + slope[0] * latent[:, j]).sigmoid()
            y = (uniform[:, j] < p).float()
            ps.append(p)
            ys.append(y)
            if latent is None:
                belief = belief * torch.where(y[:, None] > 0.5, prob, 1 - prob)
                belief = (belief / belief.sum(1, keepdim=True).clamp_min(1e-9)) @ trans
            amount = self.amount(act, y, base[:, j])[:, None]
            state = self.forget.sigmoid() * state + amount * v[:, j]
            if policy is not None:
                errors = (errors + 1) * (y == 0)
            prev, prev_t = 2 * y - 1, act.float()
        return torch.stack(ps, 1), torch.stack(ys, 1), cost


class Critic(nn.Module):
    """Conditional least-squares discriminator, enumerating both Bernoulli endpoints."""

    def __init__(self, actions):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(actions + 4, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, context, p, y, mask):
        logits = self.net(context)
        real = logits.gather(-1, y.long().unsqueeze(-1)).squeeze(-1)
        fake = torch.stack([1 - p, p], -1)
        den = mask.sum().clamp_min(1.0)
        d = (real - 1).square() + (fake.detach() * logits.square()).sum(-1)
        g = (fake * (logits.detach() - 1).square()).sum(-1)
        return (d * mask).sum() / den, (g * mask).sum() / den
