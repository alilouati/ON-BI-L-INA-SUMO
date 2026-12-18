"""Deep-RL baselines on the multi-agent networks (Paper B). All agents share one set of parameters
(as in MPLight), so a policy trained on the corridor also runs on the 2x3 grid.

  IDQN, PressLight, FRAP, MPLight : Paper A agents (tsc/drl/agents.py), independent per intersection.
  CoLight (Wei et al., CIKM 2019)   : DQN whose Q-network embeds the observations of the intersection
                                       and its (up to 4) neighbours and mixes them with multi-head
                                       graph attention; reward = - queue length.
  MA2C (Chu et al., IEEE T-ITS 2020): advantage actor-critic per agent; state = own lane counts and
                                       waits + neighbours' lane counts (spatially discounted, alpha) +
                                       neighbours' last policies (fingerprints); reward = own reward +
                                       alpha * neighbours' rewards. MLP instead of the original LSTM.
Action = next phase every 10 s (change -> 5 s intergreen), as in Paper A.
"""
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tsc.drl.agents import DRLAgent, SPECS, MLP, FRAPNet, N_PHASES
from manet.env import APPROACHES

torch.set_num_threads(1)
IN = [f"{a}_in_{l}" for a in APPROACHES for l in (0, 1)]


def lane_counts(env):
    return np.array([env.lane_count(l) for l in IN], np.float32)


def queue(env):
    return float(sum(env.lane_halting(l) for l in IN))


def wait(env):
    return float(sum(env.lane_wait(l) for l in IN))


def phase1h(env):
    v = np.zeros(N_PHASES, np.float32); v[env.phase] = 1; return v


# ------------------------------------------------------------------------------- shared independent
class Handle:
    """Per-intersection view of a shared learner (keeps that intersection's previous transition)."""
    def __init__(self, core, J):
        self.core, self.J, self.name = core, J, core.name
    def reset(self, env): self.prev = None
    def decide(self, env): return self.core.decide_for(self, env)


class SharedIndependent(DRLAgent):
    def decide_for(self, h, env):
        o = self.obs_fn(env)
        if self.q is None: self._build(len(o))
        if self.training and h.prev is not None:
            po, pa = h.prev
            self.memory.append((po, pa, self.rew_fn(env), o)); self.learn()
        a = self.act(o); h.prev = (o, a)
        return a, self.delta


# ------------------------------------------------------------------------------- CoLight
OBS = 8 + N_PHASES


def node_obs(env):
    return np.concatenate([lane_counts(env) / 20.0, phase1h(env)]).astype(np.float32)


def colight_obs(menv, J):
    ag = menv.agents[J]
    x = np.zeros((5, OBS), np.float32); m = np.zeros(5, np.float32)
    x[0] = node_obs(ag); m[0] = 1
    for i, a in enumerate(APPROACHES):
        if a in ag.neigh:
            x[i + 1] = node_obs(menv.agents[ag.neigh[a]]); m[i + 1] = 1
    return np.concatenate([x.ravel(), m])


class CoLightNet(nn.Module):
    def __init__(self, d=32, heads=4):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(OBS, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, N_PHASES))
    def forward(self, z):
        B = z.shape[0]
        x = z[:, :5 * OBS].reshape(B, 5, OBS); m = z[:, 5 * OBS:]
        h = self.emb(x)
        a, _ = self.att(h[:, :1], h, h, key_padding_mask=(m < 0.5))
        return self.out(torch.cat([h[:, 0], a[:, 0]], -1))


class CoLight(DRLAgent):
    def __init__(self, seed=0, **kw):
        SPECS["CoLight"] = (None, None, "colight")
        super().__init__("CoLight", seed=seed, **kw)
    def _build(self, n_obs):
        self.q, self.q_t = CoLightNet(), CoLightNet()
        self.q_t.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.lr)
    def decide_for(self, h, env):
        o = colight_obs(env.menv, h.J)
        if self.q is None: self._build(len(o))
        if self.training and h.prev is not None:
            po, pa = h.prev
            self.memory.append((po, pa, -queue(env) / 8.0, o)); self.learn()
        a = self.act(o); h.prev = (o, a)
        return a, self.delta


# ------------------------------------------------------------------------------- MA2C
ALPHA = 0.75


def ma2c_obs(menv, J, fp):
    ag = menv.agents[J]
    parts = [lane_counts(ag) / 20.0, np.array([ag.lane_wait(l) for l in IN], np.float32) / 100.0, phase1h(ag)]
    for a in APPROACHES:
        if a in ag.neigh:
            K = ag.neigh[a]
            parts += [ALPHA * lane_counts(menv.agents[K]) / 20.0, fp.get(K, np.full(N_PHASES, 0.25, np.float32))]
        else:
            parts += [np.zeros(8, np.float32), np.zeros(N_PHASES, np.float32)]
    return np.concatenate(parts).astype(np.float32)


class MA2C:
    def __init__(self, seed=0, delta=10, gamma=0.99, lr=5e-4, n_steps=8, ent=0.01):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.name, self.delta, self.gamma, self.n, self.ent = "MA2C", delta, gamma, n_steps, ent
        n_obs = 8 + 8 + N_PHASES + 4 * (8 + N_PHASES)
        self.pi, self.v = MLP(n_obs, N_PHASES, (128, 64)), MLP(n_obs, 1, (128, 64))
        self.opt = torch.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()), lr=lr)
        self.training, self.fp, self.traj = False, {}, {}
    def reset_episode(self): self.fp, self.traj = {}, {}
    def reward(self, env, J):
        ag = env.menv.agents[J]
        r = -(queue(ag) + 0.2 * wait(ag) / 60.0)
        for K in ag.neigh.values():
            nb = env.menv.agents[K]
            r += ALPHA * -(queue(nb) + 0.2 * wait(nb) / 60.0)
        return r / 10.0
    def decide_for(self, h, env):
        o = ma2c_obs(env.menv, h.J, self.fp)
        with torch.no_grad():
            p = F.softmax(self.pi(torch.as_tensor(o[None])), -1)[0].numpy()
        a = int(np.random.choice(N_PHASES, p=p)) if self.training else int(p.argmax())
        self.fp[h.J] = p.astype(np.float32)
        if self.training:
            tr = self.traj.setdefault(h.J, [])
            if tr and tr[-1][2] is None:
                tr[-1][2] = self.reward(env, h.J)
            tr.append([o, a, None])
            if len(tr) > self.n:
                self.update(tr[:-1], o); self.traj[h.J] = tr[-1:]
        return a, self.delta
    def update(self, tr, o_last):
        O = torch.as_tensor(np.stack([t[0] for t in tr])); A = torch.as_tensor([t[1] for t in tr])
        R = [t[2] for t in tr]
        with torch.no_grad():
            g = float(self.v(torch.as_tensor(o_last[None]))[0, 0])
        ret = []
        for r in reversed(R):
            g = r + self.gamma * g; ret.append(g)
        ret = torch.as_tensor(ret[::-1], dtype=torch.float32)
        V = self.v(O)[:, 0]
        logp = F.log_softmax(self.pi(O), -1)
        adv = (ret - V).detach()
        loss = -(logp.gather(1, A[:, None])[:, 0] * adv).mean() + 0.5 * F.mse_loss(V, ret) \
               + self.ent * (logp.exp() * logp).sum(-1).mean()
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(list(self.pi.parameters()) + list(self.v.parameters()), 5.0)
        self.opt.step()
    def save(self, path): torch.save({"pi": self.pi.state_dict(), "v": self.v.state_dict()}, path)
    def load(self, path):
        d = torch.load(path); self.pi.load_state_dict(d["pi"]); self.v.load_state_dict(d["v"])


def make(kind, seed=0):
    if kind == "CoLight": return CoLight(seed=seed)
    if kind == "MA2C": return MA2C(seed=seed)
    k = {"IDQN": "DQN"}.get(kind, kind)
    ag = SharedIndependent(k, seed=seed); ag.name = kind
    return ag


def factory(core):
    f = lambda J, env: Handle(core, J)
    f.name = core.name
    return f
