"""Deep-RL baselines re-implemented in PyTorch on the shared TraCI environment.

Design follows the original papers and the LibSignal benchmark defaults (Mei et al., 2022):
action = next green phase every Δ = 10 s (choosing the current phase extends it, a change
inserts the 5 s intergreen), DQN with experience replay and a target network.

  DQN        (LibSignal 'dqn'; IntelliLight-style): state = vehicles per incoming lane + phase;
             reward = - mean queue per lane.
  PressLight (Wei et al., KDD 2019): state = vehicles on 3 segments of each incoming lane,
             vehicles on outgoing lanes, phase; reward = - |intersection pressure|.
  FRAP       (Zheng et al., CIKM 2019): phase-competition network over movement demands;
             state = vehicles per movement + phase; reward = - queue length.
  MPLight    (Chen et al., AAAI 2020): FRAP network with pressure per movement as state and
             - pressure as reward.
FRAP/MPLight are generalised to arbitrary phases (phase = set of movements) as in MPLight;
with split phasing no two phases share a movement, so the relation embedding is constant.
"""
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tsc.env import APPROACHES, MOVES, PHASE_MOVES, MOVE_OUT, IN_LANES, OUT_LANES, LANE_LEN
from tsc.controllers.classic import Controller

torch.set_num_threads(1)
N_PHASES = 4


# ----------------------------------------------------------------------------- features
def phase_onehot(env):
    v = np.zeros(N_PHASES, np.float32); v[env.phase] = 1; return v


def obs_dqn(env):
    return np.concatenate([[env.lane_count(l) for l in IN_LANES], phase_onehot(env)]).astype(np.float32)


def obs_presslight(env):
    from tsc.env import traci
    seg = []
    for l in IN_LANES:
        s = [0, 0, 0]
        for v in env.lane_vehicles(l):
            d = LANE_LEN - traci.vehicle.getLanePosition(v)
            s[min(2, int(d // (LANE_LEN / 3)))] += 1
        seg += s
    out = [env.lane_count(l) for l in OUT_LANES]
    return np.concatenate([seg, out, phase_onehot(env)]).astype(np.float32)


def obs_frap(env):
    q = env.movement_counts()
    return np.concatenate([[env.phase], [q[m] for m in MOVES]]).astype(np.float32)


def obs_mplight(env):
    p = env.movement_pressure()
    return np.concatenate([[env.phase], [p[m] for m in MOVES]]).astype(np.float32)


def rew_queue(env):
    return -float(np.mean([env.lane_halting(l) for l in IN_LANES]))


def rew_pressure(env):
    inn = sum(env.lane_count(l) for l in IN_LANES)
    out = sum(env.lane_count(l) for l in OUT_LANES)
    return -abs(inn - out) / len(IN_LANES)


def rew_pressure_mv(env):
    return -abs(sum(env.movement_pressure().values())) / len(MOVES)


# ----------------------------------------------------------------------------- networks
class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=(64, 64)):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]; d = h
        layers.append(nn.Linear(d, n_out))
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


class FRAPNet(nn.Module):
    """Phase competition model (FRAP), following LibSignal's implementation."""
    def __init__(self, phase_moves, n_moves, demand_shape=1):
        super().__init__()
        self.n_ph = len(phase_moves)
        mask = torch.zeros(self.n_ph, n_moves)
        for k, mv in enumerate(phase_moves):
            for i in mv: mask[k, i] = 1.0
        self.register_buffer("phase_mask", mask)                     # (P, M)
        rel = torch.zeros(self.n_ph, self.n_ph - 1, dtype=torch.long)  # shared movements -> 1
        for i in range(self.n_ph):
            js = [j for j in range(self.n_ph) if j != i]
            for c, j in enumerate(js):
                rel[i, c] = int((mask[i] * mask[j]).sum() > 0)
        self.register_buffer("rel", rel)
        self.p = nn.Embedding(2, 4)
        self.d = nn.Linear(demand_shape, 4)
        self.lane_embedding = nn.Linear(8, 16)
        self.lane_conv = nn.Conv2d(32, 20, 1)
        self.relation_embedding = nn.Embedding(2, 4)
        self.relation_conv = nn.Conv2d(4, 20, 1)
        self.hidden = nn.Conv2d(20, 20, 1)
        self.merge = nn.Conv2d(20, 1, 1)

    def forward(self, x):
        B = x.shape[0]
        cur = x[:, 0].long()
        dem = x[:, 1:].unsqueeze(-1)                                   # (B, M, 1)
        active = self.phase_mask[cur].long()                           # (B, M) movements in current phase
        pe = torch.sigmoid(self.p(active))                             # (B, M, 4)
        de = torch.sigmoid(self.d(dem))                                # (B, M, 4)
        lane = F.relu(self.lane_embedding(torch.cat([pe, de], -1)))    # (B, M, 16)
        phase_rep = torch.einsum("pm,bmd->bpd", self.phase_mask, lane)  # (B, P, 16)
        pairs = []
        for i in range(self.n_ph):
            for j in range(self.n_ph):
                if i != j:
                    pairs.append(torch.cat([phase_rep[:, i], phase_rep[:, j]], -1))
        pr = torch.stack(pairs, 1).reshape(B, self.n_ph, self.n_ph - 1, 32).permute(0, 3, 1, 2)
        pr = F.relu(self.lane_conv(pr))
        rel = F.relu(self.relation_embedding(self.rel)).permute(2, 0, 1).unsqueeze(0)
        rel = F.relu(self.relation_conv(rel))
        h = F.relu(self.hidden(pr * rel))
        return self.merge(h).reshape(B, self.n_ph, self.n_ph - 1).sum(-1)


# ----------------------------------------------------------------------------- agent
SPECS = {
    "DQN": (obs_dqn, rew_queue, "mlp"),
    "PressLight": (obs_presslight, rew_pressure, "mlp"),
    "FRAP": (obs_frap, rew_queue, "frap"),
    "MPLight": (obs_mplight, rew_pressure_mv, "frap"),
}


class DRLAgent(Controller):
    def __init__(self, kind, delta=10, gamma=0.95, lr=1e-3, buffer=10000, batch=64,
                 target_every=200, seed=0):
        self.name = kind
        self.kind, self.delta, self.gamma, self.batch, self.target_every = kind, delta, gamma, batch, target_every
        self.obs_fn, self.rew_fn, arch = SPECS[kind]
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.n_obs = None
        self.arch = arch
        self.lr = lr
        self.memory = deque(maxlen=buffer)
        self.eps = 0.0
        self.training = False
        self.updates = 0
        self.q = None

    def _build(self, n_obs):
        moves_idx = [[MOVES.index(m) for m in PHASE_MOVES[k]] for k in range(N_PHASES)]
        mk = (lambda: FRAPNet(moves_idx, len(MOVES))) if self.arch == "frap" else (lambda: MLP(n_obs, N_PHASES))
        self.q, self.q_t = mk(), mk()
        self.q_t.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.lr)

    def reset(self, env):
        self.prev = None

    def act(self, o):
        if self.training and random.random() < self.eps:
            return random.randrange(N_PHASES)
        with torch.no_grad():
            return int(self.q(torch.as_tensor(o[None])).argmax(1).item())

    def decide(self, env):
        o = self.obs_fn(env)
        if self.q is None:
            self._build(len(o))
        if self.training and self.prev is not None:
            po, pa = self.prev
            self.memory.append((po, pa, self.rew_fn(env), o))
            self.learn()
        a = self.act(o)
        self.prev = (o, a)
        return a, self.delta

    def learn(self):
        if len(self.memory) < max(self.batch, 500):
            return
        b = random.sample(self.memory, self.batch)
        o = torch.as_tensor(np.stack([x[0] for x in b])); a = torch.as_tensor([x[1] for x in b])
        r = torch.as_tensor([x[2] for x in b], dtype=torch.float32); o2 = torch.as_tensor(np.stack([x[3] for x in b]))
        with torch.no_grad():
            tgt = r + self.gamma * self.q_t(o2).max(1).values
        qv = self.q(o).gather(1, a[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(qv, tgt)
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 5.0)
        self.opt.step()
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.q_t.load_state_dict(self.q.state_dict())

    def save(self, path):
        torch.save({"kind": self.kind, "state": self.q.state_dict()}, path)

    def load(self, path, env_obs_len):
        self._build(env_obs_len)
        self.q.load_state_dict(torch.load(path)["state"])
