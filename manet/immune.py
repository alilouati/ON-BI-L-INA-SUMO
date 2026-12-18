"""Multi-agent immune network model (Paper B).

Agent i holds an immune memory (pool) of N antibodies. Antigen of agent i:
    g_i = (QL_i[4], QD_i[4], P, rho_i[4]),  rho_i[d] = occupancy of the link from i to its neighbour on side d,
reported by that neighbour. Communication mask z_i[d] in {0,1}: agent i listens to the neighbour on side d.
  * affinity  d(g, Ab) = eq. (6) + W_RHO * sum_d z_i[d] |rho[d] - rho_Ab[d]|
  * detection  disturbance if some lane queue >= theta1 or a listened neighbour reports rho > theta_rho
               (neighbour co-stimulation)
  * response   strategy of argmax_y [s_y + sum_x m_xy - sum_x p_xy] over activated antibodies (Paper A eq. 2),
               default response ACT90 otherwise
  * co-suppression  while a strategy runs, phases feeding a link that a listened neighbour reports as
               congested are suppressed (manet.controllers.guard)
"""
import json
from pathlib import Path
import numpy as np
from bilina.network import Net, link_weights
from bilina.strategies import library, EPOCH
from manet.controllers import Guarded, guard, THETA_RHO
from manet.env import APPROACHES
from manet.pool import W_QL, W_QD, W_P, W_RHO, OUT

THETA1 = 12


def load_pools(path=OUT / "pools.json", stats=OUT / "rl_stats.json"):
    P = json.loads(Path(path).read_text())
    S = json.loads(Path(stats).read_text()) if Path(stats).exists() else {}
    pools = {}
    for J, d in P.items():
        A = d["antibodies"]
        n = len(A)
        p = {k: np.array([a[k] for a in A], float) for k in ("QL", "QD", "P", "rho")}
        p["strategy"] = np.array([a["strategy"] for a in A])
        p["theta2"], p["default"] = d["theta2"], d["default"]
        s = S.get(J)
        p["R"], p["Pen"], p["NB"] = ((np.array(s["R"]), np.array(s["P"]), np.array(s["NB"])) if s
                                     else (np.zeros(n), np.zeros(n), np.zeros((n, n))))
        p["M"], p["S"] = link_weights(p) if p["NB"].any() else (np.zeros((n, n)), np.zeros((n, n)))
        pools[J] = p
    return pools


def distances(pool, QL, QD, P, rho, mask):
    """(M,) states x (N,) antibodies -> (M,N)"""
    QL, QD, rho = np.atleast_2d(QL), np.atleast_2d(QD), np.atleast_2d(rho)
    P = np.atleast_1d(P)
    m = np.asarray(mask, float)
    return (W_QL * np.abs(QL[:, None] - pool["QL"][None]).sum(-1) + W_QD * np.abs(QD[:, None] - pool["QD"][None]).sum(-1)
            + W_P * np.abs(P[:, None] - pool["P"][None])
            + W_RHO * (m[None, None] * np.abs(rho[:, None] - pool["rho"][None])).sum(-1))


def similarity(d, th):
    return np.where(d <= th, 1.0 - d / th, 0.0)


def disturbed(QL, rho, mask):
    QL, rho = np.atleast_2d(QL), np.atleast_2d(rho)
    return (QL.max(1) >= THETA1) | ((np.asarray(mask, bool)[None] & (rho > THETA_RHO)).any(1))


class AgentScorer:
    """F1 of agent i: mean normalised replay outcome of the response the network selects at each of the
    agent's saved states (1 = best strategy at that state). One instance per communication mask."""
    def __init__(self, pool, table, mask, eps=1e-9):
        self.pool, self.N, self.mask = pool, len(pool["P"]), np.asarray(mask, bool)
        QL, QD, P, rho = (np.array(table[k], float) for k in ("QL", "QD", "P", "rho"))
        self.sim = similarity(distances(pool, QL, QD, P, rho, self.mask), pool["theta2"])
        self.dist = disturbed(QL, rho, self.mask)
        c = np.array(table["cost"])
        lo, hi = c.min(1, keepdims=True), c.max(1, keepdims=True)
        self.norm = (hi - c) / (hi - lo + eps)
        self.n_evals = 0

    def select(self, net):
        s = self.sim[:, net.sigma]
        A = np.where(s > 0, s + net.base(self.pool["M"], self.pool["S"])[None], -np.inf)
        strat = self.pool["strategy"][net.sigma[A.argmax(1)]]
        ok = np.isfinite(A.max(1)) & self.dist
        return np.where(ok, strat, self.pool["default"])

    def f1(self, net):
        self.n_evals += 1
        st = self.select(net)
        return float(self.norm[np.arange(len(st)), st].mean())


class AgentNetCtrl:
    """Closed-loop controller of one agent (network + communication mask)."""
    def __init__(self, pool, net, mask, period, name="MA-BI-L-INA"):
        self.pool, self.net, self.mask, self.P, self.name = pool, net, np.asarray(mask, bool), period, name
        self.b = net.base(pool["M"], pool["S"]) if net.K else np.zeros(0)
        sg = net.sigma
        self.sub = {k: pool[k][sg] for k in ("QL", "QD", "P", "rho")}
        self.lib = library()

    def reset(self, env):
        self.cur, self.until, self.log = None, -1, []

    def choose(self, env):
        QL, QD = env.approach_pathogen()
        rho = env.downstream_occupancy()
        if self.net.K and disturbed(QL, rho, self.mask)[0]:
            s = similarity(distances(self.sub, QL, QD, self.P, rho, self.mask)[0], self.pool["theta2"])
            if (s > 0).any():
                ab = int(self.net.sigma[int(np.argmax(np.where(s > 0, s + self.b, -np.inf)))])
                return ab, int(self.pool["strategy"][ab])
        return -1, int(self.pool["default"])

    def decide(self, env):
        if self.cur is None or env.t >= self.until:
            ab, si = self.choose(env)
            self.log.append((env.t, ab, si))
            self.cur = self.lib[si]; self.cur.start(env); self.until = env.t + EPOCH
        k, g = self.cur.decide(env)
        return guard(env, k, g, self.mask) if self.mask.any() else (k, g)


def full_mask(agent):
    return np.array([a in agent.neigh for a in APPROACHES], bool)
