"""Artificial Immune Network controller (INA) of Louati et al., Inf. Sci. 2018, in SUMO.

Pathogen   Pg = {QL_i, QD_i ; P}  (per approach; QL = longest lane queue [veh],
                                   QD = mean accumulated wait of queued vehicles [s])
Antibody   paratope = pre-condition (same shape as Pg) + decision (phase order Ph, greens D);
           idiotope = links to other antibodies.
Affinity   m_x = wQL*sum|dQL| + wQD*sum|dQD| + wP*|dP|                         (eq. 6)
Concentr.  A_y = sum_x m_xy - sum_x p_xy + m_y                                (eq. 10)
Control    (Fig. 6/7) fixed-time when no disturbance; on a disturbance (TS >= th1, eq. 2)
           SubNet = {Ab : m <= th2} + their linked antibodies; select highest A_y with A_y > th3;
           apply its whole cycle, then re-assess.
"""
import json
from pathlib import Path
import numpy as np
from tsc.env import APPROACHES
from tsc.controllers.classic import Controller

DATA = Path(__file__).resolve().parent / "data" / "is2018_immune_network.json"
FX_GREEN = 25   # Step 0 fixed-time plan: 25 s green + 5 s intergreen per phase (FX(120))


class ImmuneNetwork:
    def __init__(self, QL, QD, P, order, greens, S=None, U=None, params=None, names=None):
        self.QL = np.asarray(QL, float)       # (N,4)
        self.QD = np.asarray(QD, float)       # (N,4)
        self.P = np.asarray(P, float)         # (N,)
        self.order = [list(o) for o in order]  # list of approach-index lists
        self.greens = [list(g) for g in greens]
        n = len(self.P)
        self.S = np.zeros((n, n)) if S is None else np.asarray(S, float)  # S[x,y]: x stimulates y
        self.U = np.zeros((n, n)) if U is None else np.asarray(U, float)  # U[x,y]: x suppresses y
        self.params = params or json.loads(DATA.read_text())["params"]
        self.names = names or [f"Ab{i+1}" for i in range(n)]

    @property
    def n(self):
        return len(self.P)

    @classmethod
    def from_paper(cls):
        d = json.loads(DATA.read_text())
        abs_ = d["antibodies"]
        n = len(abs_)
        S, U = np.zeros((n, n)), np.zeros((n, n))
        for l in d["links"]:
            x = l["from"] - 1
            for y, w in l["stimulates"]:
                S[x, y - 1] += w
            for y, w in l["suppresses"]:
                U[x, y - 1] += w
        return cls([a["QL"] for a in abs_], [a["QD"] for a in abs_], [a["P"] for a in abs_],
                   [[APPROACHES.index(p) for p in a["Ph"]] for a in abs_], [a["D"] for a in abs_],
                   S, U, d["params"])

    def to_json(self, path):
        Path(path).write_text(json.dumps({
            "QL": self.QL.tolist(), "QD": self.QD.tolist(), "P": self.P.tolist(),
            "order": self.order, "greens": self.greens, "S": self.S.tolist(), "U": self.U.tolist(),
            "params": self.params}, indent=1))

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["QL"], d["QD"], d["P"], d["order"], d["greens"], d["S"], d["U"], d["params"])

    # ---------------------------------------------------------------- immune mechanics
    def affinity(self, QL, QD, P):
        p = self.params
        return (p.get("w_QL", 0.5) * np.abs(self.QL - QL).sum(1) + p["w_QD"] * np.abs(self.QD - QD).sum(1)
                + p["w_P"] * np.abs(self.P - P))

    def select(self, QL, QD, P, affinity_mode="paper"):
        """Fig. 7. Returns antibody index (and diagnostics)."""
        m = self.affinity(QL, QD, P)
        if affinity_mode == "nearest":     # ablation: memory only, no network
            return int(np.argmin(m)), {"fallback": None, "m": m}
        th2, th3 = self.params["th2"], self.params["th3"]
        cand = np.where(m <= th2)[0]
        fallback = None
        if len(cand) == 0:
            # paper is silent: fall back to the nearest antibody
            return int(np.argmin(m)), {"fallback": "nearest", "m": m}
        sub = set(cand.tolist())
        for x in cand:
            sub |= set(np.nonzero(self.S[x])[0].tolist()) | set(np.nonzero(self.S[:, x])[0].tolist())
            sub |= set(np.nonzero(self.U[x])[0].tolist()) | set(np.nonzero(self.U[:, x])[0].tolist())
        sub = np.array(sorted(sub))
        Ssub, Usub = self.S[np.ix_(sub, sub)], self.U[np.ix_(sub, sub)]
        if affinity_mode == "paper":       # eq. (10) as printed: + m_y
            aff_term = m[sub]
        else:                              # 'inverse': closer antibodies get higher concentration
            aff_term = -m[sub]
        A = Ssub.sum(0) - Usub.sum(0) + aff_term
        ok = A > th3
        if not ok.any():
            fallback = "max_concentration"
            ok = np.ones_like(ok)
        best = sub[np.argmax(np.where(ok, A, -np.inf))]
        return int(best), {"fallback": fallback, "m": m, "A": dict(zip(sub.tolist(), A.tolist()))}


def traffic_status(env, w1=1.0, w2=0.0):
    """TS_ij = w1*QL_ij + w2*QD_ij per incoming lane (eq. 2)."""
    ts = []
    for a in APPROACHES:
        for l in (0, 1):
            lane = f"{a}_in_{l}"
            ts.append(w1 * env.lane_halting(lane) + (w2 * env.lane_wait(lane) if w2 else 0.0))
    return np.array(ts)


class INA(Controller):
    """Control mode of INA (Fig. 6). period = P of the running scenario (1 rush, 0 off-peak)."""
    def __init__(self, network: ImmuneNetwork, period: int, name="INA", affinity_mode="paper",
                 w1=1.0, w2=0.0, fx_green=FX_GREEN, qd_scale=1.0, ql_scale=1.0):
        self.net, self.P, self.name = network, period, name
        self.affinity_mode, self.w1, self.w2, self.fx_green = affinity_mode, w1, w2, fx_green
        self.qd_scale, self.ql_scale = qd_scale, ql_scale

    def reset(self, env):
        self.plan = []
        self.fx_k = -1
        self.log = []

    def decide(self, env):
        if not self.plan:
            ts = traffic_status(env, self.w1, self.w2)
            if (ts >= self.net.params["th1"]).any():
                QL, QD = env.approach_pathogen()
                ab, info = self.net.select(QL * self.ql_scale, QD * self.qd_scale, self.P, self.affinity_mode)
                self.log.append((env.t, ab, info.get("fallback")))
                self.plan = list(zip(self.net.order[ab], self.net.greens[ab]))
            else:
                self.fx_k = (self.fx_k + 1) % 4
                self.log.append((env.t, -1, None))
                return self.fx_k, self.fx_green
        return self.plan.pop(0)
