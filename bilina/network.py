"""Immune network model of Paper A (Sec. 3.1): similarity-based stimulation, normalised
idiotypic weights, concentration (eq. 2), replay score F1 (eq. 5) and the network controller."""
import numpy as np
from tsc.env import APPROACHES
from tsc.controllers.classic import Controller
from ina.ina import traffic_status, FX_GREEN

W_QL, W_QD, W_P = 0.5, 0.3, 0.2
THETA1, THETA2 = 12, 200


def distances(pool, QL, QD, P):
    """Weighted Manhattan distance of IS 2018 (eq. 6) between pathogen(s) and every pool antibody.
    QL, QD: (M,4) or (4,), P: (M,) or scalar  ->  (M,N) or (N,)"""
    QL, QD, P = np.atleast_2d(QL), np.atleast_2d(QD), np.atleast_1d(P)
    d = (W_QL * np.abs(QL[:, None, :] - pool["QL"][None]).sum(-1)
         + W_QD * np.abs(QD[:, None, :] - pool["QD"][None]).sum(-1)
         + W_P * np.abs(P[:, None] - pool["P"][None]))
    return d


def similarity(d, theta2=THETA2):
    """Eq. (1): s = 1 - d/theta2 if d <= theta2 else 0."""
    return np.where(d <= theta2, 1.0 - d / theta2, 0.0)


def link_weights(pool):
    """Pool-level stimulation M[x,y] (x stimulates y) and suppression S[x,y] (x suppresses y),
    normalised to [0,1] by their maximum.  NB[x,y] = NB(x->y) = #times y improved more than x.
      m_xy = R_y * NB(x->y)
      suppression of y by x = P_y * NB(y->x)   (y is suppressed in proportion to its penalties
                                                and to how often x beat it)
    Note: Paper A eq. text writes p_yx = P_x * NB(y->x); that form grows when x *beats* y, so we use
    the reading in which the loser is suppressed (to be aligned in the manuscript)."""
    R, Pen, NB = pool["R"], pool["Pen"], pool["NB"]
    M = R[None, :] * NB
    S = Pen[None, :] * NB.T
    np.fill_diagonal(M, 0); np.fill_diagonal(S, 0)
    M = M / M.max() if M.max() > 0 else M
    S = S / S.max() if S.max() > 0 else S
    return M, S


class Net:
    """A candidate network: sigma (K distinct pool indices) and adjacency A (K x K, A[i,j]=1:
    sigma_i -> sigma_j, i.e. sigma_i stimulates sigma_j and is suppressed by it)."""
    __slots__ = ("sigma", "A")

    def __init__(self, sigma, A):
        self.sigma = np.asarray(sigma, int)
        self.A = np.asarray(A, np.int8)

    @property
    def K(self):
        return len(self.sigma)

    def key(self):
        return (tuple(self.sigma.tolist()), self.A.tobytes())

    def canonical(self):
        """Order-free identity (same antibodies and same links)."""
        edges = frozenset((int(self.sigma[i]), int(self.sigma[j])) for i, j in zip(*np.nonzero(self.A)))
        return (frozenset(self.sigma.tolist()), edges)

    def copy(self):
        return Net(self.sigma.copy(), self.A.copy())

    def base(self, M, S):
        """Static part of eq. (2) for each network antibody:
        sum_{x:(x,y) in E} m_xy  -  sum_{x:(y,x) in E} (suppression of y by x)."""
        sg = self.sigma
        Msub, Ssub = M[np.ix_(sg, sg)], S[np.ix_(sg, sg)]
        stim_in = (self.A * Msub).sum(0)            # column j: incoming links i->j
        supp = (self.A * Ssub.T).sum(1)             # row j: links j->i, j suppressed by i: S[i,j]
        return stim_in - supp

    def to_dict(self):
        return {"sigma": self.sigma.tolist(), "A": self.A.tolist()}


class ReplayScorer:
    """F1 (eq. 5). The replay table column N is the fixed-time plan."""
    def __init__(self, pool, table, eps=1e-6):
        self.pool = pool
        self.M, self.S = link_weights(pool)
        d = distances(pool, table["QL"], table["QD"], table["P"])
        self.sim = similarity(d)                       # (Mstates, N)
        self.delta = table["delta"]                    # (Mstates, N+1)
        lo, hi = self.delta.min(1), self.delta.max(1)
        self.norm = (self.delta - lo[:, None]) / (hi - lo + eps)[:, None]
        self.N = len(pool["P"])
        self.n_evals = 0

    def select(self, net):
        s = self.sim[:, net.sigma]                     # (Mstates, K)
        A = s + net.base(self.M, self.S)[None]
        A = np.where(s > 0, A, -np.inf)
        best = A.argmax(1)
        chosen = net.sigma[best]
        chosen = np.where(np.isfinite(A.max(1)), chosen, self.N)   # nothing activated -> FT
        return chosen

    def f1(self, net):
        self.n_evals += 1
        ch = self.select(net)
        return float(self.norm[np.arange(len(ch)), ch].mean())

    def oracle(self):
        return 1.0


class NetController(Controller):
    """Closed-loop controller for a designed network (Paper A Sec. 3.1): fixed-time plan when no
    disturbance or no antibody activated; otherwise apply the cycle of argmax_y A_y(g)."""
    def __init__(self, pool, net, period, name="BI-L-INA"):
        self.pool, self.net, self.P, self.name = pool, net, period, name
        self.M, self.S = link_weights(pool)
        self.b = net.base(self.M, self.S)
        sg = net.sigma
        self.sub = {"QL": pool["QL"][sg], "QD": pool["QD"][sg], "P": pool["P"][sg]}

    def reset(self, env):
        self.plan, self.fx_k, self.log = [], -1, []

    def decide(self, env):
        if not self.plan:
            ts = traffic_status(env)
            chosen = -1
            if (ts >= THETA1).any():
                QL, QD = env.approach_pathogen()
                s = similarity(distances(self.sub, QL, QD, self.P)[0])
                if (s > 0).any():
                    A = np.where(s > 0, s + self.b, -np.inf)
                    chosen = int(self.net.sigma[int(np.argmax(A))])
            self.log.append((env.t, chosen))
            if chosen >= 0:
                self.plan = list(zip(self.pool["order"][chosen], self.pool["greens"][chosen]))
            else:
                self.plan = [(k, FX_GREEN) for k in range(4)]
        return self.plan.pop(0)


def full_network(pool):
    """FULL-INA: all N antibodies; a link x->y for every pair compared during RL, oriented
    from the loser to the winner (x stimulates y when y beat x more often), as in IS 2018."""
    N = len(pool["P"])
    NB = pool["NB"]
    A = np.zeros((N, N), np.int8)
    for x in range(N):
        for y in range(x + 1, N):
            if NB[x, y] == 0 and NB[y, x] == 0:
                continue
            if NB[x, y] > NB[y, x]: A[x, y] = 1
            else: A[y, x] = 1
    return Net(np.arange(N), A)
