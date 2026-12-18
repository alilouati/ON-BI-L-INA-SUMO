"""Immune network v2: strategy antibodies, data-driven activation, replay F1 over strategies,
closed-loop controller, RL interconnection pass and F2 evaluator."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.scenarios import TRAIN, scaled
from tsc.env import TSCEnv
from tsc.runner import run
from tsc.controllers.classic import Controller, FixedTime
from ina.ina import traffic_status
from bilina.network import Net, distances, link_weights
from bilina.strategies import library, LIB_NAMES, FT_INDEX, EPOCH

THETA1 = 12


def load_pool2(path=ROOT / "results" / "bilina2" / "pool.json", stats=None):
    d = json.loads(Path(path).read_text())
    A = d["antibodies"]
    pool = {"QL": np.array([a["QL"] for a in A], float), "QD": np.array([a["QD"] for a in A], float),
            "P": np.array([a["P"] for a in A], float), "strategy": np.array([a["strategy"] for a in A]),
            "theta2": d.get("theta2"), "default": d.get("default", FT_INDEX)}
    st = stats or (Path(path).with_name("rl_stats.json"))
    if Path(st).exists():
        s = json.loads(Path(st).read_text())
        pool["R"], pool["Pen"], pool["NB"] = np.array(s["R"]), np.array(s["P"]), np.array(s["NB"])
    else:
        n = len(A); pool["R"], pool["Pen"], pool["NB"] = np.zeros(n), np.zeros(n), np.zeros((n, n))
    return pool


def sim(pool, d):
    th = pool["theta2"]
    return np.where(d <= th, 1.0 - d / th, 0.0)


class Scorer2:
    """F1 v2: mean normalised replay outcome of the strategy the network selects at each state."""
    def __init__(self, pool, table, eps=1e-9):
        self.pool, self.N = pool, len(pool["P"])
        self.M, self.S = link_weights(pool) if pool["NB"].any() else (np.zeros((self.N,) * 2),) * 2
        self.sim = sim(pool, distances(pool, table["QL"], table["QD"], table["P"]))
        c = table["cost"]
        lo, hi = c.min(1, keepdims=True), c.max(1, keepdims=True)
        self.norm = (hi - c) / (hi - lo + eps)          # 1 = best strategy at that state
        self.n_evals = 0

    def select(self, net):
        s = self.sim[:, net.sigma]
        A = np.where(s > 0, s + net.base(self.M, self.S)[None], -np.inf)
        ab = net.sigma[A.argmax(1)]
        strat = self.pool["strategy"][ab]
        return np.where(np.isfinite(A.max(1)), strat, self.pool["default"])

    def f1(self, net):
        self.n_evals += 1
        st = self.select(net)
        return float(self.norm[np.arange(len(st)), st].mean())


class NetController2(Controller):
    def __init__(self, pool, net, period, name="BI-L-INA"):
        self.pool, self.net, self.P, self.name = pool, net, period, name
        self.M, self.S = link_weights(pool) if pool["NB"].any() else (np.zeros((len(pool["P"]),) * 2),) * 2
        self.b = net.base(self.M, self.S)
        sg = net.sigma
        self.sub = {"QL": pool["QL"][sg], "QD": pool["QD"][sg], "P": pool["P"][sg], "theta2": pool["theta2"]}
        self.lib = library()

    def reset(self, env):
        self.cur, self.until, self.log = None, -1, []

    def choose(self, env):
        if (traffic_status(env) >= THETA1).any():
            QL, QD = env.approach_pathogen()
            s = sim(self.sub, distances(self.sub, QL, QD, self.P)[0])
            if (s > 0).any():
                ab = int(self.net.sigma[int(np.argmax(np.where(s > 0, s + self.b, -np.inf)))])
                return ab, int(self.pool["strategy"][ab])
        return -1, int(self.pool["default"])

    def decide(self, env):
        if self.cur is None or env.t >= self.until:
            ab, si = self.choose(env)
            self.log.append((env.t, ab))
            self.cur = self.lib[si]; self.cur.start(env); self.until = env.t + EPOCH
            self.last_ab = ab
        return self.cur.decide(env)


# ------------------------------------------------------------------ RL interconnection (IS 2018 4.2)
class LearningNet2(NetController2):
    def __init__(self, pool, period, rng, th2):
        net = Net(np.arange(len(pool["P"])), np.zeros((len(pool["P"]),) * 2, np.int8))
        super().__init__(pool, net, period)
        self.rng, self.events = rng, []

    def decide(self, env):
        if self.cur is None or env.t >= self.until:
            E = float(traffic_status(env).sum())
            if self.events and self.events[-1][2] is None:
                self.events[-1][2] = E
            ab, si = -1, FT_INDEX
            if (traffic_status(env) >= THETA1).any():
                QL, QD = env.approach_pathogen()
                d = distances(self.sub, QL, QD, self.P)[0]
                cand = np.where(d <= self.pool["theta2"])[0]
                if len(cand) == 0: cand = np.arange(len(d))
                w = 1.0 / (1.0 + d[cand])
                ab = int(self.rng.choice(cand, p=w / w.sum())); si = int(self.pool["strategy"][ab])
            self.events.append([ab, E, None])
            self.cur = self.lib[si]; self.cur.start(env); self.until = env.t + EPOCH
        return self.cur.decide(env)


def rl_stats(pool, scale=0.8, seed=0, passes=1):
    n = len(pool["P"])
    R, Pn, NB = np.zeros(n), np.zeros(n), np.zeros((n, n))
    rng = np.random.default_rng(seed)
    for p in range(passes):
        for name, sc0 in TRAIN.items():
            sc = scaled(sc0, scale, name)
            env = TSCEnv(sc, seed=seed + p, workdir="/tmp/rl2").start()
            c = LearningNet2(pool, sc.period, rng, pool["theta2"]); c.reset(env)
            while not env.done():
                ph, g = c.decide(env); env.apply(ph, g)
            env.close()
            ev = [e for e in c.events if e[2] is not None]
            for ab, E0, E1 in ev:
                if ab >= 0:
                    if E1 < E0: R[ab] += 1
                    else: Pn[ab] += 1
            for (x, E0, E1), (y, E1b, E2) in zip(ev, ev[1:]):
                if x < 0 or y < 0 or x == y: continue
                d1 = (E0 - E1) / max(E0, 1e-9); d2 = (E1b - E2) / max(E1b, 1e-9)
                if d2 < d1: NB[y, x] += 1
                else: NB[x, y] += 1
    return {"R": R.tolist(), "P": Pn.tolist(), "NB": NB.tolist()}


# ------------------------------------------------------------------ F2
F2_SCEN = ("T2", "T3", "T4")
METRIC = "delay_per_generated_veh"


def _job(args):
    kind, pool, netd, scen, seed, scale = args
    sc = scaled(TRAIN[scen], scale, scen)
    c = FixedTime((25,) * 4) if kind == "FT" else NetController2(pool, Net(netd["sigma"], netd["A"]), sc.period)
    err = None
    for _ in range(3):
        try:
            return run(c, sc, 1000 + seed, f"/tmp/f2b/{scen}")[METRIC]
        except Exception as e:
            err = repr(e)
            try:
                from tsc.env import traci; traci.close()
            except Exception:
                pass
    raise RuntimeError(err)


class F2Eval2:
    def __init__(self, pool, seeds=2, scale=0.8, procs=4):
        self.pool, self.seeds, self.scale = pool, seeds, scale
        self.cache, self.n_sims = {}, 0
        self.p = Pool(procs)
        self.d_ft = float(np.mean(self.p.map(_job, [("FT", pool, None, s, k, scale) for s in F2_SCEN for k in range(seeds)])))

    def delay(self, q):
        return self.d_ft * (1.0 / q - 1.0)

    def evaluate(self, nets):
        uniq = {}
        for n in nets:
            if n.canonical() not in self.cache: uniq.setdefault(n.canonical(), n)
        jobs, owners = [], []
        for c, n in uniq.items():
            for s in F2_SCEN:
                for k in range(self.seeds):
                    jobs.append(("NET", self.pool, n.to_dict(), s, k, self.scale)); owners.append(c)
        if jobs:
            res = self.p.map(_job, jobs); self.n_sims += len(jobs)
            acc = {}
            for c, r in zip(owners, res): acc.setdefault(c, []).append(r)
            for c, v in acc.items():
                D = float(np.mean(v)); self.cache[c] = self.d_ft / (self.d_ft + D)
        return [self.cache[n.canonical()] for n in nets]

    def close(self):
        self.p.close()
