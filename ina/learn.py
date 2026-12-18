"""Re-learning the INA in SUMO, following Section 4 of Louati et al. (2018).

4.1 immune memory:  (1) run the learning scenarios (Table 1) under the Step-0 fixed-time plan,
                        record a pathogen (and a SUMO state snapshot) whenever TS >= th1;
                    (2) condense the pathogens to a compact memory (16 antibodies as in the paper);
                    (3) simulation-optimisation of each antibody's decision {Ph, D} minimising
                        eq. (11)  0.3*AvgTD + 0.5*AvgQL + 0.2*AvgVS  s.t. D in D-set, sum(D) <= Dmax;
                    (4) rule refinement and (5) LQF-MWM check are not reproducible (rules not
                        published) and are skipped.
4.2 immune network: reinforcement learning over the same scenarios: roulette-wheel selection biased
                    to low affinity, reward/penalty from traffic fluidity E (eq. 7), pairwise
                    comparison counts NB, then stimulation/suppression weights (eqs. 8-9).
"""
import argparse, itertools, json, os, random, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.scenarios import TRAIN, scaled
from tsc.env import TSCEnv, APPROACHES, traci
from tsc.controllers.classic import FixedTime
from ina.ina import ImmuneNetwork, traffic_status, FX_GREEN, INA

D_SET = [12, 15, 20, 30, 45, 60, 120]
PERMS = list(itertools.permutations(range(4)))
VMAX = 13.89


# ------------------------------------------------------------------ 4.1 step 1: pathogens
def collect_pathogens(scale, seed, workdir, th1=12, sample_every=30):
    out = []
    for name, sc0 in TRAIN.items():
        sc = scaled(sc0, scale, name)
        env = TSCEnv(sc, seed=seed, workdir=workdir).start()
        fx = FixedTime((FX_GREEN,) * 4)
        fx.reset(env)
        next_sample = sample_every
        while not env.done():
            ph, g = fx.decide(env)
            env.apply(ph, g)
            if env.t >= next_sample:
                next_sample += sample_every
                if (traffic_status(env) >= th1).any():
                    QL, QD = env.approach_pathogen()
                    st = Path(workdir) / f"state_{name}_{env.t}.xml.gz"
                    traci.simulation.saveState(str(st))
                    out.append({"scenario": name, "t": env.t, "phase": env.phase, "QL": QL.tolist(),
                                "QD": QD.tolist(), "P": sc.period, "state": str(st)})
        env.close()
    return out


# ------------------------------------------------------------------ 4.1 step 2: condensation
def condense(pathogens, k=16, w=(0.5, 0.3, 0.2)):
    """Farthest-point condensation under the eq. (6) affinity: keeps the boundary/extreme
    disturbances, which is what Hart's CNN retains, without needing class labels."""
    X = [(np.array(p["QL"]), np.array(p["QD"]), p["P"]) for p in pathogens]
    def d(a, b):
        return w[0] * np.abs(a[0] - b[0]).sum() + w[1] * np.abs(a[1] - b[1]).sum() + w[2] * abs(a[2] - b[2])
    n = len(X)
    D = np.array([[d(X[i], X[j]) for j in range(n)] for i in range(n)])
    first = int(np.argmin(D.sum(1)))         # medoid
    chosen = [first]
    while len(chosen) < min(k, n):
        dist = D[:, chosen].min(1)
        chosen.append(int(np.argmax(dist)))
    return [pathogens[i] for i in chosen]


# ------------------------------------------------------------------ 4.1 step 3: sim-optimisation
class ObjectiveHook:
    def __init__(self):
        self.tl, self.seen, self.stops, self.q, self.n = 0.0, set(), 0, 0.0, 0
        self.halted = set()

    def __call__(self, env):
        ids = [v for v in traci.vehicle.getIDList() if not v.startswith("incident")]
        h = set()
        for v in ids:
            s = traci.vehicle.getSpeed(v)
            self.tl += 1.0 - min(s, VMAX) / VMAX
            if s < 0.1:
                h.add(v)
        self.stops += len(h - self.halted)
        self.halted = h
        self.seen.update(ids)
        q = env.approach_queues()
        if COUNT_BACKLOG["on"]:
            # vehicles that cannot enter (queue spilled back beyond the 400 m link) keep waiting:
            # count them in delay and in their approach's queue, otherwise starving a full
            # approach looks free once its queue has reached the link length
            pend = [v for v in traci.simulation.getPendingVehicles() if not v.startswith("incident")]
            self.tl += len(pend)
            self.seen.update(pend)
            q = list(q)
            for v in pend:
                try:
                    r = traci.vehicle.getRoute(v)[0]
                except Exception:
                    continue
                q[int(r[1]) - 1] += 1
        self.q += sum(q)
        self.n += 1

    def value(self, w=(0.3, 0.5, 0.2)):
        nv = max(1, len(self.seen))
        return w[0] * self.tl / nv + w[1] * self.q / max(1, self.n) + w[2] * self.stops / nv


EVAL_MODE = {"mode": "once"}
COUNT_BACKLOG = {"on": False}


def evaluate(env, rec, order, greens, horizon):
    """Eq. (11) over `horizon` s from the saved state. mode 'once' (IS 2018 reading): apply the
    candidate cycle once, then the fixed-time plan. mode 'repeat' (closed-loop-consistent, used
    for the BI-L-INA pool): repeat the candidate cycle over the horizon, as the controller does
    while the same kind of disturbance persists."""
    traci.simulation.loadState(rec["state"])
    env.t, env.phase = rec["t"], rec["phase"]
    end = rec["t"] + horizon
    hook = ObjectiveHook()
    for ph, g in zip(order, greens):
        env.apply(ph, g, hook)
    if EVAL_MODE["mode"] == "repeat":
        while env.t < end and not env.done():
            for ph, g in zip(order, greens):
                if env.t >= end:
                    break
                env.apply(ph, min(g, end - env.t), hook)
        return hook.value()
    k = -1
    while env.t < end and not env.done():
        k = (k + 1) % 4
        env.apply(k, min(FX_GREEN, end - env.t), hook)
    return hook.value()


def random_greens(rng, dmax):
    while True:
        g = [rng.choice(D_SET) for _ in range(4)]
        if sum(g) <= dmax:
            return g


def optimise_one(args):
    rec, scale, seed, dmax, horizon, n_random, n_local, workdir, mode = args
    EVAL_MODE["mode"] = mode
    COUNT_BACKLOG["on"] = (mode == "repeat")
    rng = random.Random(hash((rec["scenario"], rec["t"], seed)) & 0xffffffff)
    sc = scaled(TRAIN[rec["scenario"]], scale, rec["scenario"])
    env = TSCEnv(sc, seed=seed, workdir=workdir).start()
    sc_end = sc.duration
    env.sc.duration = 10 ** 6  # allow horizon past scenario end
    cache = {}
    def f(o, g):
        key = (tuple(o), tuple(g))
        if key not in cache:
            cache[key] = evaluate(env, rec, o, g, horizon)
        return cache[key]
    cands = [(list(range(4)), [FX_GREEN] * 4)]
    cands += [(list(rng.choice(PERMS)), random_greens(rng, dmax)) for _ in range(n_random)]
    scored = sorted(((f(o, g), o, g) for o, g in cands), key=lambda x: x[0])
    for _ in range(n_local):
        base = scored[min(len(scored) - 1, rng.randrange(3))]
        o, g = list(base[1]), list(base[2])
        if rng.random() < 0.4:
            i, j = rng.sample(range(4), 2); o[i], o[j] = o[j], o[i]
        else:
            i = rng.randrange(4); g[i] = rng.choice(D_SET)
            if sum(g) > dmax:
                continue
        scored.append((f(o, g), o, g))
        scored.sort(key=lambda x: x[0])
    env.close()
    best = scored[0]
    return {**rec, "order": best[1], "greens": best[2], "obj": best[0], "obj_fx": cache[(tuple(range(4)), (FX_GREEN,) * 4)],
            "evals": len(cache)}


# ------------------------------------------------------------------ 4.2: immune network by RL
class LearningINA(INA):
    def __init__(self, net, period, rng):
        super().__init__(net, period, name="INA-learn")
        self.rng = rng
        self.events = []   # (ab, E_before) appended at selection, E_after filled later

    def decide(self, env):
        if not self.plan:
            ts = traffic_status(env)
            E = float(ts.sum())
            if self.events and self.events[-1][2] is None:
                self.events[-1][2] = E
            if (ts >= self.net.params["th1"]).any():
                QL, QD = env.approach_pathogen()
                m = self.net.affinity(QL, QD, self.P)
                cand = np.where(m <= self.net.params["th2"])[0]
                if len(cand) == 0:
                    cand = np.arange(self.net.n)
                wts = 1.0 / (1.0 + m[cand])
                ab = int(self.rng.choice(cand, p=wts / wts.sum()))
                self.events.append([ab, E, None])
                self.plan = list(zip(self.net.order[ab], self.net.greens[ab]))
            else:
                self.events.append([-1, E, None])
                self.fx_k = (self.fx_k + 1) % 4
                return self.fx_k, self.fx_green
        return self.plan.pop(0)


def learn_network(net, scale, seed, workdir, passes=1):
    n = net.n
    R, Pn, NB = np.zeros(n), np.zeros(n), np.zeros((n, n))   # NB[x,y]: times y beat x
    rng = np.random.default_rng(seed)
    for p in range(passes):
        for name, sc0 in TRAIN.items():
            sc = scaled(sc0, scale, name)
            env = TSCEnv(sc, seed=seed + p, workdir=workdir).start()
            c = LearningINA(net, sc.period, rng)
            c.reset(env)
            while not env.done():
                ph, g = c.decide(env)
                env.apply(ph, g)
            env.close()
            ev = [e for e in c.events if e[2] is not None]
            for ab, E0, E1 in ev:
                if ab >= 0:
                    if E1 < E0: R[ab] += 1
                    else: Pn[ab] += 1
            for (x, E0, E1), (y, E1b, E2) in zip(ev, ev[1:]):
                if x < 0 or y < 0 or x == y:
                    continue
                d1 = (E0 - E1) / max(E0, 1e-9)
                d2 = (E1b - E2) / max(E1b, 1e-9)
                if d2 < d1: NB[y, x] += 1      # x improved more: NB(Aby -> Abx)
                else: NB[x, y] += 1            # y improved more: NB(Abx -> Aby)
    S, U = np.zeros((n, n)), np.zeros((n, n))
    for x in range(n):
        for y in range(x + 1, n):
            if NB[x, y] == 0 and NB[y, x] == 0:
                continue
            if NB[x, y] > NB[y, x]:      # y better: x stimulates y, y suppresses x
                S[x, y] = R[y] * NB[x, y]; U[y, x] = Pn[x] * NB[x, y]
            else:                         # x better (or tie): y stimulates x, x suppresses y
                S[y, x] = R[x] * NB[y, x]; U[x, y] = Pn[y] * NB[y, x]
    net.S, net.U = S, U
    return net, {"R": R.tolist(), "P": Pn.tolist(), "NB": NB.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dmax", type=int, default=120)
    ap.add_argument("--horizon", type=int, default=240)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--n-local", type=int, default=50)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--eval-mode", default="once", choices=["once", "repeat"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "ina_sumo"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    work = out / "work"; work.mkdir(exist_ok=True)
    paths = collect_pathogens(a.scale, a.seed, work)
    print(f"pathogens: {len(paths)}", flush=True)
    mem = condense(paths, a.k)
    with Pool(a.procs) as p:
        opt = p.map(optimise_one, [(r, a.scale, a.seed, a.dmax, a.horizon, a.n_random, a.n_local, str(work), a.eval_mode) for r in mem])
    for r in opt:
        print(r["scenario"], r["t"], [APPROACHES[i] for i in r["order"]], r["greens"],
              f"obj={r['obj']:.1f} (FX {r['obj_fx']:.1f})", flush=True)
    net = ImmuneNetwork([r["QL"] for r in opt], [r["QD"] for r in opt], [r["P"] for r in opt],
                        [r["order"] for r in opt], [r["greens"] for r in opt])
    net, stats = learn_network(net, a.scale, a.seed, str(work), a.passes)
    net.to_json(out / f"network_dmax{a.dmax}{a.tag}_seed{a.seed}.json")
    (out / f"memory_dmax{a.dmax}{a.tag}_seed{a.seed}.json").write_text(json.dumps({"antibodies": opt, "rl": stats}, indent=1))
    print("links:", int((net.S > 0).sum()), "stim,", int((net.U > 0).sum()), "supp")


if __name__ == "__main__":
    main()
