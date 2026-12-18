"""Multi-agent bi-level design (Paper B).

Upper level  U = (u_1..u_n, z_1..z_n): per agent the network size and link degrees u_i = (K_i, c_i1..c_iK)
             and the communication mask z_i (which neighbours agent i listens to).
             eps-constrained: minimise C(U) = mean_i [K_i/N + mean(c_i)/(N-1)] + |z| / |z|_max
             subject to D(U) <= (1 + eps) * best D found, D = network delay per generated vehicle on the
             learning scenarios (closed-loop SUMO).
Lower level  separable by agent given U: agent i's antibody set sigma_i and idiotypic links E_i maximise
             its replay score F1_i(.; z_i) (CODBA of Paper A, bilina.algorithms.LowerLevel). The T best
             networks of every agent are combined rank by rank into T joint designs, which are simulated
             (F2) on the whole corridor.
Variants     --comm free (default) | none (z = 0, isolated agents) | full (z = 1, every neighbour)
             --shared: one network for all agents (lower level on the union of the agents' tables).
"""
import argparse, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bilina.algorithms import LowerLevel, UpperEA, complexity
from bilina.network import Net
from manet.scenarios import LEARN
from manet.env import APPROACHES
from manet.immune import load_pools, AgentScorer, AgentNetCtrl, OUT
from manet.runner import run

F2_SCEN = ("L2", "L3", "L4")
_POOLS = None


def _f2_job(args):
    global _POOLS
    design, scen, seed = args
    if _POOLS is None:
        _POOLS = load_pools()
    sc = LEARN[scen]
    def fac(J, env):
        d = design[J]
        return AgentNetCtrl(_POOLS[J], Net(d["sigma"], d["A"]), d["mask"], sc.period)
    for _ in range(3):
        try:
            return run(fac, sc, 2000 + seed, f"/tmp/maf2/{scen}", "design")["delay_per_generated_veh"]
        except Exception as e:
            err = repr(e)
            try:
                from manet.env import traci; traci.close()
            except Exception:
                pass
    raise RuntimeError(err)


def design_key(design):
    return tuple(sorted((J, Net(d["sigma"], d["A"]).canonical(), tuple(map(bool, d["mask"]))) for J, d in design.items()))


class F2:
    def __init__(self, seeds=1, procs=4):
        self.seeds, self.cache, self.n_sims = seeds, {}, 0
        self.p = Pool(procs)

    def evaluate(self, designs):
        todo = {}
        for d in designs:
            k = design_key(d)
            if k not in self.cache: todo.setdefault(k, d)
        jobs, own = [], []
        for k, d in todo.items():
            for s in F2_SCEN:
                for r in range(self.seeds):
                    jobs.append((d, s, r)); own.append(k)
        if jobs:
            res = self.p.map(_f2_job, jobs); self.n_sims += len(jobs)
            acc = {}
            for k, r in zip(own, res): acc.setdefault(k, []).append(r)
            for k, v in acc.items(): self.cache[k] = float(np.mean(v))
        return [self.cache[design_key(d)] for d in designs]


def jsonable(design):
    return {J: {"sigma": [int(x) for x in d["sigma"]], "A": np.asarray(d["A"]).astype(int).tolist(),
                "mask": [bool(x) for x in d["mask"]]} for J, d in design.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--comm", default="free", choices=["free", "none", "full"])
    ap.add_argument("--NU", type=int, default=16); ap.add_argument("--GU", type=int, default=12)
    ap.add_argument("--T", type=int, default=2); ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    name = {"free": "mabilina", "none": "mabilina-nocomm", "full": "mabilina-fullcomm"}[a.comm]
    rng = random.Random(a.seed)
    pools = load_pools()
    tables = json.loads((OUT / "tables.json").read_text())
    agents = sorted(pools)
    N = len(pools[agents[0]]["P"])
    from manet.env import MultiEnv
    env0 = MultiEnv(LEARN["L1"]).T           # topology
    neigh_sides = {J: [i for i, d in enumerate(("N", "E", "S", "W")) if env0["nb"][J][d].startswith("J")] for J in agents}
    zmax = sum(len(v) for v in neigh_sides.values())
    scorers = {}

    def scorer(J, zbits):
        mask = np.zeros(4, bool)
        for b, i in zip(zbits, neigh_sides[J]): mask[i] = bool(b)
        k = (J, tuple(mask))
        if k not in scorers:
            scorers[k] = AgentScorer(pools[J], tables[J], mask)
        return scorers[k], mask

    up = UpperEA(N, rng, a.NU, a.GU)
    f2 = F2(procs=a.procs)
    lowers = {}
    cache, history = {}, []
    t0 = time.time()
    logf = open(OUT / f"design_{name}_s{a.seed}.log", "w")
    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    def rand_z(J):
        if a.comm == "none": return tuple(0 for _ in neigh_sides[J])
        if a.comm == "full": return tuple(1 for _ in neigh_sides[J])
        return tuple(rng.randint(0, 1) for _ in neigh_sides[J])

    def C(U):
        us, zs = U
        return float(np.mean([complexity(u[0], u[1:], N) for u in us])) + sum(map(sum, zs)) / zmax

    def evaluate(U):
        if U in cache: return cache[U]
        us, zs = U
        per = {}
        for J, u, z in zip(agents, us, zs):
            sc, mask = scorer(J, z)
            lk = (J, tuple(mask))
            if lk not in lowers:
                lowers[lk] = LowerLevel(sc, None, rng, use_f2=False, weights=(pools[J]["R"] + 1).tolist())
            same = [v for v in cache if v[1] == zs and v[0][agents.index(J)][0] == u[0]]
            warm = cache[same[0]]["archive"][J] if same else None
            net, f1, _, arch = lowers[lk].solve(u, warm)
            per[J] = (arch, mask, f1)
        designs = []
        for t in range(a.T):
            designs.append({J: {"sigma": per[J][0][min(t, len(per[J][0]) - 1)].sigma,
                                "A": per[J][0][min(t, len(per[J][0]) - 1)].A, "mask": per[J][1]} for J in agents})
        Ds = f2.evaluate(designs)
        i = int(np.argmin(Ds))
        rec = {"U": U, "design": designs[i], "D": Ds[i], "C": C(U), "F1": {J: per[J][2] for J in agents},
               "archive": {J: per[J][0] for J in agents}}
        cache[U] = rec
        history.append({"K": [u[0] for u in us], "z": [list(z) for z in zs], "D": Ds[i], "C": rec["C"],
                        "F1": [per[J][2] for J in agents]})
        return rec

    def key_fn():
        best = min(r["D"] for r in cache.values())
        return lambda r: (0, r["C"], r["D"]) if r["D"] <= (1 + a.eps) * best else (1, r["D"], 0)

    def vary(U1, U2):
        us, zs = [], []
        for i, J in enumerate(agents):
            u = up.vary(U1[0][i], U2[0][i]) if rng.random() < 0.5 else (U1[0][i] if rng.random() < 0.5 else U2[0][i])
            us.append(u)
            if a.comm == "free":
                z = tuple((z1 if rng.random() < 0.5 else z2) for z1, z2 in zip(U1[1][i], U2[1][i]))
                z = tuple(b ^ 1 if rng.random() < 0.1 else b for b in z)
            else:
                z = U1[1][i]
            zs.append(z)
        return (tuple(us), tuple(zs))

    pop = [evaluate((tuple(up.random_u() for _ in agents), tuple(rand_z(J) for J in agents))) for _ in range(a.NU)]
    for g in range(a.GU):
        key = key_fn()
        off = []
        for _ in range(a.NU):
            p1 = min(rng.sample(pop, 2), key=key); p2 = min(rng.sample(pop, 2), key=key)
            off.append(evaluate(vary(p1["U"], p2["U"])))
        key = key_fn()
        pop = sorted({r["U"]: r for r in pop + off}.values(), key=key)[:a.NU]
        b = pop[0]
        log(f"gen {g+1}: C={b['C']:.3f} D={b['D']:.1f} K={[u[0] for u in b['U'][0]]} z={[list(z) for z in b['U'][1]]} "
            f"| bestD={min(r['D'] for r in cache.values()):.1f} uniqueU={len(cache)} F2 sims={f2.n_sims} t={time.time()-t0:.0f}s")
    key = key_fn()
    best = min(cache.values(), key=key)
    out = {"algo": name, "seed": a.seed, "U": [list(map(list, best["U"][0])), [list(z) for z in best["U"][1]]],
           "design": jsonable(best["design"]), "D": best["D"], "C": best["C"], "F1": best["F1"],
           "f2_sims": f2.n_sims, "f2_designs": len(f2.cache), "time_s": time.time() - t0, "history": history,
           "agents": agents}
    (OUT / f"design_{name}_s{a.seed}.json").write_text(json.dumps(out, indent=1, default=float))
    log(f"done: D={best['D']:.1f} C={best['C']:.3f} K={[u[0] for u in best['U'][0]]} z={best['U'][1]}")


if __name__ == "__main__":
    main()
