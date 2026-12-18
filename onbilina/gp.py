"""Genetic-programming signal control baseline (in the spirit of Liu et al. 2024, SEC 88, 101588, and the
GP phase-urgency policies of Liao, Mei and Zhang 2024): a GP tree computes the urgency of each phase from
detector features; every 5 s the phase with the highest urgency gets green (after a 10-s minimum green).
The tree is evolved offline on the learning scenarios T2-T4 and then fixed at test, as in those papers.

    python onbilina/gp.py --pop 40 --gens 15 --seed 0      # writes results/gp/gp_seed0.json
"""
import argparse, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scenarios.scenarios import TRAIN, scaled
from tsc.env import APPROACHES, PHASE_MOVES, MOVE_OUT
from tsc.runner import run

TERMS = ["q", "n", "w", "o", "cur", "el", "c1", "c05", "c2"]
FUNCS = {"add": 2, "sub": 2, "mul": 2, "div": 2, "max": 2, "min": 2, "neg": 1}
STEP, MIN_G = 5, 10


def rand_tree(rng, depth, full=False):
    if depth == 0 or (not full and rng.random() < 0.3):
        return rng.choice(TERMS)
    f = rng.choice(list(FUNCS))
    return [f] + [rand_tree(rng, depth - 1, full) for _ in range(FUNCS[f])]


def ev(t, x):
    if isinstance(t, str):
        return {"c1": 1.0, "c05": 0.5, "c2": 2.0}.get(t, x.get(t, 0.0))
    f, a = t[0], [ev(c, x) for c in t[1:]]
    if f == "add": return a[0] + a[1]
    if f == "sub": return a[0] - a[1]
    if f == "mul": return float(np.clip(a[0] * a[1], -1e6, 1e6))
    if f == "div": return a[0] / a[1] if abs(a[1]) > 1e-6 else 1.0
    if f == "max": return max(a)
    if f == "min": return min(a)
    if f == "neg": return -a[0]


def size(t):
    return 1 if isinstance(t, str) else 1 + sum(size(c) for c in t[1:])


def depth(t):
    return 0 if isinstance(t, str) else 1 + max(depth(c) for c in t[1:])


def nodes(t, path=()):
    yield path, t
    if not isinstance(t, str):
        for i, c in enumerate(t[1:], 1):
            yield from nodes(c, path + (i,))


def replace(t, path, new):
    if not path: return new
    t = list(t); t[path[0]] = replace(t[path[0]], path[1:], new); return t


def to_str(t):
    return t if isinstance(t, str) else f"{t[0]}(" + ", ".join(to_str(c) for c in t[1:]) + ")"


class GPController:
    def __init__(self, tree, name="GP"):
        self.tree, self.name = tree, name

    def reset(self, env):
        self.el = 0

    def features(self, env, k):
        a = APPROACHES[k]
        lanes = (f"{a}_in_0", f"{a}_in_1")
        q = sum(env.lane_halting(l) for l in lanes)
        n = sum(env.lane_count(l) for l in lanes)
        w = max(env.lane_wait(l) for l in lanes) / 10.0
        outc = env.out_counts()
        o = sum(outc[MOVE_OUT[m]] for m in PHASE_MOVES[k]) / 3.0
        return {"q": q, "n": n, "w": w, "o": o, "cur": float(k == env.phase), "el": self.el / 10.0}

    def decide(self, env):
        if self.el < MIN_G:
            self.el += STEP; return env.phase, STEP
        u = [ev(self.tree, self.features(env, k)) for k in range(4)]
        k = int(np.argmax(u))
        if k == env.phase:
            self.el += STEP
        else:
            self.el = STEP
        return k, STEP


def fitness(args):
    tree, seed = args
    ds = []
    for n in ("T2", "T3", "T4"):
        try:
            ds.append(run(GPController(tree), scaled(TRAIN[n], 0.8, n), 2000 + seed, f"/tmp/gp/{n}")["delay_per_generated_veh"])
        except Exception:
            try:
                from tsc.env import traci; traci.close()
            except Exception:
                pass
            return 1e9
    return float(np.mean(ds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=40); ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = ROOT / "results" / "gp"; out.mkdir(parents=True, exist_ok=True)
    pop = [rand_tree(rng, rng.randint(2, 4), full=i % 2 == 0) for i in range(a.pop)]
    pop[0] = ["sub", "q", "o"]                      # pressure-like seed individual
    cache, log, best = {}, [], (1e18, None)
    with Pool(a.procs) as P:
        for g in range(a.gens):
            todo = [t for t in pop if to_str(t) not in cache]
            res = P.map(fitness, [(t, g) for t in todo])
            for t, f in zip(todo, res): cache[to_str(t)] = f
            fit = [cache[to_str(t)] + 0.5 * size(t) for t in pop]   # mild parsimony pressure
            i = int(np.argmin(fit))
            if fit[i] < best[0]: best = (fit[i], pop[i])
            log.append({"gen": g, "best": round(min(fit), 1), "mean": round(float(np.mean([f for f in fit if f < 1e8])), 1),
                        "tree": to_str(pop[i])})
            print(json.dumps(log[-1]), flush=True)
            def tour():
                c = rng.sample(range(len(pop)), 3); return pop[min(c, key=lambda j: fit[j])]
            new = [pop[i]]
            while len(new) < len(pop):
                p1 = tour()
                if rng.random() < 0.8:
                    p2 = tour()
                    n1 = rng.choice(list(nodes(p1))); n2 = rng.choice(list(nodes(p2)))
                    c = replace(p1, n1[0], n2[1])
                else:
                    n1 = rng.choice(list(nodes(p1))); c = replace(p1, n1[0], rand_tree(rng, 2))
                if depth(c) <= 6: new.append(c)
            pop = new
    (out / f"gp_seed{a.seed}.json").write_text(json.dumps({"tree": best[1], "expr": to_str(best[1]), "fitness": best[0], "log": log}))


if __name__ == "__main__":
    main()
