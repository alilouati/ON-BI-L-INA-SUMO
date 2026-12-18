"""Train a DRL baseline on the IS 2018 learning scenarios (Table 1), demand scaled by --scale.
Episodes cycle through T2, T3, T4 (T1 is only 200 s) with a new random seed each episode."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scenarios.scenarios import TRAIN, scaled
from tsc.env import TSCEnv
from tsc.drl.agents import DRLAgent


def validate(ag, scale, out):
    """Greedy rollout on learning scenarios T2 and T4 (fixed seed 999); never on S1-S4."""
    tr, ag.training = ag.training, False
    ds = []
    for n in ("T2", "T4"):
        env = TSCEnv(scaled(TRAIN[n], scale, n), seed=999, workdir=out / "work" / "val").start()
        ag.reset(env)
        while not env.done():
            ph, g = ag.decide(env); env.apply(ph, g)
        env.close(); ds.append(env.metrics()["avg_delay"])
    ag.training = tr
    return sum(ds) / len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results" / "drl"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ag = DRLAgent(a.kind, seed=a.seed)
    ag.training = True
    names = ["T2", "T3", "T4"]
    log = []
    best = float("inf")
    for ep in range(a.episodes):
        ag.eps = max(0.05, 1.0 - ep / (0.5 * a.episodes))
        sc = scaled(TRAIN[names[ep % 3]], a.scale, names[ep % 3])
        env = TSCEnv(sc, seed=1000 * a.seed + ep, workdir=out / "work" / a.kind).start()
        ag.reset(env); t0 = time.time()
        while not env.done():
            ph, g = ag.decide(env)
            env.apply(ph, g)
        env.close()
        m = env.metrics()
        log.append({"ep": ep, "scenario": sc.name, "eps": round(ag.eps, 3), "avg_delay": round(m["avg_delay"], 1),
                    "avg_queue": round(m["avg_queue"], 2), "wall": round(time.time() - t0, 1)})
        if ag.eps <= 0.3 and (ep + 1) % a.val_every == 0:
            v = validate(ag, a.scale, out)
            log[-1]["val_delay"] = round(v, 1)
            if v < best:
                best = v; ag.save(out / f"{a.kind}_seed{a.seed}.pt"); log[-1]["saved"] = True
        print(json.dumps(log[-1]), flush=True)
    if best == float("inf"):
        ag.save(out / f"{a.kind}_seed{a.seed}.pt")
    (out / f"{a.kind}_seed{a.seed}_trainlog.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
