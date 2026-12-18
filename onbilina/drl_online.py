"""Deep RL baselines that keep learning online at test time.

* DQN-online / FRAP-online: the agents trained offline for BI-L-INA (results/drl5) continue to learn during
  the test stream (epsilon 0.05, one gradient step per decision), i.e. online fine-tuning.
* Meta-FRAP: a MetaLight-style meta-initialisation (Zang et al. 2020) of FRAP obtained with Reptile over a
  family of learning tasks (T2-T4 with varied demand levels and turning shares), then fine-tuned online.

    python onbilina/drl_online.py meta --iters 60 --seed 0     # writes results/meta/metafrap_seed0.pt
"""
import argparse, copy, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tsc.drl.agents import DRLAgent
from scenarios.scenarios import TRAIN, scaled
from tsc.env import TSCEnv

N_OBS = {"DQN": 12, "PressLight": 36, "FRAP": 13, "MPLight": 13}


def online_agent(kind, seed, ckpt=None, eps=0.05, lr=5e-4, name=None):
    ag = DRLAgent(kind, seed=seed, lr=lr)
    ck = torch.load(ckpt or (ROOT / "results" / "drl5" / f"{kind}_seed{seed % 5}.pt"))
    ag._build(N_OBS[kind]); ag.q.load_state_dict(ck["state"]); ag.q_t.load_state_dict(ck["state"])
    ag.training, ag.eps = True, eps
    ag.name = name or f"{kind}-online"
    return ag


def frozen_agent(kind, seed, name=None):
    ag = DRLAgent(kind, seed=seed)
    ck = torch.load(ROOT / "results" / "drl5" / f"{kind}_seed{seed % 5}.pt")
    ag._build(N_OBS[kind]); ag.q.load_state_dict(ck["state"])
    ag.name = name or kind
    return ag


def task(rng):
    n = rng.choice(["T2", "T3", "T4"])
    sc = scaled(TRAIN[n], rng.choice([0.5, 0.65, 0.8, 0.95]), n)
    l = rng.uniform(0.1, 0.4); r = rng.uniform(0.2, 0.35)
    sc.split = {"l": l, "s": 1 - l - r, "r": r}
    return sc


def episode(ag, sc, seed, workdir):
    env = TSCEnv(sc, seed=seed, workdir=workdir).start()
    ag.reset(env)
    while not env.done():
        ph, g = ag.decide(env); env.apply(ph, g)
    env.close()
    return env.metrics()["delay_per_generated_veh"]


def meta(iters=60, seed=0, inner=2, outer_lr=0.5):
    rng = random.Random(seed)
    meta_ag = DRLAgent("FRAP", seed=seed); meta_ag._build(N_OBS["FRAP"])
    log = []
    for it in range(iters):
        ag = DRLAgent("FRAP", seed=seed * 1000 + it); ag._build(N_OBS["FRAP"])
        ag.q.load_state_dict(meta_ag.q.state_dict()); ag.q_t.load_state_dict(meta_ag.q.state_dict())
        ag.training = True
        ds = []
        for k in range(inner):
            ag.eps = max(0.05, 0.5 * (1 - it / iters))
            ds.append(episode(ag, task(rng), 5000 + it * 10 + k, "/tmp/meta"))
        with torch.no_grad():
            for pm, pa in zip(meta_ag.q.parameters(), ag.q.parameters()):
                pm += outer_lr * (pa - pm)
        log.append({"it": it, "delay": round(float(np.mean(ds)), 1)}); print(json.dumps(log[-1]), flush=True)
    out = ROOT / "results" / "meta"; out.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "FRAP", "state": meta_ag.q.state_dict()}, out / f"metafrap_seed{seed}.pt")
    (out / f"metafrap_seed{seed}_log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "meta": meta(a.iters, a.seed)
