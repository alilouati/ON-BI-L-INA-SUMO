"""Train a shared-parameter DRL baseline on the corridor learning scenarios L2-L4 (TRC 2017 Table 1).
python manet/train.py KIND --episodes 120 --seed 0   (KIND: IDQN PressLight FRAP MPLight CoLight MA2C)
Validation (greedy) on L2 and L4, seed 999, every 10 episodes; best model kept. Never on test scenarios."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from manet.scenarios import LEARN
from manet.runner import run
from manet.drl import make, factory

OUT = ROOT / "results" / "paperB" / "drl"


def episode(core, sc, seed, work):
    if hasattr(core, "reset_episode"): core.reset_episode()
    return run(factory(core), sc, seed, work, core.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind"); ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.kind}_seed{a.seed}.pt"
    logp = OUT / f"{a.kind}_seed{a.seed}_trainlog.json"
    if logp.exists() and json.loads(logp.read_text()).get("done"):
        print("already trained"); return
    ckpt = OUT / f"{a.kind}_seed{a.seed}_ckpt.pt"
    names = ["L2", "L3", "L4"]
    if ckpt.exists():   # resume after a container restart (whole learner incl. optimiser and replay buffer)
        d = torch.load(ckpt, weights_only=False)
        core, log, best, start = d["core"], d["log"], d["best"], d["ep"] + 1
        print(f"resumed at episode {start}", flush=True)
    else:
        core, log, best, start = make(a.kind, a.seed), [], float("inf"), 0
    for ep in range(start, a.episodes):
        if hasattr(core, "eps"): core.eps = max(0.05, 1.0 - ep / (0.5 * a.episodes))
        core.training = True
        t0 = time.time()
        m = episode(core, LEARN[names[ep % 3]], 1000 * a.seed + ep, f"/tmp/madrl/{a.kind}{a.seed}")
        row = {"ep": ep, "scenario": names[ep % 3], "delay": round(m["delay_per_generated_veh"], 1), "wall": round(time.time() - t0, 1)}
        if (ep + 1) % a.val_every == 0 and ep >= a.episodes // 3:
            core.training = False
            v = float(np.mean([episode(core, LEARN[n], 999, f"/tmp/madrl/{a.kind}{a.seed}v")["delay_per_generated_veh"] for n in ("L2", "L4")]))
            row["val"] = round(v, 1)
            if v < best:
                best = v; core.save(path); row["saved"] = True
        log.append(row); print(json.dumps(row), flush=True)
        if (ep + 1) % a.ckpt_every == 0:
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"core": core, "log": log, "best": best, "ep": ep}, tmp); tmp.replace(ckpt)
    if best == float("inf"): core.save(path)
    logp.write_text(json.dumps({"done": True, "best_val": best, "log": log}, indent=1))


if __name__ == "__main__":
    main()
