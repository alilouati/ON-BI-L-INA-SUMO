"""Set the data-driven activation threshold theta2 (25th percentile of state-antibody distances,
so a state activates ~a quarter of the pool) and run the RL interconnection pass."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bilina.network import distances
from bilina.network2 import load_pool2, rl_stats
p = ROOT / "results" / "bilina2" / "pool.json"
d = json.loads(p.read_text()); t = dict(np.load(ROOT / "results" / "bilina2" / "replay_strategies.npz"))
A = d["antibodies"]
pool = {k: np.array([a[k] for a in A], float) for k in ("QL", "QD", "P")}
D = distances(pool, t["QL"], t["QD"], t["P"])
d["theta2"] = float(np.percentile(D, 25)); p.write_text(json.dumps(d, indent=1))
c = t["cost"]; ps = np.unique([a["strategy"] for a in A])
print("theta2", round(d["theta2"], 1), "| oracle selection cost", c[:, ps].min(1).mean().round(1),
      "| best single", c.mean(0).min().round(1), "| FT25", c[:, 0].mean().round(1))
s = rl_stats(load_pool2())
(ROOT / "results" / "bilina2" / "rl_stats.json").write_text(json.dumps(s))
print("RL: rewards", s["R"], "pairs compared", int((np.array(s["NB"]) > 0).sum()))
