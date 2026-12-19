"""ON-BI-L-INA: an immune network that keeps learning online, i.e. while it controls traffic.

Starting point: the network designed offline by BI-L-INA (antibodies = memory cells, idiotypic links,
reward/penalty statistics of the offline learning pass). Two online processes run during control:

* fast (every 120-s epoch): reward/penalty of the fired antibody with trend correction, decayed counts
  R, P, NB (forgetting factor lam), weights m, p recomputed, links added/removed (method preview, Sec. 1.4);
* medium (event-driven): clonal generation of antibodies when an antigen is not recognised, mutation of
  the response in strategy-parameter space, closed-loop trials, maturation or apoptosis, homeostasis
  under a repertoire cap (Sec. 1.5-1.6).

Everything is model-free: only detector data of the running intersection are used.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from bilina.strategies import FixedPlan, Pressure, LongestQueue, GapActuated, EPOCH
from bilina.network2 import load_pool2
from ina.ina import traffic_status
from tsc.env import APPROACHES

ROOT = Path(__file__).resolve().parents[1]
THETA1 = 12
W_QL, W_QD, W_P = 0.5, 0.3, 0.2          # eq. (6) of Louati et al. (2018), as in BI-L-INA

# ----------------------------------------------------------------------------- strategy specs
# A response is a parameter vector of one strategy family; it is mutated in this space.
RANGES = {"FT": {"g": (15, 90)}, "MP": {"d": (10, 90), "w": (1.2, 4.0)}, "LQF": {"d": (10, 90)},
          "ACT": {"mx": (30, 150), "mn": (5, 20), "det": (10, 50)}}


def lib_specs():
    """The 17 strategies of the BI-L-INA library, in library() order, as specs."""
    L = [{"f": "FT", "g": g} for g in (25, 40, 55)]
    L += [{"f": "MP", "d": d, "b": None, "w": 1.0} for d in (20, 30, 45, 60)]
    L += [{"f": "MP", "d": 45, "b": i, "w": 2.0} for i in range(4)]
    L += [{"f": "LQF", "d": d} for d in (30, 45, 60)]
    L += [{"f": "ACT", "mx": m, "mn": 12, "det": 25} for m in (45, 60, 90)]
    return L


def build(spec):
    f = spec["f"]
    if f == "FT": return FixedPlan(int(spec["g"]))
    if f == "MP":
        s = Pressure(int(spec["d"]), boost=spec["b"], w=float(spec["w"]))
        s.name = f"MP{int(spec['d'])}" + (f"+{APPROACHES[spec['b']]}" if spec["b"] is not None else "") \
            + (f"(w{spec['w']:.1f})" if spec["b"] is not None and abs(spec["w"] - 2.0) > 1e-6 else "")
        return s
    if f == "LQF": return LongestQueue(int(spec["d"]))
    if f == "ACT":
        s = GapActuated(int(spec["mx"]), min_green=int(spec.get("mn", 12)), det=float(spec.get("det", 25)))
        if (spec.get("mn", 12), spec.get("det", 25)) != (12, 25):
            s.name = f"ACT{int(spec['mx'])}/{int(spec.get('mn', 12))}/{int(spec.get('det', 25))}"
        return s
    raise KeyError(f)


def spec_name(spec):
    return build(spec).name


# ----------------------------------------------------------------------------- parameters
@dataclass
class OnlineParams:
    lam: float = 0.98            # forgetting factor
    beta: float = 0.1            # trend smoothing
    eps_link: float = 0.05       # link removal threshold
    k: int = 2                   # unmatched epochs before cloning
    n_min: int = 5               # poor-antibody trigger: firings
    pi: float = 0.7              # poor-antibody trigger: decayed penalty ratio
    n_c: int = 3                 # clones per generation
    sigma0: float = 0.2          # base mutation size
    p_a: float = 0.5             # priority redirected to the longest queue
    p_f: float = 0.0             # family switch inside hypermutation
    n_edit: int = 2              # receptor editing: clones that receive a strategy of another family
    eps_trial: float = 0.5       # trial probability of an activated naive clone
    n: int = 4                   # trials before maturation
    t_age: int = 120             # max age of a naive clone (epochs)
    n_max: int = 16              # repertoire cap (memory + mature)
    learn_weights: bool = True   # fast loop on/off
    clonal: bool = True          # medium loop on/off
    protect_memory: bool = True  # memory cells never removed
    start: str = "bilevel"       # bilevel | random | empty
    w_thru: float = 0.5          # weight of the throughput advantage in mixadv
    reward: str = "mixadv"         # adv (state-conditioned advantage) | throughput | delay | fluidity | mix
    lam_b: float = 0.995         # forgetting of the baseline model (recursive least squares)
    gate_theta1: bool = False    # consult the network only when a queue >= theta1 (as in BI-L-INA)
    danger: bool = True          # danger signal (sustained throughput drop) re-opens exploration under congestion
    delta_d: float = 0.15        # danger threshold on the throughput drop
    sensor_danger: bool = True   # damage signal: all detectors of an approach silent for t_silent s while the junction serves traffic
    t_silent: float = 600.0
    w_thru_danger: float = 1.0   # under a damage signal the halting counts are unreliable: reward = throughput advantage
    damage_ft: int = 2           # under a damage signal, receptor editing gives the first damage_ft clones fixed-time responses
    h_low: float = 16.0          # calm gate: no generation or trials while the mean halting count is below h_low (0 = off)
    safe: bool = True            # generate and try clones only in light traffic (no queue >= theta1)
    theta_c: float = 0.3         # activation radius of online clones, as a fraction of theta2
    theta_c_danger: float = 0.8  # wider radius while a danger signal is on (inflammation widens recruitment)
    cooldown: int = 30           # epochs before a parent whose clones all failed is cloned again
    concurrent: bool = False     # allow several clone families on trial at once (one per antigen region)
    margin: float = 0.10         # a clone must beat its parent by this mean reward
    trial_window: int = 3         # a naive clone, once fired, runs for this many consecutive epochs
    parent: str = "default"      # unmatched antigen: clone the default response | the nearest antibody


@dataclass
class Antibody:
    QL: np.ndarray
    QD: np.ndarray
    P: float
    spec: dict
    kind: str                    # memory | naive | mature
    parent: int = -1             # uid of the parent
    family: int = -1             # clone family id
    born: int = 0                # epoch of birth
    trials: int = 0
    rsum: float = 0.0            # sum of trial rewards (naive clones)
    S: float = 0.0               # decayed reward sum (all firings)
    C: float = 0.0               # decayed firing count
    uid: int = 0
    next_gen: int = 0            # epoch from which this antibody may be cloned again


class OnlineINA:
    """Closed-loop controller (one intersection). Same decide()/reset() API as the Paper A controllers."""
    def __init__(self, period, params=None, design=ROOT / "results" / "bilina2" / "design_bilina-act90_s1.json",
                 pool_path=ROOT / "results" / "bilina2" / "pool.json", seed=0, name="ON-BI-L-INA"):
        self.p = params or OnlineParams()
        self.P, self.name, self.seed = period, name, seed
        self.design_path, self.pool_path = design, pool_path

    # --------------------------------------------------------------------- set-up
    def reset(self, env):
        p = self.p
        self.rng = np.random.default_rng(self.seed)
        if getattr(self, "pool_override", None) is not None:       # corridor agent (MA-BI-L-INA design)
            pool, dsg = self.pool_override, self.design_override
        else:
            pool = load_pool2(self.pool_path)
            dsg = json.loads(Path(self.design_path).read_text())
        self.theta2 = float(pool["theta2"])
        specs = lib_specs()
        self.default_spec = specs[int(dsg.get("default", pool["default"]))]
        self.lib_specs = specs
        if p.start == "bilevel":
            sigma = list(dsg["net"]["sigma"]); A = np.array(dsg["net"]["A"])
        elif p.start == "random":
            K = len(dsg["net"]["sigma"])
            sigma = list(self.rng.choice(len(pool["P"]), K, replace=False)); A = 1 - np.eye(K, dtype=int)
        elif p.start == "full":                       # the whole immune memory, all links (no design)
            sigma = list(range(len(pool["P"]))); A = 1 - np.eye(len(sigma), dtype=int)
        else:
            sigma, A = [], np.zeros((0, 0), int)
        self.abs, self.uid = [], 0
        for i in sigma:
            self._add(Antibody(pool["QL"][i].copy(), pool["QD"][i].copy(), float(pool["P"][i]),
                               dict(specs[int(pool["strategy"][i])]), "memory"))
        K = len(self.abs); cap = max(p.n_max, K) + p.n_c * 4 + 4
        self.R, self.Pn, self.NB = np.zeros(cap), np.zeros(cap), np.zeros((cap, cap))
        self.E = np.zeros((cap, cap), bool)          # links x->y
        for a, i in enumerate(sigma):
            self.R[a], self.Pn[a] = pool["R"][i], pool["Pen"][i]
            for b, j in enumerate(sigma):
                self.NB[a, b] = pool["NB"][i][j]
                if A[a, b]: self.E[a, b] = True
        self.slots = list(range(K))                  # slot index of each live antibody (same order as abs)
        self.free = list(range(K, cap))
        self.rbar, self.epoch, self.unmatched, self.family = 0.0, 0, 0, 0
        self.sbar, self.n_out, self.n_out_prev = None, 0, 0
        self.hbar, self.h_int, self.h_int_prev, self.t_prev = None, 0.0, 0.0, 0
        self.bw, self.sw, self.bP, self.bn = np.zeros(3), np.zeros(3), np.eye(3) * 1e3, 0
        self.def_S, self.def_C = 0.0, 0.0                 # decayed reward of the default response
        self.lock_uid, self.lock_left = -1, 0
        self.sslow, self.dcount, self.danger_on, self.halt_now = None, 0, False, 0.0
        self.last_seen, self.damage, self.lanes, self.damage_new = {}, False, None, False
        self.def_next_gen = 0
        self.cur, self.until, self.prev = None, -1, None   # prev = (slot or -1, uid, E_t, r_prev)
        self.log, self.events = [], []
        self.w0 = self._weights()[0].copy()

    def _add(self, ab):
        ab.uid = self.uid; self.uid += 1
        self.abs.append(ab)
        return ab

    # --------------------------------------------------------------------- helpers
    def _dist(self, QL, QD):
        if not self.abs: return np.zeros(0)
        Q = np.array([a.QL for a in self.abs]); D = np.array([a.QD for a in self.abs]); P = np.array([a.P for a in self.abs])
        return W_QL * np.abs(Q - QL).sum(1) + W_QD * np.abs(D - QD).sum(1) + W_P * np.abs(P - self.P)

    def _sim(self, d):
        th = np.array([self.theta2 if a.kind == "memory" else self.theta2 * (self.p.theta_c_danger if self.danger_on else self.p.theta_c) for a in self.abs])
        return np.where(d <= th, 1.0 - d / th, 0.0)

    def _weights(self):
        """m[x,y], p[x,y] over live slots (eq. 6)."""
        s = np.array(self.slots, int)
        if len(s) == 0: return np.zeros((0, 0)), np.zeros((0, 0))
        R, Pn, NB = self.R[s], self.Pn[s], self.NB[np.ix_(s, s)]
        M = R[None, :] * NB                      # m_xy = R_y NB(x->y)
        S = Pn[None, :] * NB.T                   # p_xy = P_y NB(y->x)  (y suppressed by x)
        np.fill_diagonal(M, 0); np.fill_diagonal(S, 0)
        M = M / M.max() if M.max() > 0 else M
        S = S / S.max() if S.max() > 0 else S
        return M, S

    def _concentration(self, sim):
        s = np.array(self.slots, int)
        M, S = self._weights()
        E = self.E[np.ix_(s, s)]
        stim = (E * M).sum(0)                    # incoming links x->y
        supp = (E.T * S).sum(0)                  # links y->x: y suppressed by x
        return sim + stim - supp

    def _remove(self, idx):
        sl = self.slots[idx]
        self.R[sl] = self.Pn[sl] = 0; self.NB[sl, :] = self.NB[:, sl] = 0; self.E[sl, :] = self.E[:, sl] = False
        self.free.append(sl)
        del self.abs[idx]; del self.slots[idx]

    def _idx(self, uid):
        for i, a in enumerate(self.abs):
            if a.uid == uid: return i
        return -1

    # --------------------------------------------------------------------- fast loop
    def _learn(self, E_now):
        """Score the epoch that just ended (eq. 3) and update counts, weights and links (eqs. 4-6)."""
        p = self.p
        if self.prev is None: return
        idx_prev, uid_prev, E_prev, r_before, uid_before = self.prev
        dq = (E_prev - E_now) / max(E_prev, 1.0)                  # fluidity change (Louati et al. 2018)
        served = self.n_out - self.n_out_prev                       # vehicles discharged in the epoch
        ds = 0.0 if self.sbar is None else (served - self.sbar) / max(self.sbar, 1.0)
        # danger signal: throughput well below its slow trend for two epochs in a row
        if self.sslow is not None and served < (1 - p.delta_d) * self.sslow and E_now >= max(E_prev, 1.0):
            self.dcount += 1
        else:
            self.dcount = 0
        self.danger_on = self.dcount >= 2 or (self.danger_on and self.dcount >= 1) or self.damage
        self.sslow = served if self.sslow is None else 0.98 * self.sslow + 0.02 * served
        self.sbar = served if self.sbar is None else (1 - p.beta) * self.sbar + p.beta * served
        h = (self.h_int - self.h_int_prev) / max(self.t - self.t_prev, 1)   # mean halting vehicles (delay rate)
        h = 0.5 * h + 0.5 * E_now                  # plus the queue left at the end of the epoch
        dh = 0.0 if self.hbar is None else (self.hbar - h) / max(self.hbar, 1.0)
        self.hbar = h if self.hbar is None else (1 - p.beta) * self.hbar + p.beta * h
        # state-conditioned advantage: outcome of the epoch against the outcome the default response is
        # expected to give from the same starting state (linear model fitted online on default epochs)
        x = np.array([1.0, E_prev, np.sqrt(E_prev)])
        hhat = float(x @ self.bw) if self.bn >= 10 else h
        shat = float(x @ self.sw) if self.bn >= 10 else served
        da = (hhat - h) / max(self.hbar if self.hbar is not None else h, 5.0)
        dsa = (served - shat) / max(self.sbar if self.sbar is not None else served, 5.0)
        if uid_prev == -1:                                          # update the baselines on default epochs (RLS)
            Px = self.bP @ x; k = Px / (p.lam_b + x @ Px)
            self.bw = self.bw + k * (h - x @ self.bw); self.sw = self.sw + k * (served - x @ self.sw)
            self.bP = (self.bP - np.outer(k, Px)) / p.lam_b; self.bn += 1
        wt = p.w_thru_danger if self.damage else p.w_thru
        delta = {"fluidity": dq, "throughput": ds, "delay": dh, "mix": 0.5 * (dh + ds), "adv": da,
                 "mixadv": (1 - wt) * da + wt * dsa}[p.reward]
        if p.reward in ("throughput", "delay", "mix", "adv", "mixadv"):
            self.rbar = 0.0                                          # already measured against their trends
        r = delta - self.rbar
        self.rbar = (1 - p.beta) * self.rbar + p.beta * delta
        i = self._idx(uid_prev) if uid_prev >= 0 else -1
        if p.learn_weights:
            self.R *= p.lam; self.Pn *= p.lam; self.NB *= p.lam
        for a in self.abs:
            a.S *= p.lam; a.C *= p.lam
        self.def_S *= p.lam; self.def_C *= p.lam
        if uid_prev == -1:
            self.def_S += r; self.def_C += 1
        if i >= 0:
            ab, sl = self.abs[i], self.slots[i]
            ab.S += r; ab.C += 1
            if ab.kind == "naive":
                ab.wsum = getattr(ab, "wsum", 0.0) + r; ab.wn = getattr(ab, "wn", 0) + 1
                if ab.wn >= p.trial_window or self.lock_left == 0 or self.lock_uid != ab.uid:
                    ab.trials += 1; ab.rsum += ab.wsum / ab.wn; ab.wsum, ab.wn = 0.0, 0
            if p.learn_weights:
                if r > 0: self.R[sl] += 1
                else: self.Pn[sl] += 1
                j = self._idx(uid_before) if uid_before >= 0 else -1
                if j >= 0 and j != i and r_before is not None:
                    x, y = self.slots[j], sl
                    if r > r_before: self.NB[x, y] += 1
                    else: self.NB[y, x] += 1
                    self.E[x, y] = self.E[y, x] = True
        if p.learn_weights:
            s = np.array(self.slots, int)
            if len(s):
                sub = self.NB[np.ix_(s, s)]
                dead = (sub < p.eps_link) & (sub.T < p.eps_link)
                Es = self.E[np.ix_(s, s)]; Es[dead] = False; self.E[np.ix_(s, s)] = Es
        self.last_r = r
        return r

    # --------------------------------------------------------------------- medium loop
    def _mutate(self, spec, rho, QL):
        p, rng = self.p, self.rng
        if rng.random() < p.p_f:
            spec = dict(self.lib_specs[int(rng.integers(len(self.lib_specs)))])
        else:
            spec = dict(spec)
        sig = p.sigma0 * (1.0 - rho)
        for k, (lo, hi) in RANGES[spec["f"]].items():
            v = spec[k] + rng.normal(0, max(sig, 1e-3)) * (hi - lo)
            v = float(np.clip(v, lo, hi))
            spec[k] = round(v, 1) if k == "w" else int(round(v))
        if spec["f"] == "MP" and rng.random() < p.p_a:
            spec["b"] = int(np.argmax(QL))
            spec["w"] = max(spec["w"], 1.5)
        return spec

    def _clone(self, QL, QD, parent_idx):
        """parent_idx >= 0: clone that antibody; -1: clone the default response, which is what currently
        handles the unrecognised antigen."""
        p = self.p
        if parent_idx >= 0:
            par = self.abs[parent_idx]; sp = self.slots[parent_idx]
            rho = self.R[sp] / (self.R[sp] + self.Pn[sp]) if (self.R[sp] + self.Pn[sp]) > 0 else 0.5
            par_spec, par_uid = par.spec, par.uid
        else:
            par_spec, par_uid, rho = self.default_spec, -1, 0.0
        self.family += 1
        made = []
        others = sorted({sp["f"] for sp in self.lib_specs if sp["f"] != par_spec["f"]})
        order = [others[j] for j in self.rng.permutation(len(others))]
        if self.damage and p.damage_ft > 0 and "FT" in others:
            # a silent detector starves its approach under actuated responses; fixed-time responses ignore detectors
            order = ["FT"] * p.damage_ft + [f for f in order if f != "FT"]
        for c in range(p.n_c):
            if not self.free: break
            if c < p.n_edit:      # receptor editing: a response of another family (one per family), hypermutated
                fams = [sp for sp in self.lib_specs if sp["f"] == order[c % len(order)]]
                spec = self._mutate(fams[int(self.rng.integers(len(fams)))], 0.5, QL)
            else:
                spec = self._mutate(par_spec, rho, QL)
            ab = self._add(Antibody(QL.copy(), QD.copy(), float(self.P), spec, "naive", parent=par_uid,
                                    family=self.family, born=self.epoch))
            sl = self.free.pop(0); self.slots.append(sl)
            if parent_idx >= 0:
                ps = self.slots[parent_idx]
                self.E[sl, :] = self.E[ps, :]; self.E[:, sl] = self.E[:, ps]; self.E[sl, ps] = self.E[ps, sl] = True
            made.append(spec_name(spec))
        self.events.append({"t": self.t, "epoch": self.epoch, "event": "clone", "parent": spec_name(par_spec),
                            "clones": made, "family": self.family})

    def _mature(self):
        """Close finished clone families: keep the best clone if it beats its parent, remove the others."""
        p = self.p
        fams = {}
        for a in self.abs:
            if a.kind == "naive": fams.setdefault(a.family, []).append(a)
        for f, members in fams.items():
            old = all(self.epoch - a.born > p.t_age for a in members)
            done = all(a.trials >= p.n for a in members)
            if not (done or old): continue
            tried = [a for a in members if a.trials >= (p.n if done else max(2, p.n - 1))]
            par_i = self._idx(members[0].parent) if members[0].parent >= 0 else -1
            if members[0].parent == -1:
                # the advantage is measured against the default response itself, so its mean is 0
                par_mean = 0.0 if p.reward in ("adv", "mixadv") else (self.def_S / self.def_C if self.def_C > 0.5 else 0.0)
            else:
                par_mean = (self.abs[par_i].S / self.abs[par_i].C) if par_i >= 0 and self.abs[par_i].C > 0.5 else 0.0
            best = max(tried, key=lambda a: a.rsum / a.trials) if tried else None
            keep = best if best is not None and best.rsum / best.trials >= par_mean + p.margin else None
            if par_i >= 0:
                self.abs[par_i].next_gen = self.epoch + (0 if keep else p.cooldown)
            elif members[0].parent == -1 and not keep:
                self.def_next_gen = self.epoch + p.cooldown
            for a in members:
                if a is keep:
                    a.kind = "mature"; a.next_gen = self.epoch
                else:
                    self._remove(self._idx(a.uid))
            self.events.append({"t": self.t, "epoch": self.epoch, "event": "mature" if keep else "apoptosis",
                                "family": f, "kept": spec_name(keep.spec) if keep else None,
                                "mean_r": (keep.rsum / keep.trials) if keep else None, "parent_mean": par_mean,
                                "tried": [(spec_name(a.spec), a.trials, round(a.rsum / max(a.trials, 1), 3)) for a in members]})
            self._homeostasis()

    def _homeostasis(self):
        p = self.p
        live = [a for a in self.abs if a.kind != "naive"]
        while len(live) > p.n_max:
            cand = [a for a in live if a.kind == "mature" or not p.protect_memory]
            if not cand: break
            worst = min(cand, key=lambda a: a.S / a.C if a.C > 0.5 else 0.0)
            self._remove(self._idx(worst.uid))
            self.events.append({"t": self.t, "epoch": self.epoch, "event": "homeostasis", "removed": spec_name(worst.spec)})
            live = [a for a in self.abs if a.kind != "naive"]

    # --------------------------------------------------------------------- control
    def _choose(self, env):
        p = self.p
        if self.lock_left > 0:
            i = self._idx(self.lock_uid)
            light_now = not (traffic_status(env) >= THETA1).any() or (p.danger and self.danger_on)
            if i >= 0 and self.abs[i].kind == "naive" and (light_now or not p.safe):
                self.lock_left -= 1
                return i
            self.lock_left = 0
            if i >= 0 and getattr(self.abs[i], "wn", 0) > 0:       # close the interrupted window
                a = self.abs[i]; a.trials += 1; a.rsum += a.wsum / a.wn; a.wsum, a.wn = 0.0, 0
        ts = traffic_status(env)
        QL, QD = env.approach_pathogen()
        QL, QD = np.asarray(QL, float), np.asarray(QD, float)
        gate = p.gate_theta1 or not (p.learn_weights or p.clonal)     # frozen mode = BI-L-INA exactly
        if (gate and not (ts >= THETA1).any()) or not self.abs:
            self.unmatched = 0
            return -1
        d = self._dist(QL, QD)
        sim = self._sim(d)
        if not (ts >= THETA1).any():
            # memory cells keep the BI-L-INA activation rule (only under a disturbance); online clones also
            # cover light traffic
            sim = np.where([a.kind == "memory" for a in self.abs], 0.0, sim)
        act = sim > 0
        if p.clonal:
            if not act.any(): self.unmatched += 1
            else: self.unmatched = 0
            on_trial = any(a.kind == "naive" for a in self.abs)
            light = not (ts >= THETA1).any() or (p.danger and self.danger_on)
            if p.safe and not light:
                on_trial = True                 # no generation under congestion
            if self._calm():
                on_trial = True                 # no generation when the traffic is already fluid
            if p.concurrent and (light or not p.safe):
                on_trial = any(a.kind == "naive" and act[i] for i, a in enumerate(self.abs))
            if self.bn < 20: on_trial = True          # wait for the reward baseline
            if self.damage_new and self.bn >= 20:
                # damage: clear naive clones made before the damage and generate a new family at once
                for a in [a for a in self.abs if a.kind == "naive"]:
                    self._remove(self._idx(a.uid))
                self.lock_left = 0
                self._clone(QL, QD, -1); self.damage_new = False; self.unmatched = 0
                d = self._dist(QL, QD); sim = self._sim(d); act = sim > 0
                on_trial = True
            if not on_trial and self.unmatched >= p.k and self.epoch >= self.def_next_gen:
                self._clone(QL, QD, -1 if p.parent == "default" else int(np.argmin(d))); self.unmatched = 0
                d = self._dist(QL, QD); sim = self._sim(d); act = sim > 0
            elif not on_trial and act.any():
                # affinity maturation: the antibody that would fire is cloned again (successive generations),
                # unless its last generation failed recently (cooldown); memory cells are cloned when they
                # keep being penalised (poor-antibody trigger)
                A = np.where(act, self._concentration(sim), -np.inf); i = int(np.argmax(A)); sl = self.slots[i]
                n = self.R[sl] + self.Pn[sl]
                ab = self.abs[i]
                again = ab.kind == "mature" and self.epoch >= ab.next_gen and ab.C >= 2
                poor = ab.C >= p.n_min * 0.5 and n > 0 and self.Pn[sl] / n > p.pi and self.epoch >= ab.next_gen
                if again or poor:
                    self._clone(QL, QD, i)
                    d = self._dist(QL, QD); sim = self._sim(d); act = sim > 0
        if not act.any():
            return -1
        naive = [i for i, a in enumerate(self.abs) if a.kind == "naive" and act[i]]
        if p.safe and (ts >= THETA1).any() and not (p.danger and self.danger_on):
            naive = []                          # no trials under congestion
        if self._calm():
            naive = []                          # no trials when the traffic is already fluid
        if naive and self.rng.random() < p.eps_trial:
            i = min(naive, key=lambda i: self.abs[i].trials)
            self.lock_uid, self.lock_left = self.abs[i].uid, p.trial_window - 1
            return i
        A = np.where(act, self._concentration(sim), -np.inf)
        return int(np.argmax(A))

    def _calm(self):
        return self.p.h_low > 0 and self.hbar is not None and self.hbar < self.p.h_low and not self.damage

    def _watch_sensors(self, env):
        """Damage signal (danger theory): a lane detector that reports no vehicle for t_silent seconds while
        the junction keeps serving traffic is treated as damaged tissue."""
        if self.lanes is None:
            self.lanes = list(getattr(env, "in_lanes", [f"{a}_in_{l}" for a in APPROACHES for l in (0, 1)]))
        for ln in self.lanes:
            if ln not in self.last_seen or env.lane_count(ln) > 0:
                self.last_seen[ln] = env.t

    def decide(self, env):
        if self.p.sensor_danger and self.p.clonal:
            self._watch_sensors(env)
        if self.cur is None or env.t >= self.until:
            if self.p.sensor_danger and self.p.clonal:
                busy = self.sbar is not None and self.sbar >= 10
                was = self.damage
                # damage = every detector of one approach silent (a single silent lane is still covered by its neighbour)
                appr = {}
                for ln, t0 in self.last_seen.items():
                    appr.setdefault(ln.rsplit("_", 1)[0], []).append(env.t - t0 >= self.p.t_silent)
                self.damage = busy and any(all(v) for v in appr.values())
                if self.damage and not was and self.p.damage_ft > 0:
                    self.damage_new = True
            self.t = env.t
            self.P = getattr(env, "period", self.P)
            E_now = float(traffic_status(env).sum()); self.halt_now = E_now
            self.n_out_prev, self.n_out = self.n_out, getattr(env, "n_arrived", 0)
            self.h_int_prev, self.h_int = self.h_int, getattr(env, "halt_int", 0.0)
            r = self._learn(E_now)
            self.t_prev = env.t
            if self.p.clonal: self._mature()
            i = self._choose(env)
            spec = self.abs[i].spec if i >= 0 else self.default_spec
            uid = self.abs[i].uid if i >= 0 else -1
            # remember the previous antibody and its reward for the NB comparison
            prev_uid = self.prev[1] if self.prev else -1
            self.prev = (i, uid, E_now, r if prev_uid >= 0 else None, prev_uid)
            M, _ = self._weights()
            self.log.append({"t": env.t, "epoch": self.epoch, "ab": uid, "kind": self.abs[i].kind if i >= 0 else "default",
                             "strategy": spec_name(spec), "r": None if r is None else round(float(r), 4),
                             "E": E_now, "K": sum(a.kind != "naive" for a in self.abs),
                             "naive": sum(a.kind == "naive" for a in self.abs), "links": int(self.E.sum()),
                             "wsum": round(float(M.sum()), 4)})
            self.cur = build(spec); self.cur.start(env); self.until = env.t + EPOCH
            self.epoch += 1
        return self.cur.decide(env)

    def summary(self):
        return {"K_final": sum(a.kind != "naive" for a in self.abs),
                "n_clone_events": sum(e["event"] == "clone" for e in self.events),
                "n_matured": sum(e["event"] == "mature" for e in self.events),
                "n_apoptosis": sum(e["event"] == "apoptosis" for e in self.events),
                "repertoire": [(a.kind, spec_name(a.spec)) for a in self.abs]}
