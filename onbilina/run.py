"""Run one controller on one long scenario and return overall and per-block metrics."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from onbilina.longscen import LongEnv, all_scenarios, LongScenario, _blk
from onbilina.online import OnlineINA, OnlineParams, build, lib_specs
from scenarios.scenarios import TRAIN
from bilina.strategies import EPOCH


class StrategyCtrl:
    """One library strategy re-started every epoch (e.g. ACT90, the BI-L-INA default response)."""
    def __init__(self, spec, name):
        self.spec, self.name = spec, name
    def reset(self, env): self.cur, self.until = None, -1
    def decide(self, env):
        if self.cur is None or env.t >= self.until:
            self.cur = build(self.spec); self.cur.start(env); self.until = env.t + EPOCH
        return self.cur.decide(env)


def learning_stream(R=3):
    """Learning scenarios T2-T4 chained R times (used only to tune the online parameters)."""
    blocks, inc = [], []
    t = 0
    for r in range(R):
        for n in ("T2", "T3", "T4"):
            sc = TRAIN[n]
            for b0, b1, rates in sc.rate_profile():
                blocks.append(_blk(b1 - b0, rates, sc.period, sc.split, tag=f"{n}-{r + 1}"))
            for a in sc.blocked:
                for l in (0, 1):
                    inc.append((t, t + sc.block_duration, a, l))
            t += sc.duration
    return LongScenario(f"L-x{R}", blocks, inc)


def tuning_day():
    """Tuning stream (never used for testing): levels and patterns differ from U1-U7, seeds 900+."""
    return LongScenario("L-day", [_blk(3600, [400, 350, 400, 350], 0, tag="low"), _blk(3600, [1300, 900, 1200, 1000], 1, tag="peak"),
                                  _blk(3600, [650, 550, 600, 700], 0, tag="mid"), _blk(1800, [1400] * 4, 1, tag="peak2"),
                                  _blk(3600, [350] * 4, 0, tag="low2")])


def tuning_fault():
    """Tuning stream with a sensor fault (never used for testing): both detectors of A4 fail after 1 h."""
    return LongScenario("L-fault", [_blk(3600, [700, 650, 700, 650], 0, tag="ok"), _blk(3 * 3600, [700, 650, 700, 650], 0, tag="fault")],
                        failures=[(3600, 4 * 3600, "A4_in_0"), (3600, 4 * 3600, "A4_in_1")])


def tuning_fault2():
    """Tuning stream with a sensor fault under heavier demand (never used for testing): A4 detectors fail after 1 h."""
    return LongScenario("L-fault2", [_blk(3600, [1000, 950, 1000, 950], 1, tag="ok"), _blk(3 * 3600, [1000, 950, 1000, 950], 1, tag="fault")],
                        failures=[(3600, 4 * 3600, "A4_in_0"), (3600, 4 * 3600, "A4_in_1")])


def repeat_days(sc, D=3):
    """The same day profile D times in a row (online learning over several days)."""
    blocks, inc, fail = [], [], []
    for d in range(D):
        off = d * sc.duration
        blocks += [dict(b, tag=f"d{d + 1}-{b.get('tag', '')}") for b in sc.blocks]
        inc += [(t0 + off, t1 + off, a, l) for t0, t1, a, l in sc.incidents]
        fail += [(t0 + off, t1 + off, ln) for t0, t1, ln in sc.failures]
    return LongScenario(f"{sc.name}x{D}", blocks, inc, fail)


def run_long(ctrl, sc, seed, workdir="/tmp/onb"):
    env = LongEnv(sc, seed=seed, workdir=f"{workdir}/{sc.name}_{ctrl.name}_{seed}")
    t0 = time.time()
    env.start(); ctrl.reset(env)
    while not env.done():
        ph, g = ctrl.decide(env); env.apply(ph, g)
    env.close()
    m = env.metrics(); m["controller"] = ctrl.name; m["wall_s"] = round(time.time() - t0, 1)
    m["blocks"] = env.block_metrics()
    if hasattr(ctrl, "summary"): m["online"] = ctrl.summary()
    return m


def tuning_offpeak():
    """Tuning stream, off-peak (never used for testing): 4 h at 450/380 veh/h."""
    return LongScenario("L-offpeak", [_blk(4 * 3600, [450, 380, 450, 380], 0, tag="offpeak")])


def tuning_fault1():
    """Tuning stream (never used for testing): the right-lane detector of A4 fails after 1 h, 650 veh/h."""
    return LongScenario("L-fault1", [_blk(3600, [650] * 4, 0, tag="ok"), _blk(3 * 3600, [650] * 4, 0, tag="fault")],
                        failures=[(3600, 4 * 3600, "A4_in_0")])
