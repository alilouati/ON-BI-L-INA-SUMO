"""run(factory, scenario, seed): one controller per intersection, built by factory(J, env)."""
import time
from manet.env import MultiEnv


def run(factory, scenario, seed=0, workdir=None, name=None, keep_env=False, hook=None):
    env = MultiEnv(scenario, seed=seed, workdir=workdir)
    t0 = time.time()
    native = getattr(factory, "program_file", None)
    if native:
        env.work.mkdir(parents=True, exist_ok=True)
        env.native_program = native(env)
        env.start(); env.run(None, hook)
    else:
        env.start()
        ctrls = {J: factory(J, env) for J in env.agents}
        for J, c in ctrls.items():
            c.reset(env.agents[J])
        env.run(ctrls, hook)
    env.close()
    m = env.metrics()
    m["controller"] = name or getattr(factory, "name", "?")
    m["wall_s"] = round(time.time() - t0, 1)
    return (m, env) if keep_env else m
