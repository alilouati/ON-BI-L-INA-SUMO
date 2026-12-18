import time
from tsc.env import TSCEnv


def run(controller, scenario, seed=0, workdir=None, gui=False):
    env = TSCEnv(scenario, seed=seed, workdir=workdir, gui=gui)
    native = None
    if hasattr(controller, "program_file"):
        env.native_program = "pending"
    t0 = time.time()
    if env.native_program:
        # need the program file before start
        env.native_program = None
        import tempfile
        from pathlib import Path
        env.work.mkdir(parents=True, exist_ok=True)
        env.native_program = controller.program_file(env)
        env.start()
        env.run_native()
    else:
        env.start()
        controller.reset(env)
        while not env.done():
            phase, g = controller.decide(env)
            env.apply(phase, g)
    env.close()
    m = env.metrics()
    m["controller"] = controller.name
    m["wall_s"] = round(time.time() - t0, 1)
    return m
