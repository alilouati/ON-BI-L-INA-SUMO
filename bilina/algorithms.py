"""BI-L-INA (Paper A, Sec. 4) and comparators.

BI-L-INA  : CODBA-style co-evolutionary bi-level EA.
            Upper: generational EA over u = (K, c_1..c_K), Gray-coded genes (b = ceil(log2 N) bits),
                   uniform crossover, one-bit mutation, repair, (mu+lambda) survival, cache by u.
            Lower: M_L sub-populations evolved on F1 with AIN operators (antibody-list crossover,
                   row crossover, antibody replacement, link rewiring), shared archive recombination
                   every g_c generations, stop after G_L or g_s stagnant generations; the T best distinct
                   networks are re-evaluated with F2; Q(u) = F2 of the best.
BI-RAND   : lower level replaced by random sampling of the same number of networks.
BI-F1     : Q = F1 only (no closed-loop re-evaluation inside the search).
SL-EA     : single-level EA over (u, sigma, E) with the same operators and matched F1/F2 budgets.
"""
import math, random, time
import numpy as np
from bilina.network import Net


def complexity(K, c, N):
    return K / N + float(np.mean(c)) / (N - 1)


# ============================================================================ lower level ops
def random_net(u, N, rng, weights=None):
    K, c = u[0], u[1:]
    if weights is None:
        sigma = rng.sample(range(N), K)
    else:
        sigma, avail, w = [], list(range(N)), list(weights)
        for _ in range(K):
            i = rng.choices(range(len(avail)), weights=w)[0]
            sigma.append(avail.pop(i)); w.pop(i)
    A = np.zeros((K, K), np.int8)
    for i in range(K):
        A[i, rng.sample([j for j in range(K) if j != i], c[i])] = 1
    return Net(sigma, A)


def list_crossover(p1, p2, rng):
    K = p1.K
    child = [a if a == b else None for a, b in zip(p1.sigma, p2.sigma)]
    rest = [a for a in list(p1.sigma) + list(p2.sigma) if a not in child]
    rng.shuffle(rest)
    seen = set(x for x in child if x is not None)
    it = iter([a for a in rest if not (a in seen or seen.add(a))])
    return [x if x is not None else next(it) for x in child]


def crossover(p1, p2, rng):
    sigma = list_crossover(p1, p2, rng)
    A = np.array([p1.A[i] if rng.random() < 0.5 else p2.A[i] for i in range(p1.K)], np.int8)
    return Net(sigma, A)


def mutate(net, N, rng):
    n = net.copy()
    if n.K < N and rng.random() < 0.5:           # antibody replacement
        unused = [a for a in range(N) if a not in set(n.sigma.tolist())]
        n.sigma[rng.randrange(n.K)] = rng.choice(unused)
    else:                                         # link rewiring (keeps out-degree)
        i = rng.randrange(n.K)
        ones = [j for j in range(n.K) if n.A[i, j]]
        zeros = [j for j in range(n.K) if j != i and not n.A[i, j]]
        if ones and zeros:
            n.A[i, rng.choice(ones)] = 0; n.A[i, rng.choice(zeros)] = 1
    return n


def adapt_net(net, u, N, rng):
    """Warm start: keep rows whose out-degree matches u, adjust the others."""
    n = net.copy()
    for i, ci in enumerate(u[1:]):
        ones = [j for j in range(n.K) if n.A[i, j]]
        zeros = [j for j in range(n.K) if j != i and not n.A[i, j]]
        while len(ones) > ci:
            j = ones.pop(rng.randrange(len(ones))); n.A[i, j] = 0
        while len(ones) < ci:
            j = zeros.pop(rng.randrange(len(zeros))); n.A[i, j] = 1; ones.append(j)
    return n


class LowerLevel:
    def __init__(self, scorer, f2, rng, M_L=4, size=5, G_L=20, g_s=5, g_c=5, T=3, mode="codba",
                 weights=None, use_f2=True, random_samples=250):
        self.sc, self.f2, self.rng = scorer, f2, rng
        self.M_L, self.size, self.G_L, self.g_s, self.g_c, self.T = M_L, size, G_L, g_s, g_c, T
        self.mode, self.use_f2, self.random_samples = mode, use_f2, random_samples
        self.N = scorer.N
        self.weights = weights if weights is not None else (np.asarray(scorer.pool["R"]) + 1).tolist()
        self.budget_per_run = []

    def _tour(self, pop):
        if len(pop) < 2:        # tiny U (e.g. K=1) can leave a single distinct network after de-duplication
            return pop[0]
        a, b = self.rng.sample(pop, 2)
        return a if a[0] >= b[0] else b

    def solve(self, u, warm=None):
        N, rng, f1 = self.N, self.rng, self.sc.f1
        n0 = self.sc.n_evals
        if self.mode == "random":
            n_samples = self.random_samples                # same number of F1 evaluations as a CODBA run
            cand = [random_net(u, N, rng) for _ in range(n_samples)]
            scored = [(f1(n), n) for n in cand]
        else:
            subs = []
            for s in range(self.M_L):
                pop = []
                for k in range(self.size):
                    if warm and s == 0 and k < len(warm):
                        n = adapt_net(warm[k], u, N, rng)
                    elif k < self.size // 2:
                        n = random_net(u, N, rng)
                    else:
                        n = random_net(u, N, rng, self.weights)
                    pop.append((f1(n), n))
                subs.append(pop)
            archive = {}
            def upd_archive(pop):
                for f, n in pop:
                    archive[n.canonical()] = (f, n)
            for p in subs: upd_archive(p)
            best, stagn = max(f for p in subs for f, _ in p), 0
            for g in range(1, self.G_L + 1):
                for si, pop in enumerate(subs):
                    off = []
                    for _ in range(self.size):
                        p1, p2 = self._tour(pop)[1], self._tour(pop)[1]
                        c = crossover(p1, p2, rng) if rng.random() < 0.9 else p1.copy()
                        if rng.random() < 0.9:
                            c = mutate(c, N, rng)
                        off.append((f1(c), c))
                    if g % self.g_c == 0 and archive:      # archive recombination
                        arch = sorted(archive.values(), key=lambda x: -x[0])[:10]
                        a = rng.choice(arch)[1]
                        c = crossover(rng.choice(off)[1], a, rng)
                        off.append((f1(c), c))
                    merged = {n.canonical(): (f, n) for f, n in pop + off}
                    subs[si] = sorted(merged.values(), key=lambda x: -x[0])[:self.size]
                    upd_archive(off)
                nb = max(f for p in subs for f, _ in p)
                if nb > best + 1e-9: best, stagn = nb, 0
                else: stagn += 1
                if stagn >= self.g_s:
                    break
            scored = list(archive.values())
        uniq = {}
        for f, n in sorted(scored, key=lambda x: -x[0]):
            uniq.setdefault(n.canonical(), (f, n))
        top = list(uniq.values())[:self.T]
        self.budget_per_run.append(self.sc.n_evals - n0)
        if self.use_f2:
            f2s = self.f2.evaluate([n for _, n in top])
            i = int(np.argmax(f2s))
            return top[i][1], f2s[i], top[i][0], [n for _, n in list(uniq.values())[:10]]
        return top[0][1], top[0][0], top[0][0], [n for _, n in list(uniq.values())[:10]]


# ============================================================================ upper level
def gray(v): return v ^ (v >> 1)
def ungray(g):
    v = 0
    while g: v ^= g; g >>= 1
    return v


class UpperEA:
    def __init__(self, N, rng, N_U=20, G_U=20, pc=0.9, pm=0.1, p_len=0.1):
        self.N, self.rng, self.N_U, self.G_U, self.pc, self.pm, self.p_len = N, rng, N_U, G_U, pc, pm, p_len
        self.b = math.ceil(math.log2(N))

    def random_u(self):
        K = self.rng.randint(2, self.N)
        return (K,) + tuple(self.rng.randint(1, K - 1) for _ in range(K))

    def encode(self, u):
        return [int(x) for c in u[1:] for x in format(gray(c), f"0{self.b}b")]

    def decode(self, bits):
        b = self.b
        bits = bits[: len(bits) // b * b]
        vals = [ungray(int("".join(map(str, bits[i:i + b])), 2)) for i in range(0, len(bits), b)]
        while len(vals) < 2: vals.append(self.rng.randint(1, self.N - 1))
        vals = vals[: self.N]
        K = len(vals)
        return (K,) + tuple(min(max(v, 1), K - 1) for v in vals)

    def vary(self, u1, u2):
        a, b = self.encode(u1), self.encode(u2)
        if self.rng.random() < self.pc:
            L = len(a) if self.rng.random() < 0.5 else len(b)
            child = []
            for i in range(L):
                opts = [x[i] for x in (a, b) if i < len(x)]
                child.append(self.rng.choice(opts))
        else:
            child = list(a)
        if self.rng.random() < self.pm:                    # one-bit flip
            i = self.rng.randrange(len(child)); child[i] ^= 1
        if self.rng.random() < self.p_len:                # gene insertion / deletion (K moves)
            if self.rng.random() < 0.5 and len(child) > 2 * self.b:
                i = self.rng.randrange(len(child) // self.b) * self.b; del child[i:i + self.b]
            else:
                child += [self.rng.randint(0, 1) for _ in range(self.b)]
        return self.decode(child)


def make_key(N, upper, eps, loss_of):
    """Upper-level ranking. 'ratio': F = complexity / Q (draft eq. 3).
    'eps': minimise complexity subject to loss(Q) <= (1 + eps) * best loss found so far
    (smallest network within eps of the best quality); infeasible ones ranked by quality."""
    def keyfun(records):
        if upper == "ratio":
            return lambda r: (r["F"],)
        best = min(loss_of(r["Q"]) for r in records)
        def k(r):
            ok = loss_of(r["Q"]) <= (1 + eps) * best
            return (0, complexity(r["u"][0], r["u"][1:], N), -r["Q"]) if ok else (1, -r["Q"], 0)
        return k
    return keyfun


def run_bilevel(scorer, f2, seed, N_U=20, G_U=20, lower_kw=None, warm_start=True, q="F2", log=print,
                upper="ratio", eps=0.01, loss_of=None):
    rng = random.Random(seed)
    N = scorer.N
    lower = LowerLevel(scorer, f2, rng, use_f2=(q == "F2"), **(lower_kw or {}))
    up = UpperEA(N, rng, N_U, G_U)
    cache, history = {}, []
    t0 = time.time()

    def evaluate(u):
        if u in cache:
            return cache[u]
        warm = None
        if warm_start:
            same = [v for v in cache if v[0] == u[0]]
            if same:
                v = min(same, key=lambda v: sum(abs(a - b) for a, b in zip(v[1:], u[1:])))
                warm = cache[v]["archive"]
        net, Q, F1, archive = lower.solve(u, warm)
        F = complexity(u[0], u[1:], N) / max(Q, 1e-9)
        cache[u] = {"u": u, "net": net, "Q": Q, "F1": F1, "F": F, "archive": archive}
        history.append({"u": list(u), "Q": Q, "F1": F1, "F": F, "K": u[0], "cbar": float(np.mean(u[1:]))})
        return cache[u]

    loss_of = loss_of or (lambda Q: -Q)
    keyfun = make_key(N, upper, eps, loss_of)
    pop = [evaluate(up.random_u()) for _ in range(N_U)]
    for g in range(G_U):
        off = []
        key = keyfun(list(cache.values()))
        for _ in range(N_U):
            p1 = min(rng.sample(pop, 2), key=key)
            p2 = min(rng.sample(pop, 2), key=key)
            off.append(evaluate(up.vary(p1["u"], p2["u"])))
        merged = {r["u"]: r for r in pop + off}
        key = keyfun(list(cache.values()))
        pop = sorted(merged.values(), key=key)[:N_U]
        b = pop[0]
        log(f"gen {g+1}: best F={b['F']:.4f} K={b['u'][0]} cbar={np.mean(b['u'][1:]):.2f} Q={b['Q']:.4f} "
            f"| F1 evals={scorer.n_evals} F2 sims={getattr(f2, 'n_sims', 0)} unique u={len(cache)} "
            f"t={time.time()-t0:.0f}s")
    key = keyfun(list(cache.values()))
    best = min(cache.values(), key=key)      # over every evaluated u (elitist archive)
    return {"best": best, "history": history, "f1_evals": scorer.n_evals, "f2_sims": getattr(f2, "n_sims", 0),
            "time_s": time.time() - t0, "cache": cache}


# ============================================================================ single level
def run_single_level(scorer, f2, seed, f1_budget, f2_budget_nets, pop_size=20, T=3, log=print,
                     upper="ratio", eps=0.01, loss_of=None):
    """SL-EA: one chromosome (u, sigma, E). Fitness = complexity / F1 for all; every `period`
    generations the T best are re-evaluated with F2 and enter the final selection with F2."""
    rng = random.Random(seed)
    N = scorer.N
    up = UpperEA(N, rng)
    def rand_ind():
        u = up.random_u(); return (u, random_net(u, N, rng))
    best_f1 = [1e-9]
    def fit(ind):
        u, n = ind
        f = scorer.f1(n)
        cx = complexity(u[0], u[1:], N)
        if upper == "ratio":
            return cx / max(f, 1e-9)
        best_f1[0] = max(best_f1[0], f)
        # same eps rule on the cheap fidelity: within eps of the best F1 -> rank by complexity
        return cx if (1 - f) <= (1 + eps) * (1 - best_f1[0]) else 10 + (1 - f)
    pop = [(fit(i), i) for i in (rand_ind() for _ in range(pop_size))]
    n0 = scorer.n_evals
    f2_nets, final, g = 0, [], 0
    period = max(1, int(f1_budget / max(1, f2_budget_nets / T) / pop_size))
    t0 = time.time()
    while scorer.n_evals - n0 < f1_budget:
        g += 1
        off = []
        for _ in range(pop_size):
            a = min(rng.sample(pop, 2), key=lambda x: x[0])[1]
            b = min(rng.sample(pop, 2), key=lambda x: x[0])[1]
            if a[0] == b[0] and rng.random() < 0.9:            # same u: AIN crossover
                u, n = a[0], crossover(a[1], b[1], rng)
            else:                                               # vary u, then adapt / rebuild the net
                u = up.vary(a[0], b[0])
                if u[0] == a[0][0]:
                    n = adapt_net(a[1], u, N, rng)
                else:
                    n = random_net(u, N, rng, (np.asarray(scorer.pool["R"]) + 1).tolist())
            if rng.random() < 0.9:
                n = mutate(n, N, rng)
            ind = (u, n)
            off.append((fit(ind), ind))
        pop = sorted(pop + off, key=lambda x: x[0])[:pop_size]
        if g % period == 0 and f2_nets < f2_budget_nets:
            # budget is counted in distinct networks actually simulated (as for the bi-level runs):
            # take the T best networks that have not been simulated yet
            uniq = {}
            for f, (u, n) in pop:
                if n.canonical() not in f2.cache:
                    uniq.setdefault(n.canonical(), (u, n))
            top = list(uniq.values())[:min(T, f2_budget_nets - f2_nets)]
            if top:
                qs = f2.evaluate([n for _, n in top]); f2_nets += len(top)
                for (u, n), q in zip(top, qs):
                    final.append({"u": u, "net": n, "Q": q, "F": complexity(u[0], u[1:], N) / q, "F1": scorer.f1(n)})
    if final and upper == "eps":
        lo = loss_of or (lambda Q: -Q)
        key = make_key(N, "eps", eps, lo)(final)
        best = min(final, key=key)
    else:
        best = min(final, key=lambda r: r["F"]) if final else None
    log(f"SL-EA done: gens={g} F1 evals={scorer.n_evals - n0} F2 nets={f2_nets} best F={best['F'] if best else None}")
    return {"best": best, "f1_evals": scorer.n_evals - n0, "f2_nets": f2_nets, "time_s": time.time() - t0}
