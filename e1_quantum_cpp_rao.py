"""E1 - Re-implementation of the quantum coverage path planning of Rao & Sodhi [1]
and the extended version [21] (grid-edge encoding, SBF mixer), with the DFS and
simulated annealing baselines used in [21].

Two QAOA variants are compared on the same 3x3 instances:
  (a) Constrained QAOA as in [1]/[21]: starts from a valid path and uses the
      simultaneous-bit-flip (SBF) mixer, so it only ever visits valid paths.
  (b) Penalty QUBO + standard X-mixer QAOA (the formulation [21] leaves as
      future work), with the node-degree rule written as a quadratic penalty.
Also: the penalty-weight sweep motivated by [15], and the multi-robot SA runs
on 4x4 / 5x5 grids that [21] reports (QAOA there needs ~40+ qubits).
"""
import json, time, itertools
import numpy as np
from scipy.optimize import minimize
from core.grid import Grid
from core.qaoa_sim import QUBO, qaoa_probs, normalise

rng0 = np.random.default_rng(7)
R_COVER = 2.0          # reward per edge (coverage), > any edge weight
OUT = {}


def make_instance(name):
    g = Grid(3, 3)
    w = np.round(rng0.uniform(0.1, 1.0, g.E), 2)          # travel cost per edge
    if name == "A_free":
        return g, w, g.nid(0, 0), g.nid(2, 2), ()
    return g, w, g.nid(0, 0), g.nid(1, 0), (g.nid(1, 1),)  # obstacle at centre


def edge_cost(x, w):
    return float(np.dot(x, w))


# ------------------------------------------------------------- baselines
def dfs_optimum(g, w, s, t, blocked):
    t0 = time.perf_counter()
    paths = g.all_simple_paths(s, t, blocked)
    full = [p for p in paths if g.covers_all(p, blocked)]
    best = min(full, key=lambda p: edge_cost(p, w))
    return paths, full, best, time.perf_counter() - t0


def sbf_reachable(g, start, s, t, blocked):
    """BFS over valid paths using SBF moves only (checks the claim in [21])."""
    seen, frontier = {start}, [start]
    while frontier:
        nxt = []
        for x in frontier:
            for c in range(len(g.cells)):
                y = g.sbf(x, c)
                if y not in seen and g.is_path(y, s, t, blocked):
                    seen.add(y)
                    nxt.append(y)
        frontier = nxt
    return seen


def initial_path(g, s, t, blocked):
    """Trivial valid path set with X gates in [1]: the shortest one found by DFS."""
    return min(g.all_simple_paths(s, t, blocked), key=sum)


# ------------------------------------------------------- penalty QUBO
def build_qubo(g, w, s, t, blocked, P):
    q = QUBO(g.E)
    for k, (a, b) in enumerate(g.edges):
        q.add_linear(k, w[k] + (3.0 if a in blocked or b in blocked else 0.0))
    for v in range(len(g.nodes)):
        target = 1 if v in (s, t) else (0 if v in blocked else 2)
        inc = g.incident(v)
        q.add_squared_penalty(inc, [1] * len(inc), target, P)
    return q


def optimise(fun, dim, starts=12, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        x0 = np.concatenate([rng.uniform(0, np.pi, dim // 2), rng.uniform(0, np.pi / 2, dim // 2)])
        r = minimize(fun, x0, method="COBYLA", options={"maxiter": 400, "rhobeg": 0.3})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def penalty_qaoa(g, w, s, t, blocked, P, p, opt_idx):
    q = build_qubo(g, w, s, t, blocked, P)
    costs = q.all_costs()
    cn = normalise(costs)
    X = (np.arange(len(costs))[:, None] >> np.arange(g.E)) & 1
    valid = np.array([g.is_path(x, s, t, blocked) and g.covers_all(x, blocked) for x in X])
    deg_ok = np.array([_degree_ok(g, x, s, t, blocked) for x in X])
    par = optimise(lambda th: qaoa_probs(cn, th) @ cn, 2 * p, seed=p)
    pr = qaoa_probs(cn, par)
    gs = int(np.argmin(costs))
    return dict(P_opt=float(pr[opt_idx]), P_valid=float(pr[valid].sum()),
                P_degree_ok=float(pr[deg_ok].sum()),
                n_valid=int(valid.sum()), n_degree_ok=int(deg_ok.sum()),
                ground_state_valid=bool(valid[gs]),
                optimum_rank=int((costs < costs[opt_idx] - 1e-9).sum()) + 1,
                most_likely_valid=bool(valid[int(np.argmax(pr))]))


def _degree_ok(g, x, s, t, blocked):
    d = g.degrees(x)
    for v in range(len(d)):
        target = 1 if v in (s, t) else (0 if v in blocked else 2)
        if d[v] != target:
            return False
    return True


# ------------------------------------------------- constrained SBF-QAOA
def sbf_qaoa(g, w, s, t, blocked, p, best):
    # Obstacles enter through edge weights, as in [21]; blocking them outright
    # freezes the SBF mixer when every 2x2 cell touches the obstacle (see main).
    space = sorted(sbf_reachable(g, initial_path(g, s, t, ()), s, t, ()))
    index = {x: i for i, x in enumerate(space)}
    m = len(space)
    H = np.zeros((m, m))
    for x in space:
        for c in range(len(g.cells)):
            y = g.sbf(x, c)
            if y in index:
                H[index[y], index[x]] = 1.0
    evals, evecs = np.linalg.eigh(H)
    obst = np.array([3.0 if (a in blocked or b in blocked) else 0.0 for a, b in g.edges])
    cost = np.array([edge_cost(x, w + obst) - R_COVER * sum(x) for x in space])
    cn = normalise(cost)
    init = np.zeros(m, complex)
    init[index[initial_path(g, s, t, ())]] = 1

    def state(th):
        psi = init.copy()
        for gm, bt in zip(th[:p], th[p:]):
            psi = psi * np.exp(-1j * gm * cn)
            psi = evecs @ (np.exp(-1j * bt * evals) * (evecs.T @ psi))
        return psi

    par = optimise(lambda th: (np.abs(state(th)) ** 2) @ cn, 2 * p, seed=10 + p)
    pr = np.abs(state(par)) ** 2
    return dict(P_opt=float(pr[index[best]]), subspace_size=m,
                subspace_optimum_is_dfs_best=bool(int(np.argmin(cost)) == index[best]),
                P_valid=1.0, most_likely_is_opt=bool(int(np.argmax(pr)) == index[best]))


# ---------------------------------------------------- simulated annealing
def sa_qubo(q, n, steps, rng):
    x = rng.integers(0, 2, n)
    def f(z):
        v = q.const + z @ q.h
        for (i, j), ww in q.J.items():
            v += ww * z[i] * z[j]
        return v
    fx, T0 = f(x), 2.0
    best, fb = x.copy(), fx
    for k in range(steps):
        T = T0 * (1 - k / steps) + 1e-3
        i = rng.integers(n)
        x[i] ^= 1
        fy = f(x)
        if fy <= fx or rng.random() < np.exp(-(fy - fx) / T):
            fx = fy
            if fx < fb:
                best, fb = x.copy(), fx
        else:
            x[i] ^= 1
    return tuple(int(v) for v in best)


# ------------------------------------------- multi-robot SA as in [21]
def multi_robot(nsize, rng, runs=30, steps=4000):
    g = Grid(nsize, nsize)
    w = np.round(rng.uniform(0.1, 1.0, g.E), 2)
    ends = [(g.nid(0, 0), g.nid(0, nsize - 1)), (g.nid(nsize - 1, 0), g.nid(nsize - 1, nsize - 1))]
    LAM, MU = 1.0, 2.0

    def obj(xs):
        cov = set().union(*[g.path_nodes(x) for x in xs])
        overlap = len(g.path_nodes(xs[0]) & g.path_nodes(xs[1]))
        lens = [sum(x) for x in xs]
        return (sum(edge_cost(x, w) for x in xs) - R_COVER * len(cov)
                + LAM * abs(lens[0] - lens[1]) + MU * overlap), len(cov)

    starts = [initial_path(g, s, t, ()) for s, t in ends]
    t0 = time.perf_counter()
    results = []
    for _ in range(runs):
        xs = [list(x) for x in starts]
        fx, _ = obj(xs)
        best = (fx, [tuple(x) for x in xs])
        for k in range(steps):
            T = 3.0 * (1 - k / steps) + 1e-3
            r, c = rng.integers(2), rng.integers(len(g.cells))
            y = g.sbf(xs[r], c)
            if not g.is_path(y, *ends[r]):
                continue
            cand = [list(y) if i == r else xs[i] for i in range(2)]
            fy, _ = obj(cand)
            if fy <= fx or rng.random() < np.exp(-(fy - fx) / T):
                xs, fx = cand, fy
                if fx < best[0]:
                    best = (fx, [tuple(x) for x in xs])
        results.append(best)
    sa_time = (time.perf_counter() - t0) / runs
    out = dict(grid=f"{nsize}x{nsize}", robots=2, edge_qubits_penalty=2 * g.E,
               sa_best=round(min(r[0] for r in results), 3),
               sa_best_coverage=f"{obj(min(results)[1])[1]}/{nsize*nsize}",
               sa_time_s=round(sa_time, 3))
    if nsize == 4:     # exhaustive check is still affordable on 4x4
        t0 = time.perf_counter()
        P = [g.all_simple_paths(s, t) for s, t in ends]
        exact = min(obj([a, b])[0] for a in P[0] for b in P[1])
        out.update(exhaustive_best=round(exact, 3), exhaustive_pairs=len(P[0]) * len(P[1]),
                   exhaustive_time_s=round(time.perf_counter() - t0, 2),
                   sa_success_rate=float(np.mean([abs(r[0] - exact) < 1e-9 for r in results])))
    return out, g, results


def main():
    rng = np.random.default_rng(1)
    for name in ["A_free", "B_obstacle"]:
        g, w, s, t, blocked = make_instance(name)
        paths, full, best, tdfs = dfs_optimum(g, w, s, t, blocked)
        opt_idx = sum(b << k for k, b in enumerate(best))
        reach = sbf_reachable(g, initial_path(g, s, t, blocked), s, t, blocked)
        res = dict(edges=g.E, simple_paths=len(paths), full_coverage_paths=len(full),
                   dfs_best_cost=edge_cost(best, w), dfs_time_s=round(tdfs, 4),
                   sbf_reaches_all_paths=len(reach) == len(paths),
                   sbf_reachable_with_hard_obstacle=len(reach),
                   sbf_reachable_with_weighted_obstacle=len(sbf_reachable(g, initial_path(g, s, t, ()), s, t, ())),
                   simple_paths_ignoring_obstacle=len(g.all_simple_paths(s, t)),
                   qubits_penalty_qubo=g.E, qubits_reported_in_21="20 (12 edge + 8 ancilla)",
                   constrained=[], penalty=[], penalty_sweep=[])
        for p in (1, 2, 3):
            res["constrained"].append(dict(p=p, **sbf_qaoa(g, w, s, t, blocked, p, best)))
            res["penalty"].append(dict(p=p, **penalty_qaoa(g, w, s, t, blocked, 2.0, p, opt_idx)))
        for P in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            r = penalty_qaoa(g, w, s, t, blocked, P, 2, opt_idx)
            res["penalty_sweep"].append(dict(P=P, **r))
        q = build_qubo(g, w, s, t, blocked, 2.0)
        sa = [sa_qubo(q, g.E, 3000, rng) for _ in range(30)]
        res["sa_qubo_success_rate"] = float(np.mean([x == best for x in sa]))
        res["sa_qubo_valid_rate"] = float(np.mean([g.is_path(x, s, t, blocked) and g.covers_all(x, blocked) for x in sa]))
        res["weights"] = w.tolist(); res["best_path_bits"] = list(best)
        OUT[name] = res
        print(name, json.dumps({k: v for k, v in res.items() if k not in ("weights", "best_path_bits")}, indent=1))

    OUT["multi_robot"] = []
    for nsize in (4, 5):
        out, _, _ = multi_robot(nsize, np.random.default_rng(nsize))
        OUT["multi_robot"].append(out)
        print(out)
    json.dump(OUT, open("results/e1_quantum_cpp.json", "w"), indent=1)


if __name__ == "__main__":
    main()
