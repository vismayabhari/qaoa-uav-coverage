"""E5 - Revision experiments for the coverage-path-planning paper (single robot).

Answers the review points on the E1 comparison:
  * one common objective F for every method (degree-penalty cost, P = 2), so all
    methods share the same optimum: the cheapest full-coverage path;
  * three validity measures reported separately for every method:
      P(simple)  - a simple s-t path that avoids obstacles,
      P(full)    - such a path that also covers every free node,
      P(opt)     - the optimal full-coverage path;
  * the obstacle is RETAINED with a penalised cost in every method (the
    "deleted node" variant is only used to show the SBF freezing effect);
  * a connectivity-correct formulation: cycle-penalty HUBO (F plus a penalty on
    every simple cycle of the grid), in an exact variant (all cycles) and a cheap
    variant (4-cycles only), with their term counts and compiled gate costs;
  * a benchmark over grid sizes, obstacle layouts, endpoints and cost seeds,
    with variability over optimizer starts and instances;
  * an exact MILP baseline (single-commodity flow) with runtimes up to 10x10.

Usage: python e5_revision.py [bench|gates|milp|hw|all]
"""
import itertools, json, math, sys, time
import numpy as np
import networkx as nx
from scipy.optimize import minimize, milp, LinearConstraint, Bounds
from core.grid import Grid
from core.qaoa_sim import QUBO, qaoa_probs, normalise

OUT_FILE = "results/e5_revision.json"
P_DEG = 2.0          # degree-penalty weight (as in E1)
P_CYC = 2.0          # cycle-penalty weight
C_OBS = 3.0          # extra cost on edges touching an obstacle (as in E1)
STARTS = 6
MAXITER = 400


# ------------------------------------------------------------------ instances
def instance(rows, cols, obstacle, ends, seed):
    g = Grid(rows, cols)
    w = np.round(np.random.default_rng(seed).uniform(0.1, 1.0, g.E), 2)
    s = g.nid(0, 0)
    t = g.nid(rows - 1, cols - 1) if ends == "far" else g.nid(1, 0)
    blocked = (g.nid(1, 1),) if obstacle else ()
    return g, w, s, t, blocked


def objective_qubo(g, w, s, t, blocked):
    """F(x) = sum (w_e + c_e) x_e + P sum_v (deg_v - d_v)^2 as an explicit QUBO."""
    q = QUBO(g.E)
    for k, (a, b) in enumerate(g.edges):
        q.add_linear(k, w[k] + (C_OBS if (a in blocked or b in blocked) else 0.0))
    for v in range(len(g.nodes)):
        d = 1 if v in (s, t) else (0 if v in blocked else 2)
        inc = g.incident(v)
        q.add_squared_penalty(inc, [1] * len(inc), d, P_DEG)
    return q


def grid_cycles(g, max_len=None):
    G = nx.Graph()
    G.add_edges_from(g.edges)
    cyc = []
    for c in nx.simple_cycles(G, length_bound=max_len):
        es = [g.eid[frozenset((c[i], c[(i + 1) % len(c)]))] for i in range(len(c))]
        cyc.append(tuple(sorted(es)))
    return sorted(set(cyc))


def bitmatrix(n):
    idx = np.arange(1 << n)
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)


def classify(g, X, s, t, blocked):
    """Boolean masks over all bitstrings: simple path avoiding obstacles, full coverage."""
    simple = np.zeros(len(X), bool)
    full = np.zeros(len(X), bool)
    paths = g.all_simple_paths(s, t, blocked)
    for p in paths:
        i = sum(b << k for k, b in enumerate(p))
        simple[i] = True
        full[i] = g.covers_all(p, blocked)
    return simple, full, paths


# ------------------------------------------------------------------ fast simulator
def fast_probs(costs, params):
    """Same as core.qaoa_sim.qaoa_probs (X mixer), vectorised with reshapes instead of moveaxis."""
    N = len(costs)
    n = N.bit_length() - 1
    p = len(params) // 2
    psi = np.full(N, 1 / np.sqrt(N), dtype=complex)
    lo = n // 2
    for g_, b_ in zip(params[:p], params[p:]):
        psi = psi * np.exp(-1j * g_ * costs)
        rx = np.array([[np.cos(b_), -1j * np.sin(b_)], [-1j * np.sin(b_), np.cos(b_)]])
        m_lo, m_hi = np.ones((1, 1)), np.ones((1, 1))
        for _ in range(lo):
            m_lo = np.kron(m_lo, rx)
        for _ in range(n - lo):
            m_hi = np.kron(m_hi, rx)
        # exp(-i b sum X) = Rx^(x)n; index = hi * 2^lo + lo, and the tensor power is symmetric in qubit order
        psi = (m_hi @ psi.reshape(1 << (n - lo), 1 << lo) @ m_lo.T).reshape(-1)
    return np.abs(psi) ** 2


# ------------------------------------------------------------------ optimizer
def optimise_all(fun, p, seed, starts=STARTS):
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(starts):
        x0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
        r = minimize(fun, x0, method="COBYLA", options={"maxiter": MAXITER, "rhobeg": 0.3})
        res.append(r)
    return res


def x_mixer_method(costs, masks, opt, p, seed):
    """Standard-mixer QAOA on a diagonal cost vector; returns metrics for the best start and spread over starts."""
    cn = normalise(costs)
    runs = optimise_all(lambda th: fast_probs(cn, th) @ cn, p, seed, STARTS if len(costs) <= 4096 else 4)
    stats = []
    for r in runs:
        pr = fast_probs(cn, r.x)
        stats.append((r.fun, float(pr[masks[0]].sum()), float(pr[masks[1]].sum()), float(pr[opt]),
                      float(pr[masks[2]].sum())))
    best = min(range(len(runs)), key=lambda i: stats[i][0])
    return dict(P_simple=stats[best][1], P_full=stats[best][2], P_opt=stats[best][3],
                P_loop=stats[best][4],             # degree constraints met but disconnected (path + loop)
                P_opt_starts_sd=float(np.std([s_[3] for s_ in stats])),
                angles=[round(float(a), 5) for a in runs[best].x])


def sbf_method(g, F, s, t, blocked, opt_bits, p, seed):
    """SBF-mixer QAOA simulated exactly on its reachable subspace (obstacle retained, so the
    subspace is the set of simple s-t paths of the full grid reachable by SBF moves)."""
    from e1_quantum_cpp_rao import initial_path, sbf_reachable
    start = initial_path(g, s, t, ())
    space = sorted(sbf_reachable(g, start, s, t, ()))
    index = {x: i for i, x in enumerate(space)}
    m = len(space)
    H = np.zeros((m, m))
    for x in space:
        for c in range(len(g.cells)):
            y = g.sbf(x, c)
            if y in index:
                H[index[y], index[x]] = 1.0
    ev, evec = np.linalg.eigh(H)
    to_int = lambda x: sum(b << k for k, b in enumerate(x))
    cost = np.array([F[to_int(x)] for x in space])
    cn = normalise(cost)
    simple = np.array([not any(v in blocked for v in g.path_nodes(x)) for x in space])
    full = np.array([sp and g.covers_all(x, blocked) for sp, x in zip(simple, space)])
    opt = np.array([x == tuple(opt_bits) for x in space])
    init = np.zeros(m, complex)
    init[index[start]] = 1

    def probs(th):
        psi = init.copy()
        for gm, bt in zip(th[:p], th[p:]):
            psi = psi * np.exp(-1j * gm * cn)
            psi = evec @ (np.exp(-1j * bt * ev) * (evec.T @ psi))
        return np.abs(psi) ** 2

    runs = optimise_all(lambda th: probs(th) @ cn, p, seed)
    stats = [(r.fun, *(float(probs(r.x)[mk].sum()) for mk in (simple, full, opt))) for r in runs]
    best = min(range(len(runs)), key=lambda i: stats[i][0])
    return dict(P_simple=stats[best][1], P_full=stats[best][2], P_opt=stats[best][3], P_loop=0.0,
                P_opt_starts_sd=float(np.std([s_[3] for s_ in stats])), subspace=m,
                opt_in_subspace=bool(opt.any()), angles=[round(float(a), 5) for a in runs[best].x])


# ------------------------------------------------------------------ benchmark
def run_instance(g, w, s, t, blocked, depths, seed):
    X = bitmatrix(g.E)
    simple, full, paths = classify(g, X, s, t, blocked)
    if not full.any():
        return None
    t0 = time.perf_counter()
    q = objective_qubo(g, w, s, t, blocked)
    F = q.all_costs()
    dfs_time = time.perf_counter() - t0
    opt = int(np.argmin(np.where(full, F, np.inf)))     # the cheapest full-coverage path
    opt_bits = tuple(int(b) for b in X[opt])
    cyc_all = grid_cycles(g)
    cyc4 = [c for c in cyc_all if len(c) == 4]
    pen = lambda cycles: P_CYC * sum(np.prod(X[:, list(c)], axis=1) for c in cycles) if cycles else 0
    F_all, F4 = F + pen(cyc_all), F + pen(cyc4)
    deg_ok = np.zeros(len(X), bool)
    D = np.stack([X[:, g.incident(v)].sum(1) for v in range(len(g.nodes))], 1)
    target = np.array([1 if v in (s, t) else (0 if v in blocked else 2) for v in range(len(g.nodes))])
    deg_ok = (D == target).all(1)
    out = dict(edges=g.E, simple_paths=int(simple.sum()), full_paths=int(full.sum()),
               degree_ok_states=int(deg_ok.sum()), cycles=len(cyc_all), cycles4=len(cyc4),
               opt_cost=round(float(F[opt]), 4), methods={})
    masks = (simple, full, deg_ok & ~full)
    t_m = {}
    for name, fn in (("SBF (ideal)", lambda p: sbf_method(g, F, s, t, blocked, opt_bits, p, seed + p)),
                     ("Penalty QUBO", lambda p: x_mixer_method(F, masks, opt, p, seed + p)),
                     ("Cycle-4 HUBO", lambda p: x_mixer_method(F4, masks, opt, p, seed + p)),
                     ("Cycle HUBO", lambda p: x_mixer_method(F_all, masks, opt, p, seed + p))):
        rows = []
        t0 = time.perf_counter()
        for p in depths:
            rows.append(dict(p=p, **fn(p)))
        t_m[name] = time.perf_counter() - t0
        out["methods"][name] = rows
    out["sim_time_s"] = {k: round(v, 2) for k, v in t_m.items()}
    def ground(costs):                   # what the lowest-cost state of a formulation is
        gs = int(np.argmin(costs))
        return "optimal path" if gs == opt else ("full path (not optimal)" if full[gs] else
                                                 ("path + loop" if deg_ok[gs] else "degree violation"))
    out["ground_state"] = {"Penalty QUBO": ground(F), "Cycle-4 HUBO": ground(F4), "Cycle HUBO": ground(F_all)}
    out["uniform_P_full"] = float(full.sum() / len(X))
    out["P_degree_ok_but_disconnected_states"] = int((deg_ok & ~full).sum())
    return out


# (rows, cols, obstacle cell or None, end cell, depths, seeds). A grid is bipartite, so a path
# covering every free node exists only for endpoint colours that match the free-node counts;
# these layouts are the ones that admit a full-coverage path.
CONFIGS = [
    (3, 3, None, (2, 2), (1, 2, 3), range(5)),     # open grid, far corner (instance A type)
    (3, 3, (1, 1), (1, 0), (1, 2, 3), range(5)),   # centre obstacle, adjacent end (instance B type)
    (3, 4, None, (2, 3), (1, 2), range(3)),        # open grid, far corner
    (3, 4, None, (1, 0), (1, 2), range(3)),        # open grid, adjacent end
    (3, 4, (1, 2), (2, 0), (1, 2), range(3)),      # interior obstacle
]


def bench():
    res = []
    for rows, cols, obst, end, depths, seeds in CONFIGS:
        for k in seeds:
            g = Grid(rows, cols)
            w = np.round(np.random.default_rng(100 + k).uniform(0.1, 1.0, g.E), 2)
            s, t = g.nid(0, 0), g.nid(*end)
            blocked = (g.nid(*obst),) if obst else ()
            t0 = time.perf_counter()
            r = run_instance(g, w, s, t, blocked, depths, k)
            tag = dict(grid=f"{rows}x{cols}", obstacle=list(obst) if obst else None, end=list(end),
                       seed=100 + k, weights=w.tolist(), s=s, t=t, blocked=list(blocked))
            if r is None:
                print(tag["grid"], obst, end, k, "no full-coverage path, skipped", flush=True)
                res.append(dict(**tag, skipped=True))
                continue
            res.append(dict(**tag, **r, wall_time_s=round(time.perf_counter() - t0, 1)))
            print(tag["grid"], obst, end, k, f"{time.perf_counter() - t0:.0f}s",
                  {m: [round(x["P_opt"], 3) for x in v] for m, v in r["methods"].items()}, flush=True)
            json.dump(res, open("results/e5_bench_partial.json", "w"), indent=1)
    return res


def base():
    """The paper's two original 3x3 instances (weights from E1), all methods, p = 1..3."""
    e1 = json.load(open("results/e1_quantum_cpp.json"))
    out = {}
    for key, end, obst in (("A_free", (2, 2), None), ("B_obstacle", (1, 0), (1, 1))):
        g = Grid(3, 3)
        w = np.array(e1[key]["weights"])
        s, t = g.nid(0, 0), g.nid(*end)
        blocked = (g.nid(*obst),) if obst else ()
        out[key] = run_instance(g, w, s, t, blocked, (1, 2, 3), 0)
        print(key, {m: [(round(x["P_simple"], 3), round(x["P_full"], 3), round(x["P_opt"], 3)) for x in v]
                    for m, v in out[key]["methods"].items()}, flush=True)
    return out


# ------------------------------------------------------------------ gate cost
def ising_terms(F_qubo, cycles, n, scale):
    """Diagonal Hamiltonian as {frozenset(z indices): coeff} for F (QUBO) + P_CYC * sum_C prod x_e."""
    lin, quad, _ = F_qubo.to_ising()
    terms = {}
    for i in range(n):
        if abs(lin[i]) > 1e-12:
            terms[frozenset([i])] = terms.get(frozenset([i]), 0.0) + lin[i]
    for (i, j), v in quad.items():
        terms[frozenset([i, j])] = terms.get(frozenset([i, j]), 0.0) + v
    for c in cycles:                      # prod (1 - z)/2 = 2^-k sum_S (-1)^|S| prod_{S} z
        k = len(c)
        for r in range(1, k + 1):
            for S in itertools.combinations(c, r):
                key = frozenset(S)
                terms[key] = terms.get(key, 0.0) + P_CYC * (-1) ** r / 2 ** k
    return {k: v * scale for k, v in terms.items() if abs(v) > 1e-12}


def gates():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    be = FakeTorino()
    pm = generate_preset_pass_manager(optimization_level=3, backend=be, seed_transpiler=7)
    out = []
    for rows, cols in ((3, 3), (3, 4), (4, 4)):
        g, w, s, t, blocked = instance(rows, cols, False, "far" if (rows * cols) % 2 else "adjacent", 100)
        q = objective_qubo(g, w, s, t, blocked)
        cyc_all = grid_cycles(g)
        cyc4 = [c for c in cyc_all if len(c) == 4]
        row = dict(grid=f"{rows}x{cols}", qubits=g.E, cycles=len(cyc_all), cycles4=len(cyc4),
                   longest_cycle=max(len(c) for c in cyc_all))
        for name, cycles in (("Penalty QUBO", []), ("Cycle-4 HUBO", cyc4), ("Cycle HUBO", cyc_all)):
            bound = sum(2 ** len(c) - 1 for c in cycles)
            if bound > 2_000_000:          # too many subsets to expand; report the bound only
                row[name] = dict(pauli_terms_upper_bound=bound, max_weight=max(len(c) for c in cycles))
                print(row["grid"], name, row[name], flush=True)
                continue
            terms = ising_terms(q, cycles, g.E, 1.0)
            row[name] = dict(pauli_terms=len(terms), max_weight=max(len(k) for k in terms))
            if g.E <= 17 and len(terms) <= 3000:
                labels = []
                for k, v in terms.items():
                    z = ["I"] * g.E
                    for i in k:
                        z[g.E - 1 - i] = "Z"
                    labels.append(("".join(z), v))
                op = SparsePauliOp.from_list(labels)
                qc = QuantumCircuit(g.E)
                qc.h(range(g.E))
                qc.append(PauliEvolutionGate(op, time=0.4), range(g.E))
                qc.rx(0.6, range(g.E))
                qc.measure_all()
                tq = pm.run(qc)
                ops = tq.count_ops()
                row[name].update(two_qubit_gates_p1=int(ops.get("cz", 0)), depth_p1=int(tq.depth()))
            print(row["grid"], name, row[name], flush=True)
        out.append(row)
    return out


# ------------------------------------------------------------------ MILP
def milp_path(g, w, s, t, blocked):
    """Exact single-robot full-coverage s-t path: degree constraints + single-commodity flow."""
    nodes = [v for v in range(len(g.nodes)) if v not in blocked]
    E = [(k, a, b) for k, (a, b) in enumerate(g.edges) if a not in blocked and b not in blocked]
    nE, n = len(E), len(nodes)
    arcs = [(a, b, k) for k, a, b in E] + [(b, a, k) for k, a, b in E]
    nv = nE + len(arcs)                                   # x_e (binary), f_arc (continuous)
    c = np.concatenate([[w[k] for k, _, _ in E], np.zeros(len(arcs))])
    A, lo, hi = [], [], []
    for v in nodes:                                       # degree
        row = np.zeros(nv)
        for j, (k, a, b) in enumerate(E):
            if v in (a, b):
                row[j] = 1
        d = 1 if v in (s, t) else 2
        A.append(row); lo.append(d); hi.append(d)
    for v in nodes:                                       # flow balance: s sends n-1, others consume 1
        row = np.zeros(nv)
        for j, (a, b, k) in enumerate(arcs):
            if a == v:
                row[nE + j] += 1
            if b == v:
                row[nE + j] -= 1
        rhs = n - 1 if v == s else -1
        A.append(row); lo.append(rhs); hi.append(rhs)
    pos = {k: j for j, (k, _, _) in enumerate(E)}
    for j, (a, b, k) in enumerate(arcs):                  # f <= (n-1) x
        row = np.zeros(nv)
        row[nE + j] = 1; row[pos[k]] = -(n - 1)
        A.append(row); lo.append(-np.inf); hi.append(0)
    t0 = time.perf_counter()
    r = milp(c, constraints=LinearConstraint(np.array(A), lo, hi),
             integrality=np.concatenate([np.ones(nE), np.zeros(len(arcs))]),
             bounds=Bounds(np.zeros(nv), np.concatenate([np.ones(nE), np.full(len(arcs), n - 1)])))
    dt = time.perf_counter() - t0
    if r.status != 0:
        return None, dt
    x = np.zeros(g.E, int)
    for j, (k, _, _) in enumerate(E):
        x[k] = int(round(r.x[j]))
    return x, dt


def milp_scaling():
    out = []
    for n in range(3, 11):
        times, ok = [], 0
        for seed in range(5):
            g = Grid(n, n)
            w = np.random.default_rng(500 + seed).uniform(0.1, 1.0, g.E)
            s = g.nid(0, 0)
            t = g.nid(n - 1, n - 1) if n % 2 else g.nid(1, 0)      # endpoints compatible with grid parity
            x, dt = milp_path(g, w, s, t, ())
            times.append(dt)
            ok += x is not None and g.is_path(x, s, t) and g.covers_all(x)
        out.append(dict(grid=f"{n}x{n}", edge_variables=Grid(n, n).E, solved_valid=ok, runs=5,
                        time_mean_s=round(float(np.mean(times)), 4), time_max_s=round(float(np.max(times)), 4)))
        print(out[-1], flush=True)
    return out


# ------------------------------------------------------------------ hardware statistics
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def hw_stats():
    res = json.load(open("results/hw_results.json"))
    out = []
    for c in res["circuits"]:
        if c["label"].startswith("[1]"):
            k = round(c["hardware"]["p_valid"] * res["shots"])
            out.append(dict(label=c["label"], valid_shots=k, shots=res["shots"], p_valid=k / res["shots"],
                            wilson95=wilson(k, res["shots"]), ideal_p_valid=c["ideal"]["p_valid"]))
    man = json.load(open("results/hw_manifest.json"))
    return dict(backend=res["backend"], date=res["date"], job_ids=man["job_ids"], coverage=out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    try:
        OUT = json.load(open(OUT_FILE))
    except FileNotFoundError:
        OUT = {}
    settings = dict(P_deg=P_DEG, P_cyc=P_CYC, c_obs=C_OBS, optimizer="COBYLA", starts=STARTS, maxiter=MAXITER,
                    rhobeg=0.3, init_gamma="U(0, pi)", init_beta="U(0, pi/2)", cost_normalisation="divide by range")
    OUT["settings"] = settings
    if what in ("base", "all"):
        OUT["base"] = base()
    if what in ("bench", "all"):
        OUT["bench"] = bench()
    if what in ("gates", "all"):
        OUT["gates"] = gates()
    if what in ("milp", "all"):
        OUT["milp_scaling"] = milp_scaling()
    if what in ("hw", "all"):
        OUT["hardware"] = hw_stats()
    json.dump(OUT, open(OUT_FILE, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("saved", OUT_FILE)
