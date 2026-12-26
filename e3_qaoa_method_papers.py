"""E3 - Reproductions of the QAOA method papers in the survey (MaxCut, as the
papers themselves use, plus one planted-degeneracy problem for [18]).

  part_11 : Tibaldi et al. [11] - Bayesian optimisation vs other optimisers under
            a fixed budget of circuit evaluations with shot noise
  part_12 : Galda et al. [12]   - transfer of optimal parameters from a 6-node
            3-regular graph to larger 3-regular graphs
  part_16 : Hatwar et al. [16]  - chain and Moebius-ladder MaxCut, noiseless vs
            fake 5- and 7-qubit IBM backends (device-calibrated noise), p = 1..4
  part_18 : Pelofske et al. [18] - do QAOA outputs sample degenerate optima
            fairly? standard X mixer vs Grover mixer, ideal and noisy
"""
import json, itertools, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import networkx as nx
from scipy.optimize import minimize
from core.qaoa_sim import QUBO, qaoa_probs, qaoa_circuit, counts_to_probs

OUT = {}


def maxcut_costs(G):
    n = G.number_of_nodes()
    idx = np.arange(1 << n)
    X = (idx[:, None] >> np.arange(n)) & 1
    cut = np.zeros(1 << n)
    for u, v in G.edges():
        cut += X[:, u] ^ X[:, v]
    return -cut                       # minimise -cut


def maxcut_qubo(G):
    q = QUBO(G.number_of_nodes())
    for u, v in G.edges():           # -(x_u + x_v - 2 x_u x_v)
        q.add_linear(u, -1); q.add_linear(v, -1); q.add_quad(u, v, 2)
    return q


def best_params(costs, p, starts=10, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        x0 = np.concatenate([rng.uniform(0, np.pi / 2, p), rng.uniform(0, np.pi / 2, p)])
        r = minimize(lambda t: qaoa_probs(costs, t) @ costs, x0, method="COBYLA",
                     options={"maxiter": 600, "rhobeg": 0.2})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, -best.fun


# ------------------------------------------------------------------ [11]
def spsa(f, x0, budget, rng, a=0.15, c=0.1):
    x = x0.copy()
    for k in range(budget // 2):
        ak, ck = a / (k + 1) ** 0.602, c / (k + 1) ** 0.101
        d = rng.choice([-1, 1], len(x))
        g = (f(x + ck * d) - f(x - ck * d)) / (2 * ck) * d
        x = x - ak * g
    return x


def bayes_opt(f, dim, budget, rng, n_init=10):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from scipy.stats import norm
    lo, hi = np.zeros(dim), np.full(dim, np.pi / 2)
    X = rng.uniform(lo, hi, (n_init, dim))
    y = np.array([f(x) for x in X])
    gp = GaussianProcessRegressor(ConstantKernel() * Matern(nu=2.5) + WhiteKernel(1e-3),
                                  normalize_y=True, n_restarts_optimizer=2, random_state=0)
    while len(y) < budget:
        gp.fit(X, y)
        cand = rng.uniform(lo, hi, (3000, dim))
        mu, sd = gp.predict(cand, return_std=True)
        z = (y.min() - mu) / np.maximum(sd, 1e-9)
        ei = (y.min() - mu) * norm.cdf(z) + sd * norm.pdf(z)          # expected improvement
        x = cand[int(np.argmax(ei))]
        X, y = np.vstack([X, x]), np.append(y, f(x))
    gp.fit(X, y)
    return X[int(np.argmin(gp.predict(X)))]                            # best by model, not by noisy sample


def part_11(n=10, p=2, budget=60, shots=256, trials=8):
    res = {k: [] for k in ["Bayesian [11]", "COBYLA", "Nelder-Mead", "SPSA", "Random search"]}
    for trial in range(trials):
        G = nx.random_regular_graph(3, n, seed=100 + trial)
        costs = maxcut_costs(G)
        opt = -costs.min()
        rng = np.random.default_rng(trial)

        def noisy(th):                               # one circuit evaluation = `shots` shots
            pr = qaoa_probs(costs, th)
            return costs[rng.choice(len(costs), shots, p=pr / pr.sum())].mean()

        exact_ar = lambda th: -(qaoa_probs(costs, th) @ costs) / opt
        x0 = rng.uniform(0, np.pi / 2, 2 * p)
        res["Bayesian [11]"].append(exact_ar(bayes_opt(noisy, 2 * p, budget, rng)))
        res["COBYLA"].append(exact_ar(minimize(noisy, x0, method="COBYLA",
                                               options={"maxiter": budget, "rhobeg": 0.3}).x))
        res["Nelder-Mead"].append(exact_ar(minimize(noisy, x0, method="Nelder-Mead",
                                                    options={"maxfev": budget}).x))
        res["SPSA"].append(exact_ar(spsa(noisy, x0, budget, rng)))
        cands = rng.uniform(0, np.pi / 2, (budget, 2 * p))
        res["Random search"].append(exact_ar(cands[int(np.argmin([noisy(c) for c in cands]))]))
        print("  [11] trial", trial, {k: round(v[-1], 3) for k, v in res.items()}, flush=True)
    return dict(setup=f"MaxCut, random 3-regular n={n}, p={p}, budget={budget} circuit evaluations, "
                      f"{shots} shots each, {trials} graphs",
                approx_ratio={k: dict(mean=round(float(np.mean(v)), 4), std=round(float(np.std(v)), 4))
                              for k, v in res.items()})


# ------------------------------------------------------------------ [12]
def part_12():
    donor = nx.random_regular_graph(3, 6, seed=1)
    out = {}
    for p in (1, 2):
        dpar, _ = best_params(maxcut_costs(donor), p, starts=20, seed=1)
        rows = []
        for n in (8, 10, 12, 14):
            for s in range(3):
                G = nx.random_regular_graph(3, n, seed=200 + 10 * n + s)
                c = maxcut_costs(G)
                opt = -c.min()
                ar_transfer = -(qaoa_probs(c, dpar) @ c) / opt
                _, best = best_params(c, p, starts=6, seed=s)
                rows.append(dict(n=n, ar_transferred=round(ar_transfer, 4), ar_optimised=round(best / opt, 4),
                                 loss_pct=round(100 * (best / opt - ar_transfer) / (best / opt), 2)))
        out[f"p={p}"] = dict(donor_params=np.round(dpar, 4).tolist(), rows=rows,
                             mean_loss_pct=round(float(np.mean([r["loss_pct"] for r in rows])), 2),
                             max_loss_pct=round(float(np.max([r["loss_pct"] for r in rows])), 2))
        print("  [12] p", p, out[f"p={p}"]["mean_loss_pct"], out[f"p={p}"]["max_loss_pct"], flush=True)
    return out


# ------------------------------------------------------------------ [16]
def moebius_ladder(n):
    G = nx.cycle_graph(n)
    for i in range(n // 2):
        G.add_edge(i, i + n // 2)
    return G


def part_16(shots=4000):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2, FakeNairobiV2
    cases = [("chain-5", nx.path_graph(5), FakeManilaV2()),
             ("chain-7", nx.path_graph(7), FakeNairobiV2()),
             ("moebius-6", moebius_ladder(6), FakeNairobiV2())]
    out = {}
    for name, G, backend in cases:
        n = G.number_of_nodes()
        costs = maxcut_costs(G)
        opt = -costs.min()
        random_ar = G.number_of_edges() / 2 / opt
        lin, quad, _ = maxcut_qubo(G).to_ising()
        noisy_sim = AerSimulator.from_backend(backend)
        ideal_sim = AerSimulator()
        rows = []
        for p in (1, 2, 3, 4):
            par, _ = best_params(costs, p, starts=8, seed=p)
            qc = qaoa_circuit(lin, quad, par[:p], par[p:], n)
            tq = transpile(qc, backend, optimization_level=1, seed_transpiler=7)
            row = dict(p=p, two_qubit_gates=int(sum(v for k, v in tq.count_ops().items() if k in ("cx", "ecr", "cz"))),
                       depth=int(tq.depth()))
            for label, sim, circ in (("ideal", ideal_sim, transpile(qc, ideal_sim)), ("noisy", noisy_sim, tq)):
                pr = counts_to_probs(sim.run(circ, shots=shots, seed_simulator=11).result().get_counts(), n)
                row[f"ar_{label}"] = round(float(-(pr @ costs) / opt), 4)
                row[f"p_opt_{label}"] = round(float(pr[costs == costs.min()].sum()), 4)
            rows.append(row)
            print("  [16]", name, row, flush=True)
        out[name] = dict(backend=backend.name, qubits=n, random_guess_ar=round(random_ar, 4),
                         optimum_states=int((costs == costs.min()).sum()), rows=rows)
    return out


# ------------------------------------------------------------------ [18]
def planted_problem(n=6, seed=0):
    """Random integer Ising-like QUBO with >= 3 ground states not related by bit flip."""
    rng = np.random.default_rng(seed)
    while True:
        q = QUBO(n)
        for i in range(n):
            q.add_linear(i, int(rng.integers(-2, 3)))
        for i, j in itertools.combinations(range(n), 2):
            if rng.random() < 0.6:
                q.add_quad(i, j, int(rng.integers(-2, 3)))
        c = q.all_costs()
        gs = np.flatnonzero(c == c.min())
        if 3 <= len(gs) <= 5:
            return q, c, gs


def fairness(pr, gs):
    g = pr[gs] / pr[gs].sum()
    return dict(p_ground=round(float(pr[gs].sum()), 4), shares=np.round(g, 3).tolist(),
                max_over_min=round(float(g.max() / max(g.min(), 1e-12)), 2),
                tvd_from_uniform=round(float(0.5 * np.abs(g - 1 / len(gs)).sum()), 3))


def part_18(shots=20000):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeNairobiV2
    out = []
    for seed in range(3):
        q, c, gs = planted_problem(6, seed)
        row = dict(problem=seed, ground_states=[format(int(g), "06b")[::-1] for g in gs])
        for p in (1, 2, 3):
            for mixer in ("x", "grover"):
                rng = np.random.default_rng(p)
                best = None
                for _ in range(8):
                    r = minimize(lambda t: qaoa_probs(c, t, mixer) @ c, rng.uniform(0, np.pi, 2 * p),
                                 method="COBYLA", options={"maxiter": 500})
                    if best is None or r.fun < best.fun:
                        best = r
                row[f"{mixer}_p{p}_ideal"] = fairness(qaoa_probs(c, best.x, mixer), gs)
                if mixer == "x" and p == 2:
                    lin, quad, _ = q.to_ising()
                    be = FakeNairobiV2()
                    tq = transpile(qaoa_circuit(lin, quad, best.x[:p], best.x[p:], 6), be,
                                   optimization_level=1, seed_transpiler=3)
                    cnt = AerSimulator.from_backend(be).run(tq, shots=shots, seed_simulator=5).result().get_counts()
                    row["x_p2_noisy_fake_nairobi"] = fairness(counts_to_probs(cnt, 6), gs)
        print("  [18]", seed, {k: (v["max_over_min"] if isinstance(v, dict) else v) for k, v in row.items()}, flush=True)
        out.append(row)
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["11", "12", "16", "18"]
    try:
        OUT = json.load(open("results/e3_qaoa_methods.json"))
    except FileNotFoundError:
        OUT = {}
    for part in parts:
        print("part", part, flush=True)
        OUT[f"[{part}]"] = globals()[f"part_{part}"]()
        json.dump(OUT, open("results/e3_qaoa_methods.json", "w"), indent=1)
