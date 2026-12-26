"""Run the existing-system experiments on real IBM quantum hardware (free Open Plan).

Steps (run from this folder):
  python run_on_ibm.py setup      # once: stores your IBM API key on your own computer
  python run_on_ibm.py dry-run    # free, local: the whole pipeline on a fake IBM device
  python run_on_ibm.py submit     # sends 2 jobs to the least busy real QPU, saves job IDs
  python run_on_ibm.py collect    # later: downloads results, compares, makes the figure

What goes to the QPU (everything in 2 jobs, 4,000 shots per circuit):
  job 1  [16] MaxCut chain-5, chain-7, Moebius-6, p = 1..4           12 circuits
         [18] fair sampling, X mixer, p = 2, three problems             3 circuits
         [1]/[21] penalty-QUBO coverage path, 3x3 + obstacle, p = 1..3  3 circuits (12 qubits)
  job 2  [17] the Moebius-6 circuits again (p = 1..3) with dynamical decoupling ON
QAOA angles are optimised beforehand on the simulator (same seeds as e1/e3), so the
hardware only samples - no optimisation loop runs on the QPU. Expected use is about
1-2 minutes of the 10 free minutes per 28 days.
"""
import argparse, json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")

from core.qaoa_sim import qaoa_probs, qaoa_circuit, counts_to_probs, normalise
from core.grid import Grid
import e1_quantum_cpp_rao as e1
import e3_qaoa_method_papers as e3

SHOTS = 4000
MANIFEST = "results/hw_manifest.json"


# ------------------------------------------------------------ build circuits
def build_experiments():
    """Returns a list of dicts: label, group, circuit, and what is needed to score it."""
    import networkx as nx
    exps = []

    # [16] MaxCut, same graphs and angles as e3 part_16
    for name, G in (("chain-5", nx.path_graph(5)), ("chain-7", nx.path_graph(7)),
                    ("moebius-6", e3.moebius_ladder(6))):
        n, costs = G.number_of_nodes(), e3.maxcut_costs(G)
        lin, quad, _ = e3.maxcut_qubo(G).to_ising()
        for p in (1, 2, 3, 4):
            par, _ = e3.best_params(costs, p, starts=8, seed=p)
            exps.append(dict(label=f"[16] {name} p={p}", group="16", graph=name, p=p, n=n,
                             circuit=qaoa_circuit(lin, quad, par[:p], par[p:], n),
                             costs=costs, ideal=qaoa_probs(costs, par),
                             random_ar=G.number_of_edges() / 2 / -costs.min()))

    # [18] fair sampling, X mixer, p = 2, same problems and angles as e3 part_18
    from scipy.optimize import minimize
    for seed in range(3):
        q, c, gs = e3.planted_problem(6, seed)
        rng, best = np.random.default_rng(2), None
        for _ in range(8):
            r = minimize(lambda t: qaoa_probs(c, t) @ c, rng.uniform(0, np.pi, 4),
                         method="COBYLA", options={"maxiter": 500})
            if best is None or r.fun < best.fun:
                best = r
        lin, quad, _ = q.to_ising()
        exps.append(dict(label=f"[18] problem {seed + 1}", group="18", n=6, ground=gs.tolist(),
                         circuit=qaoa_circuit(lin, quad, best.x[:2], best.x[2:], 6),
                         costs=c, ideal=qaoa_probs(c, best.x)))

    # [1]/[21] coverage path as a penalty QUBO: 3x3 grid, centre obstacle, P = 2
    saved = json.load(open("results/e1_quantum_cpp.json"))["B_obstacle"]
    g = Grid(3, 3)
    w, s, t, blocked = np.array(saved["weights"]), g.nid(0, 0), g.nid(1, 0), (g.nid(1, 1),)
    qb = e1.build_qubo(g, w, s, t, blocked, 2.0)
    costs = qb.all_costs()
    span = costs.max() - costs.min()
    cn = normalise(costs)
    X = (np.arange(len(costs))[:, None] >> np.arange(g.E)) & 1
    valid = np.array([g.is_path(x, s, t, blocked) and g.covers_all(x, blocked) for x in X])
    opt = sum(b << k for k, b in enumerate(saved["best_path_bits"]))
    lin, quad, _ = qb.to_ising()
    for p in (1, 2, 3):
        par = e1.optimise(lambda th: qaoa_probs(cn, th) @ cn, 2 * p, seed=p)
        exps.append(dict(label=f"[1]/[21] coverage p={p}", group="cpp", p=p, n=g.E,
                         circuit=qaoa_circuit(lin, quad, par[:p], par[p:], g.E, scale=1 / span),
                         costs=costs, valid=valid, opt=opt, ideal=qaoa_probs(cn, par)))
    return exps


def score(e, pr):
    if e["group"] == "16":
        return dict(approx_ratio=round(float(-(pr @ e["costs"]) / -e["costs"].min()), 4),
                    p_optimal=round(float(pr[e["costs"] == e["costs"].min()].sum()), 4))
    if e["group"] == "18":
        return e3.fairness(pr, np.array(e["ground"]))
    return dict(p_valid=round(float(pr[e["valid"]].sum()), 4), p_optimal=round(float(pr[e["opt"]]), 4))


# ------------------------------------------------------------ backend helpers
def get_backend(fake):
    if fake:
        from qiskit_ibm_runtime.fake_provider import FakeTorino
        return FakeTorino()          # 133-qubit Heron model with calibrated noise
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    return service.least_busy(operational=True, simulator=False, min_num_qubits=12)


def transpile_all(exps, backend):
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7)
    tqs = pm.run([e["circuit"] for e in exps])
    for e, tq in zip(exps, tqs):
        ops = tq.count_ops()
        e["two_qubit_gates"] = int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx")))
        e["depth"] = int(tq.depth())
    return tqs


def run_jobs(backend, tqs, dd_idx):
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    s1 = Sampler(mode=backend)
    s1.options.default_shots = SHOTS
    s1.options.dynamical_decoupling.enable = False
    s2 = Sampler(mode=backend)
    s2.options.default_shots = SHOTS
    s2.options.dynamical_decoupling.enable = True                 # [17]
    s2.options.dynamical_decoupling.sequence_type = "XpXm"
    j1 = s1.run(tqs)
    j2 = s2.run([tqs[i] for i in dd_idx])
    return j1, j2


def counts_of(pub_result):
    return pub_result.data.meas.get_counts()


# ------------------------------------------------------------ analysis
def analyse(exps, counts1, counts2, dd_idx, backend_name, usage=None):
    import datetime
    out = dict(backend=backend_name, date=datetime.date.today().isoformat(), shots=SHOTS,
               usage_seconds=usage, circuits=[])
    for e, cnt in zip(exps, counts1):
        pr = counts_to_probs(cnt, e["n"])
        out["circuits"].append(dict(label=e["label"], qubits=e["n"], two_qubit_gates=e["two_qubit_gates"],
                                    depth=e["depth"], ideal=score(e, e["ideal"]), hardware=score(e, pr)))
    out["dd_[17]"] = []
    for i, cnt in zip(dd_idx, counts2):
        e = exps[i]
        out["dd_[17]"].append(dict(label=e["label"], dd_off=score(e, counts_to_probs(counts1[i], e["n"])),
                                   dd_on=score(e, counts_to_probs(cnt, e["n"]))))
    return out


def print_table(res):
    print(f"\nBackend: {res['backend']}   shots per circuit: {res['shots']}   QPU seconds used: {res['usage_seconds']}")
    print(f"{'circuit':30s} {'2q gates':>8s}  ideal -> hardware")
    for c in res["circuits"]:
        key = "approx_ratio" if "approx_ratio" in c["ideal"] else ("p_valid" if "p_valid" in c["ideal"] else "max_over_min")
        print(f"{c['label']:30s} {c['two_qubit_gates']:8d}  {key}: {c['ideal'][key]} -> {c['hardware'][key]}")
    print("\n[17] dynamical decoupling (approx. ratio): off -> on")
    for d in res["dd_[17]"]:
        print(f"  {d['label']:28s} {d['dd_off']['approx_ratio']} -> {d['dd_on']['approx_ratio']}")


def make_figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S1, S2, S3, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.grid": True, "grid.color": GRID,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                         "legend.frameon": False, "axes.titleweight": "bold", "lines.linewidth": 2})
    try:
        fake = json.load(open("results/e3_qaoa_methods.json"))["[16]"]
    except (FileNotFoundError, KeyError):
        fake = {}
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, gname in zip(axs[:3], ["chain-5", "chain-7", "moebius-6"]):
        rows = [c for c in res["circuits"] if c["label"].startswith(f"[16] {gname} ")]
        ps = [int(c["label"].split("p=")[1]) for c in rows]
        ax.plot(ps, [c["ideal"]["approx_ratio"] for c in rows], "-o", color=S1, label="noiseless")
        if gname in fake:
            ax.plot(ps, [r["ar_noisy"] for r in fake[gname]["rows"]], "-o", color=S3,
                    label=f"{fake[gname]['backend']} (simulated)")
        ax.plot(ps, [c["hardware"]["approx_ratio"] for c in rows], "-o", color=S2, label=res["backend"])
        ax.axhline(0.5, color=INK2, lw=1, ls="--")
        ax.set(title=f"[16] {gname} MaxCut", xlabel="QAOA depth p", xticks=ps, ylim=(0.3, 1.02))
        ax.legend(loc="lower right", fontsize=8)
    axs[0].set_ylabel("approximation ratio")
    cpp = [c for c in res["circuits"] if c["label"].startswith("[1]")]
    x = np.arange(len(cpp))
    axs[3].bar(x - 0.18, [c["ideal"]["p_valid"] for c in cpp], 0.36, color=S1, label="noiseless")
    axs[3].bar(x + 0.18, [c["hardware"]["p_valid"] for c in cpp], 0.36, color=S2, label=res["backend"])
    axs[3].set(title="[1]/[21] coverage QUBO, 12 qubits", xticks=x, xticklabels=[f"p={c['label'][-1]}" for c in cpp],
               ylabel="P(valid path)")
    axs[3].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


# ------------------------------------------------------------ commands
def cmd_setup():
    from getpass import getpass
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = getpass("Paste your IBM Quantum API key (hidden): ").strip()
    instance = input("Instance CRN or name (press Enter to use your default instance): ").strip() or None
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token, instance=instance,
                                      overwrite=True, set_as_default=True)
    svc = QiskitRuntimeService()
    names = [b.name for b in svc.backends(simulator=False, operational=True)]
    print("Saved. QPUs you can use:", ", ".join(names) or "none listed")


def cmd_dry_run():
    exps = build_experiments()
    backend = get_backend(fake=True)
    tqs = transpile_all(exps, backend)
    dd_idx = [i for i, e in enumerate(exps) if e["label"].startswith("[16] moebius-6") and e["p"] <= 3]
    j1, j2 = run_jobs(backend, tqs, dd_idx)
    res = analyse(exps, [counts_of(r) for r in j1.result()], [counts_of(r) for r in j2.result()],
                  dd_idx, backend.name + " (fake, local)")
    json.dump(res, open("results/hw_dryrun_results.json", "w"), indent=1)
    print_table(res)
    make_figure(res, "figures/hw_dryrun.png")
    print(f"\n{len(tqs) + len(dd_idx)} circuits x {SHOTS} shots. Dry run saved to results/hw_dryrun_results.json")


def cmd_submit():
    exps = build_experiments()
    backend = get_backend(fake=False)
    print("Least busy QPU:", backend.name, f"({backend.num_qubits} qubits, {backend.status().pending_jobs} jobs queued)")
    tqs = transpile_all(exps, backend)
    dd_idx = [i for i, e in enumerate(exps) if e["label"].startswith("[16] moebius-6") and e["p"] <= 3]
    total = (len(tqs) + len(dd_idx)) * SHOTS
    print(f"About to submit {len(tqs) + len(dd_idx)} circuits ({total:,} shots) to {backend.name}.")
    if not ARGS.yes and input("Submit? [y/N] ").lower() != "y":
        sys.exit("Cancelled - nothing was sent.")
    j1, j2 = run_jobs(backend, tqs, dd_idx)
    json.dump(dict(backend=backend.name, job_ids=[j1.job_id(), j2.job_id()], dd_idx=dd_idx,
                   gates=[(e["two_qubit_gates"], e["depth"]) for e in exps]), open(MANIFEST, "w"), indent=1)
    print("Submitted. Job IDs:", j1.job_id(), j2.job_id())
    print("Free-plan jobs can wait in the queue for hours. Run `python run_on_ibm.py collect` later.")


def cmd_collect():
    from qiskit_ibm_runtime import QiskitRuntimeService
    man = json.load(open(MANIFEST))
    svc = QiskitRuntimeService()
    jobs = [svc.job(j) for j in man["job_ids"]]
    status = [str(j.status()) for j in jobs]
    print("Job status:", status)
    if not all(s.endswith("DONE") for s in status):
        sys.exit("Not finished yet - try again later. (Check the Workloads page on quantum.cloud.ibm.com.)")
    exps = build_experiments()
    for e, (g2, d) in zip(exps, man["gates"]):
        e["two_qubit_gates"], e["depth"] = g2, d
    usage = 0.0
    for j in jobs:
        try:
            usage += float(j.usage())
        except Exception:
            usage = None
            break
    res = analyse(exps, [counts_of(r) for r in jobs[0].result()], [counts_of(r) for r in jobs[1].result()],
                  man["dd_idx"], man["backend"], usage)
    json.dump(res, open("results/hw_results.json", "w"), indent=1)
    print_table(res)
    make_figure(res, "figures/hw_results.png")
    print("\nSaved results/hw_results.json and figures/hw_results.png")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "dry-run", "submit", "collect"])
    ap.add_argument("--yes", action="store_true", help="submit without the y/N prompt (for non-interactive use)")
    ARGS = ap.parse_args()
    {"setup": cmd_setup, "dry-run": cmd_dry_run, "submit": cmd_submit, "collect": cmd_collect}[ARGS.command]()
