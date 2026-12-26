"""Repeated hardware runs of the coverage circuits (penalty QUBO, instance B, p = 1..3) for statistics.

  python hw_repeat.py submit   # 3 circuits x 3 repetitions x 4,000 shots in one job on ibm_fez (uses QPU time)
  python hw_repeat.py collect  # download, score, save results/hw_repeat.json (free)
"""
import json, math, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")

SHOTS, REPS, BACKEND = 4000, 3, "ibm_fez"
MAN = "results/hw_repeat_manifest.json"


def coverage_experiments():
    import run_on_ibm as r
    return [e for e in r.build_experiments() if e["group"] == "cpp"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 5), round(c + h, 5)]


def submit():
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
    from qiskit.transpiler import generate_preset_pass_manager
    exps = coverage_experiments()
    be = QiskitRuntimeService().backend(BACKEND)
    print("backend:", be.name, "queued jobs:", be.status().pending_jobs)
    pm = generate_preset_pass_manager(optimization_level=3, backend=be, seed_transpiler=7)
    tqs = pm.run([e["circuit"] for e in exps])
    gates = [int(sum(v for k, v in t.count_ops().items() if k in ("cz", "ecr", "cx"))) for t in tqs]
    pubs = [tqs[i] for _ in range(REPS) for i in range(len(tqs))]
    s = Sampler(mode=be)
    s.options.default_shots = SHOTS
    job = s.run(pubs)
    json.dump(dict(backend=be.name, job_id=job.job_id(), reps=REPS, shots=SHOTS,
                   labels=[e["label"] for e in exps], two_qubit_gates=gates), open(MAN, "w"), indent=1)
    print("submitted", len(pubs), "circuits, job", job.job_id(), "two-qubit gates", gates)


def collect():
    from qiskit_ibm_runtime import QiskitRuntimeService
    from core.qaoa_sim import counts_to_probs
    man = json.load(open(MAN))
    job = QiskitRuntimeService().job(man["job_id"])
    st = str(job.status())
    print("status:", st)
    if not st.endswith("DONE"):
        sys.exit("not finished yet")
    exps = coverage_experiments()
    res = job.result()
    out = dict(backend=man["backend"], job_id=man["job_id"], date=str(job.creation_date)[:10], shots=SHOTS,
               reps=REPS, two_qubit_gates=man["two_qubit_gates"], circuits=[])
    try:
        out["usage_seconds"] = float(job.usage())
    except Exception:
        out["usage_seconds"] = None
    raw = {}
    for i, e in enumerate(exps):
        ks = []
        for r in range(REPS):
            counts = res[r * len(exps) + i].data.meas.get_counts()
            raw[f"{e['label']} rep{r + 1}"] = counts
            pr = counts_to_probs(counts, e["n"])
            ks.append(int(round(pr[e["valid"]].sum() * SHOTS)))
        p = np.array(ks) / SHOTS
        tot = sum(ks)
        out["circuits"].append(dict(label=e["label"], valid_shots=ks, p_valid=[round(float(v), 5) for v in p],
                                    mean=round(float(p.mean()), 5), sd=round(float(p.std(ddof=1)), 5),
                                    pooled=round(tot / (SHOTS * REPS), 5), pooled_wilson95=wilson(tot, SHOTS * REPS)))
        print(out["circuits"][-1])
    json.dump(out, open("results/hw_repeat.json", "w"), indent=1)
    json.dump(raw, open("results/hw_repeat_raw_counts.json", "w"))
    print("saved results/hw_repeat.json, QPU seconds:", out["usage_seconds"])


if __name__ == "__main__":
    {"submit": submit, "collect": collect}[sys.argv[1]]()
