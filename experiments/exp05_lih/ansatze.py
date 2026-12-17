"""
experiment 05: UCCSD vs hardware-efficient ansatz on LiH (RQ1, the third molecule).

LiH in STO-3G: 6 spatial orbitals, 4 electrons, 10 qubits after parity reduction (H2 has 2,
the H4 chain 6). the question is how the two architectures scale with the register:
UCCSD grows to 92 parameters and ~6700 CNOT, HEA stays shallow but has more angles to train.

for every bond length R (Li at the origin, H at distance R):
  - classical references from PySCF: HF, CCSD, FCI, weight of HF in the FCI state
  - VQE-UCCSD, started from HF (theta = 0), deterministic, at all 9 bond lengths
  - VQE-HEA with the setting that worked best on H4 (exp02): spin penalty mu <S^2> in the cost,
    mu = 0.1 Ha, 2 / 4 / 6 layers, 5 random starts, at 3 bond lengths (near equilibrium,
    middle, stretched). HEA on 10 qubits costs ~0.3 s per gradient at 6 layers, so the full
    grid would take days; 3 bond lengths answer the scaling question.
per VQE run we record the true energy (without the penalty), circuit resources, training cost,
<N>, <S^2> and fidelity.

training uses src.fastsim (exact numpy statevector; UCCSD excitations are applied as Pauli
rotations, see its docstring); every final energy is re-checked with qiskit's StatevectorEstimator.

run (from repo root):  uv run python experiments/exp05_lih/ansatze.py [--workers 8]
        uv run python experiments/exp05_lih/ansatze.py --summary   (best start per setting, no training)
output: results/exp05_lih_results.csv (one row per method x bond length x layers x seed),
        results/exp05_lih_meta.json; trained angles of every run in results/runs/exp05_lih/<run>.json
partial results are checkpointed to results/exp05_lih_partial.jsonl, so an interrupted
run resumes where it stopped (just start it again).
"""

import os

# one BLAS thread per worker: with several worker processes, multithreaded BLAS on tiny
# matrices oversubscribes the CPU and makes everything ~30x slower
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent / "results"   # this experiment's outputs
from src import ansatze, hamiltonians as hm, runlog, tracking  # noqa: E402
from src.classical import reference_energies  # noqa: E402
from src.train import run_vqe  # noqa: E402

warnings.filterwarnings("ignore")

CONFIG = {
    "molecule": "LiH",
    "basis": hm.BASIS,
    "bond_lengths_A": [round(x, 3) for x in np.arange(1.0, 3.01, 0.25)],
    "hea_bond_lengths_A": [1.5, 2.25, 3.0],
    "hea_layers": [2, 4, 6],
    "seeds": [0, 1, 2, 3, 4],
    "mu_Ha": 0.1,
    "cost": "<H> + mu <S^2> for HEA (spin penalty, best setting of exp02), <H> for UCCSD",
    "hea_init": "uniform(-0.1, 0.1)",
    "optimizer": "L-BFGS-B, central finite-difference gradient (batched)",
    "maxiter": 10000,
    "gtol": 1e-7,
}
NAME = "exp05_lih"
PARTIAL = OUT / f"{NAME}_partial.jsonl"
EXP = tracking.Experiment(
    NAME, title="UCCSD vs hardware-efficient ansatz on LiH",
    description="VQE with UCCSD (9 bond lengths, 1.0-3.0 Å) and spin-penalised HEA (2, 4, 6 layers, "
                "5 random starts, 3 bond lengths) on LiH, 10 qubits, against HF, CCSD and FCI. "
                "Research question 1.",
    config=CONFIG, root=OUT / "runs", figures=["fig_exp05_lih.png", "fig_exp05_cost_h4_lih.png"])


def lih(r):
    return f"Li 0 0 0; H 0 0 {r}"


def _run_id(r, method, layers=None, seed=None):
    rid = f"d{r:.2f}_{method}"
    return rid + (f"_L{layers}_s{seed}" if layers is not None else "")


def _expect(m, v):
    return float(np.real(np.vdot(v, m @ v)))


def _verify_with_qiskit(circuit, qp, theta, energy):
    from qiskit.primitives import StatevectorEstimator
    ev = StatevectorEstimator().run([(circuit, qp.hamiltonian, theta)]).result()[0].data.evs
    assert abs(float(ev) + qp.e_shift - energy) < 1e-9, "fastsim and qiskit disagree"


def _vqe_row(r, method, layers, seed, circuit, qp, mu, theta0):
    e_fci, psi_exact, _ = hm.exact_ground_state(qp)
    h = qp.matrix()
    s2 = hm.spin_operators(qp)[0].to_matrix()
    params = {"d_A": r, "method": method, "layers": layers, "seed": seed, "mu_Ha": mu}
    with EXP.run(_run_id(r, method, layers, seed), params, reference=e_fci) as run:
        res = run_vqe(circuit, h + mu * s2 if mu else h, qp.e_shift, theta0,
                      maxiter=CONFIG["maxiter"], gtol=CONFIG["gtol"], callback=run.log)
        psi = res.state
        e = _expect(h, psi) + qp.e_shift                 # true energy, without the penalty
        _verify_with_qiskit(circuit, qp, res.theta, e)
        row = {
            **params,
            "E_Ha": e, "dE_mHa": 1e3 * (e - e_fci),
            **ansatze.resources(circuit),
            "evaluations": res.evaluations, "iterations": res.iterations,
            "converged": res.converged,
            "N": _expect(qp.number_op.to_matrix(), psi),
            "S2": _expect(s2, psi),
            "fidelity": float(abs(np.vdot(psi_exact, psi)) ** 2),
        }
        run.finish(**{k: v for k, v in row.items() if k not in params},
                   theta=[float(t) for t in res.theta])
    return row


def task_reference(r):
    """classical references + UCCSD for one bond length."""
    atom = lih(r)
    qp = hm.build(atom)
    ref = reference_energies(atom)
    e_exact, _, _ = hm.exact_ground_state(qp)
    assert abs(e_exact - ref["E_FCI_Ha"]) < 1e-8, f"qubit hamiltonian != FCI at R={r}"
    rows = [{"d_A": r, "method": m, "E_Ha": ref[f"E_{m}_Ha"],
             "dE_mHa": 1e3 * (ref[f"E_{m}_Ha"] - ref["E_FCI_Ha"]),
             "hf_weight": ref["hf_weight"]} for m in ("HF", "CCSD", "FCI")]
    for row in rows:   # classical results: logged as runs without a training history
        with EXP.run(_run_id(r, row["method"]), {"d_A": r, "method": row["method"]},
                     reference=ref["E_FCI_Ha"]) as run:
            run.finish(E_Ha=row["E_Ha"], dE_mHa=row["dE_mHa"], hf_weight=row["hf_weight"])
    circ = ansatze.uccsd(qp)
    rows.append(_vqe_row(r, "UCCSD", None, None, circ, qp, 0.0, np.zeros(circ.num_parameters)))
    return rows


def task_hea(args):
    r, layers, seed = args
    qp = hm.build(lih(r))
    circ = ansatze.hea(qp, layers)
    theta0 = np.random.default_rng(seed).uniform(-0.1, 0.1, circ.num_parameters)
    return [_vqe_row(r, "HEA", layers, seed, circ, qp, CONFIG["mu_Ha"], theta0)]


def print_summary(rows):
    """best of the 5 starts per bond length and depth: what a VQE user would keep (lowest energy,
    chosen without knowing FCI), next to the spread of the starts."""
    def num(v):
        return float(v) if v not in ("", None) else None
    print("\nbest start per setting (lowest energy; trained angles in results/runs/exp05_lih/<run>.json)")
    print(f"{'R (A)':>6} {'method':>8} {'dE best':>9} {'dE median':>10} {'dE worst':>9} {'S2 best':>8} "
          f"{'converged':>9}  best run")
    groups = {}
    for r in rows:
        if r["method"] in ("UCCSD", "HEA"):
            groups.setdefault((num(r["d_A"]), r["method"], num(r["layers"])), []).append(r)
    for (d, method, layers), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0)):
        rs = sorted(rs, key=lambda r: num(r["E_Ha"]))
        de = [num(r["dE_mHa"]) for r in rs]
        best = rs[0]
        name = method if layers is None else f"HEA L{int(layers)}"
        seed = num(best["seed"])
        rid = _run_id(d, method, None if layers is None else int(layers), None if seed is None else int(seed))
        conv = sum(str(r["converged"]) in ("True", "true", "1") for r in rs)
        print(f"{d:>6.2f} {name:>8} {de[0]:>9.3f} {float(np.median(de)):>10.3f} {max(de):>9.3f} "
              f"{num(best['S2']):>8.4f} {conv:>6}/{len(rs)}  {rid}")


def _key(row):
    return (row["d_A"], row["method"], row.get("layers"), row.get("seed"))


def _run(job):
    kind, arg = job
    return task_reference(arg) if kind == "ref" else task_hea(arg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summary", action="store_true", help="print the best start per setting from the saved CSV")
    parser.add_argument("--force", action="store_true", help="run again although results already exist")
    args = parser.parse_args()
    csv = OUT / f"{NAME}_results.csv"
    if args.summary:
        print_summary(runlog.load(csv))
        return
    if csv.exists() and not PARTIAL.exists() and not args.force:
        print(f"results already exist ({csv.name}); nothing to do. --summary prints them, "
              "--force runs everything again (overwrites the run logs).")
        return
    started = time.time()

    done = []
    if PARTIAL.exists():
        done = [json.loads(line) for line in PARTIAL.read_text().splitlines() if line]
    done_keys = {_key(r) for r in done}

    # longest jobs first, so the workers finish together
    jobs = [("hea", (r, L, s)) for L in sorted(CONFIG["hea_layers"], reverse=True)
            for r in CONFIG["hea_bond_lengths_A"] for s in CONFIG["seeds"]
            if (r, "HEA", L, s) not in done_keys]
    jobs += [("ref", r) for r in CONFIG["bond_lengths_A"] if (r, "UCCSD", None, None) not in done_keys]
    print(f"{len(done)} rows already done, {len(jobs)} jobs to run")
    n_hea = len(CONFIG["hea_bond_lengths_A"]) * len(CONFIG["hea_layers"]) * len(CONFIG["seeds"])
    EXP.start(n_runs=4 * len(CONFIG["bond_lengths_A"]) + n_hea)

    PARTIAL.parent.mkdir(exist_ok=True)
    # spawn: workers build their own hamiltonians (forked workers can deadlock in qiskit, see exp03)
    with mp.get_context("spawn").Pool(args.workers) as pool, open(PARTIAL, "a") as log:
        for i, rows in enumerate(pool.imap_unordered(_run, jobs), 1):
            for r in rows:
                log.write(json.dumps(r) + "\n")
            log.flush()
            done += rows
            r = rows[-1]
            print(f"[{i}/{len(jobs)}] R={r['d_A']} {r['method']} L={r.get('layers')} "
                  f"seed={r.get('seed')}  dE={r['dE_mHa']:.3f} mHa", flush=True)

    columns = ["d_A", "method", "layers", "seed", "mu_Ha", "E_Ha", "dE_mHa", "hf_weight", "params",
               "cnot", "depth", "evaluations", "iterations", "converged", "N", "S2", "fidelity"]
    order = {"HF": 0, "CCSD": 1, "FCI": 2, "UCCSD": 3, "HEA": 4}
    rows = sorted(done, key=lambda r: (r["d_A"], order[r["method"]], r.get("layers") or 0,
                                       r.get("seed") or 0))
    rows = [{c: r.get(c, "") if r.get(c) is not None else "" for c in columns} for r in rows]
    runlog.save(NAME, rows, CONFIG, started, out_dir=OUT)
    PARTIAL.unlink()
    EXP.finish()
    print_summary(runlog.load(OUT / f"{NAME}_results.csv"))


if __name__ == "__main__":
    main()
