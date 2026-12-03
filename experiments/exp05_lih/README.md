# exp05: UCCSD vs hardware-efficient ansatz on LiH (RQ1)

LiH in STO-3G: 6 spatial orbitals, 4 electrons, 10 qubits after parity reduction (H₂ has 2, the H₄ chain 6). The third molecule of RQ1: how do the two architectures scale with the register? UCCSD grows to 92 angles and ~6700 CNOT; HEA stays shallow but has more angles to train.

## Scripts (run from the repository root)

| script | what it does | output in `results/` |
|---|---|---|
| `ansatze.py` | VQE-UCCSD at 9 bond lengths (1.0–3.0 Å), HEA with a spin penalty (μ = 0.1 Ha, the best setting of exp02) with 2, 4, 6 layers and 5 random starts at 1.5, 2.25 and 3.0 Å, HF / CCSD / FCI references | `exp05_lih_results.csv`, `runs/exp05_lih/` |

```
uv run python experiments/exp05_lih/ansatze.py --workers 8
```

The HEA runs take most of the time (6 layers: ~0.3 s per gradient, up to 10 000 iterations). The script resumes from `exp05_lih_partial.jsonl` after an interruption; start it again with the same command.

UCCSD on 10 qubits is fast only because `src/fastsim.py` applies each excitation as Pauli rotations instead of ~6700 compiled CNOTs (~8x faster, same state to 1e-14, checked against qiskit).

## Result

(pending)
