# exp05: UCCSD vs hardware-efficient ansatz on LiH (RQ1)

LiH in STO-3G: 6 spatial orbitals, 4 electrons, 10 qubits after parity reduction (H₂ has 2, the H₄ chain 6). The third molecule of RQ1: how do the two architectures scale with the register? UCCSD grows to 92 angles and ~6700 CNOT; HEA stays shallow but has more angles to train.

## Scripts (run from the repository root)

| script | what it does | output in `results/` |
|---|---|---|
| `ansatze.py` | VQE-UCCSD at 9 bond lengths (1.0–3.0 Å), HEA with a spin penalty (μ = 0.1 Ha, the best setting of exp02) with 2, 4, 6 layers and 5 random starts at 1.5, 2.25 and 3.0 Å, HF / CCSD / FCI references | `exp05_lih_results.csv`, `runs/exp05_lih/` |

```
uv run python experiments/exp05_lih/ansatze.py --workers 8
uv run python experiments/exp05_lih/ansatze.py --summary   # best start per setting, no training
uv run python experiments/exp05_lih/plot.py [--pl]          # figures (--pl: polish thesis versions)
```

The HEA runs take most of the time (6 layers: ~0.3 s per gradient, up to 10 000 iterations). The script resumes from `exp05_lih_partial.jsonl` after an interruption; start it again with the same command.

UCCSD on 10 qubits is fast only because `src/fastsim.py` applies each excitation as Pauli rotations instead of ~6700 compiled CNOTs (~8x faster, same state to 1e-14, checked against qiskit).

## Result

LiH is weakly correlated over the whole range: the HF weight in the exact state falls only from 98% (1.0 Å) to 72% (3.0 Å); for comparison, the H₄ chain falls to 33%. HF error grows from 17 to 88 mHa.

- UCCSD (92 parameters, ~6700 CNOT, median 9.4k circuit evaluations): within 0.09 mHa of FCI at all 9 bond lengths, practically on top of CCSD (UCCSD 0.005–0.089 mHa, CCSD 0.005–0.081 mHa). ⟨S²⟩ ≤ 3·10⁻⁸.
- HEA with spin penalty (μ = 0.1 Ha), best of 5 starts:

| layers | params | CNOT | 1.5 Å | 2.25 Å | 3.0 Å | runs within 1.6 mHa | median evaluations |
|---|---|---|---|---|---|---|---|
| 2 | 60 | 18 | 19.0 | 13.3 | 43.5 | 0 / 15 | 105k |
| 4 | 100 | 36 | 3.67 | 7.11 | 1.62 | 0 / 15 | 815k |
| 6 | 140 | 54 | 2.97 | 0.75 | 0.41 | 4 / 15 | 2.9M |

  (errors in mHa vs FCI)
- Many shallow HEA runs stop exactly at the HF energy (within 0.5 mHa): 5 of 15 at 2 layers, 9 of 15 at 4 layers, none at 6. Five 2-layer runs end above HF with ⟨S²⟩ ≈ 1 (spin-contaminated). The 6-layer runs mostly hit the 10 000-iteration limit (12 of 15), so they may still be improving.
- Cost: the worst median error over the three bond lengths falls 88 → 43.5 → 8.7 mHa with 2 → 4 → 6 layers, never below chemical accuracy, at 11–310× the circuit evaluations of UCCSD. `fig_exp05_cost_h4_lih` puts this next to H₄ (exp02): worst error vs training cost for UCCSD and penalised HEA (6 layers, one start and best of 5).
- Takeaway for RQ1: on a weakly correlated molecule the chemistry-based circuit wins on accuracy and training cost; HEA's advantage is only the circuit size (54 vs ~6700 CNOT), which matters on hardware. Opposite to H₄, where strong correlation capped UCCSD and penalised HEA with restarts reached chemical accuracy everywhere.

Figures: `fig_exp05_lih` (error vs bond length, HF weight), `fig_exp05_cost_h4_lih` (RQ1: worst error vs training cost, H₄ and LiH); `_pl` versions for the thesis text.
