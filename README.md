# URECA-pauli-truncation

Machine learning for choosing which Pauli paths to truncate in Pauli propagation, for URECA.

The question: can a machine-learning model decide which Pauli strings to cut during
Pauli propagation better than the standard truncation rules (coefficient threshold,
weight cutoff, Top-K)?

## The idea

Pauli propagation pushes an observable backwards through a circuit, so the number of
Pauli strings grows and some must be cut. For each string at each step, its exact
**contribution** to the final answer is

    contribution = coefficient × ⟨ψ|P|ψ⟩

where |ψ⟩ is the state made by the gates not yet processed (the earlier part of the
circuit). Deleting the string changes the final answer by exactly this amount, so it is
the label the model learns from. Labels are computed with no truncation, on systems
small enough to simulate exactly.

Every dataset is checked: at every step of every circuit, the contributions must add up
to the exact expectation value (they do, to about 1e-15).

## 1. One-qubit sanity check (`one_qubit_sanity/`)

10,000 random one-qubit circuits (3–10 rotations), 168,581 labelled strings; train on
8,000 circuits, test on 2,000 unseen ones. Cross-checked against PauliPropagation.jl:
coefficients and final answer match exactly.

Using each rule to truncate during propagation (1,000 test circuits):

| Truncation rule | Mean error | Strings carried |
|---|---|---|
| No truncation | 0 | 16.7 |
| Coefficient threshold 0.2 | 0.034 | 10.7 |
| Model A: string + coefficient only | 0.098 | 10.0 |
| Model B: + list of remaining gates | 0.0039 | 10.2 |
| Model C: + forward-state summary | 0.0026 | 10.1 |
| Best possible (true labels) | 0.0026 | 10.1 |

Main finding: the model needs information about the gates not yet processed. Without
it (model A), the model does worse than the standard rule, even though it scores 89%
per string, because its few mistakes delete strings that matter a lot.

## 2. Scaling up to 2–6 qubits (`multi_qubit_scaling/`)

TFIM-style Trotter circuits (RZZ on a chain, RX on every qubit, half with extra RZ),
3–6 layers, random angles. Each rule keeps the best K strings after every layer.

Mean error in the final answer (single run):

| Rule | 4 qubits, K=16 | 4 qubits, K=32 | 6 qubits, K=16 | 6 qubits, K=64 |
|---|---|---|---|---|
| Largest coefficient (standard) | 0.0045 | 0.0016 | 0.0021 | 0.0006 |
| Model B: + angles of remaining layers | 0.0026 | 0.0009 | 0.0014 | 0.0002 |
| Model C: + each qubit's Bloch vector | 0.0023 | 0.0005 | 0.0008 | 0.0001 |
| No-ML formula: coefficient × product of Bloch components | 0.0020 | 0.0005 | 0.0022 | 0.0002 |
| Best possible (true labels) | 0.0015 | 0.0003 | 0.0006 | 0.0001 |

Model B beats the standard rule at every size and budget. A simple formula with no ML
gets much of the same gain, so it should be a baseline going forward.

Caveats: most random circuits are easy (few strings), one run without error bars, one
model per system size, and truncation is applied once per layer rather than per gate.

## How to run

    pip install numpy pandas scikit-learn scipy
    python one_qubit_sanity/sanity_1qubit.py         # about 2 minutes
    python multi_qubit_scaling/sanity_nqubit.py 4    # number of qubits; 4 and 6 take about 12 minutes

Each script writes its dataset and results tables to the folder it is run from. Random
seeds are fixed, so results are reproducible.

## Next steps

- Harder circuits (larger angles, more layers) at 6–10 qubits, where the rules differ most
- Decide whether to beat or build on the no-ML formula
- Move data generation onto PauliPropagation.jl
