"""
1-qubit sanity check for "AI-learned truncation" in Pauli propagation.

Steps: generate random 1-qubit circuits -> propagate Z backwards gate by gate
(no truncation) -> forward states -> exact contribution label per string ->
sum-check -> feature table -> train small models -> evaluate.

Conventions (same as the Pauli propagation paper):
  R_G(theta) = exp(-i * theta * G / 2)
  Heisenberg rule:  P -> cos(theta) P + sin(theta) P',  P' = (i/2)[G, P]
  Circuit gates are listed in the order they act on the state (Schrodinger order).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score

rng = np.random.default_rng(0)

N_CIRCUITS = 10_000
L_MIN, L_MAX = 3, 10
ANGLE_SCALES = [0.1, 0.3, 1.0, np.pi]   # each circuit draws one scale; angles ~ U(-scale, scale)
TOL = 0.01                               # "kill" if |contribution| < TOL
AXES = "XYZ"

I2 = np.eye(2, dtype=complex)
PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
# Levi-Civita symbol
EPS = np.zeros((3, 3, 3))
for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
    EPS[a, b, c] = 1
    EPS[a, c, b] = -1


def gate_matrix(axis, theta):
    """R_G(theta) = cos(theta/2) I - i sin(theta/2) G"""
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * PAULI[AXES[axis]]


def heisenberg_step(c, axis, theta):
    """Push the operator sum_b c[b] sigma_b backwards through R_axis(theta).
    P' = (i/2)[G,P] = -eps_{G,P,k} sigma_k for P anticommuting with G."""
    new = np.zeros(3)
    for b in range(3):
        if c[b] == 0.0:
            continue
        if b == axis:                       # commutes: unchanged
            new[b] += c[b]
        else:                               # anticommutes: split
            new[b] += np.cos(theta) * c[b]
            k = 3 - axis - b                # the third Pauli
            new[k] += -EPS[axis, b, k] * np.sin(theta) * c[b]
    return new


def bloch(psi):
    return np.array([np.real(np.vdot(psi, PAULI[p] @ psi)) for p in AXES])


def random_circuit():
    L = rng.integers(L_MIN, L_MAX + 1)
    scale = rng.choice(ANGLE_SCALES)
    axes = rng.integers(0, 3, size=L)
    thetas = rng.uniform(-scale, scale, size=L)
    return axes, thetas, scale


def forward_blochs(axes, thetas):
    """Bloch vector of psi_k = g_k ... g_1 |0>, for k = 0..L"""
    psi = np.array([1, 0], dtype=complex)
    out = [bloch(psi)]
    for a, t in zip(axes, thetas):
        psi = gate_matrix(a, t) @ psi
        out.append(bloch(psi))
    return np.array(out)


# ----------------------------------------------------------------------------
# Self-tests of the propagation rule
# ----------------------------------------------------------------------------
def self_tests():
    # (a) Heisenberg rule vs explicit 2x2 matrices
    for _ in range(200):
        axis, theta = rng.integers(0, 3), rng.uniform(-np.pi, np.pi)
        c = rng.normal(size=3)
        O = sum(c[b] * PAULI[AXES[b]] for b in range(3))
        U = gate_matrix(axis, theta)
        O_new = U.conj().T @ O @ U
        c_new = heisenberg_step(c, axis, theta)
        O_rule = sum(c_new[b] * PAULI[AXES[b]] for b in range(3))
        assert np.allclose(O_new, O_rule, atol=1e-12)
    # (b) worked examples from the chat
    c = heisenberg_step(np.array([0, 0, 1.0]), 0, 0.3)          # R_X on Z -> cos Z + sin Y
    assert np.allclose(c, [0, np.sin(0.3), np.cos(0.3)])
    c = heisenberg_step(np.array([1.0, 0, 0]), 2, 0.3)          # R_Z on X -> cos X - sin Y
    assert np.allclose(c, [np.cos(0.3), -np.sin(0.3), 0])
    print("self-tests passed: rule matches 2x2 matrices and the hand-worked examples")


# ----------------------------------------------------------------------------
# Dataset generation
# ----------------------------------------------------------------------------
def generate():
    rows, circuits = [], []
    max_sum_err = 0.0
    for cid in range(N_CIRCUITS):
        axes, thetas, scale = random_circuit()
        L = len(axes)
        B = forward_blochs(axes, thetas)       # B[k] = Bloch vector after first k gates
        exact = B[L][2]                        # <Z> at the end
        c = np.array([0.0, 0.0, 1.0])          # observable Z
        for k in range(L - 1, -1, -1):         # process gate k+1 (1-indexed), k gates remain
            c = heisenberg_step(c, axes[k], thetas[k])
            contrib = c * B[k]
            max_sum_err = max(max_sum_err, abs(contrib.sum() - exact))   # SUM-CHECK
            for b in range(3):
                if abs(c[b]) > 1e-15:
                    rows.append((cid, L, scale, k, AXES[b], c[b], B[k][0], B[k][1], B[k][2],
                                 contrib[b], int(abs(contrib[b]) < TOL)))
        circuits.append((axes, thetas, scale))
    df = pd.DataFrame(rows, columns=["circuit_id", "n_gates", "angle_scale", "gates_remaining",
                                     "pauli", "coeff", "bloch_x", "bloch_y", "bloch_z",
                                     "contribution", "kill"])
    return df, circuits, max_sum_err


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def remaining_gate_features(axes, thetas, k):
    """Remaining (not yet processed) gates g_k, g_{k-1}, ..., g_1, nearest first, padded."""
    f = np.zeros(L_MAX * 5)
    for j, idx in enumerate(range(k - 1, -1, -1)):
        f[j * 5 + axes[idx]] = 1.0
        f[j * 5 + 3] = np.sin(thetas[idx])
        f[j * 5 + 4] = np.cos(thetas[idx])
    return f


def base_features(pauli_idx, coeff, k):
    f = np.zeros(6)
    f[pauli_idx] = 1.0
    f[3] = coeff
    f[4] = abs(coeff)
    f[5] = k
    return f


def features(kind, pauli_idx, coeff, k, axes, thetas, bloch_k):
    f = base_features(pauli_idx, coeff, k)
    if kind == "A":       # no information about the remaining gates
        return f
    if kind == "B":       # raw list of remaining gates
        return np.concatenate([f, remaining_gate_features(axes, thetas, k)])
    if kind == "C":       # compact summary of the remaining gates: forward Bloch vector
        return np.concatenate([f, bloch_k])
    raise ValueError(kind)


def build_matrix(df, circuits, kind):
    X = np.empty((len(df), len(features(kind, 0, 0.0, 0, *circuits[0][:2], np.zeros(3)))))
    for i, r in enumerate(df.itertuples(index=False)):
        axes, thetas, _ = circuits[r.circuit_id]
        X[i] = features(kind, AXES.index(r.pauli), r.coeff, r.gates_remaining, axes, thetas,
                        np.array([r.bloch_x, r.bloch_y, r.bloch_z]))
    return X


# ----------------------------------------------------------------------------
# End-to-end evaluation: use a rule as the truncation rule
# ----------------------------------------------------------------------------
def run_truncated(axes, thetas, rule):
    """rule(pauli_idx, coeff, k, axes, thetas, bloch_k) -> True to kill.
    Returns (estimate of <Z>, number of string-steps carried)."""
    L = len(axes)
    B = forward_blochs(axes, thetas)
    c = np.array([0.0, 0.0, 1.0])
    carried = 0
    for k in range(L - 1, -1, -1):
        c = heisenberg_step(c, axes[k], thetas[k])
        for b in range(3):
            if abs(c[b]) > 1e-15 and rule(b, c[b], k, axes, thetas, B[k]):
                c[b] = 0.0
        carried += int(np.sum(np.abs(c) > 1e-15))
    return c[2], carried, B[L][2]     # overlap with |0>: only Z counts


def evaluate_rule(test_ids, circuits, rule):
    errs, carried = [], []
    for cid in test_ids:
        axes, thetas, _ = circuits[cid]
        est, n, exact = run_truncated(axes, thetas, rule)
        errs.append(abs(est - exact))
        carried.append(n)
    return np.mean(errs), np.max(errs), np.mean(carried)


def model_rule(model, kind):
    def rule(b, coeff, k, axes, thetas, bloch_k):
        x = features(kind, b, coeff, k, axes, thetas, bloch_k).reshape(1, -1)
        return bool(model.predict(x)[0])
    return rule


if __name__ == "__main__":
    self_tests()

    df, circuits, max_sum_err = generate()
    print(f"\ncircuits: {N_CIRCUITS}   rows (strings): {len(df)}")
    print(f"SUM-CHECK  max |sum of contributions - exact <Z>| over every step of every circuit: {max_sum_err:.2e}")
    print(f"kill fraction (|contribution| < {TOL}): {df.kill.mean():.3f}")
    df.to_csv("dataset_1qubit.csv", index=False)

    # one printed worked example for hand-checking
    axes, thetas = np.array([2, 0]), np.array([0.4, 0.3])     # RZ(0.4) then RX(0.3), measure Z
    B = forward_blochs(axes, thetas)
    c = np.array([0.0, 0.0, 1.0])
    print("\nHand-check circuit: RZ(0.4) then RX(0.3), observable Z, start |0>")
    for k in (1, 0):
        c = heisenberg_step(c, axes[k], thetas[k])
        print(f"  after undoing gate {k+1}: coeffs X,Y,Z = {np.round(c, 6)}   "
              f"contributions = {np.round(c * B[k], 6)}   sum = {np.sum(c * B[k]):.6f}")
    print(f"  exact <Z> = cos(0.3) = {np.cos(0.3):.6f}")

    # train / test split BY CIRCUIT
    ids = rng.permutation(N_CIRCUITS)
    test_ids = set(ids[: N_CIRCUITS // 5].tolist())
    is_test = df.circuit_id.isin(test_ids).values
    y = df.kill.values
    print(f"\ntrain rows: {np.sum(~is_test)}   test rows: {np.sum(is_test)}")
    print(f"always-keep baseline accuracy on test: {1 - y[is_test].mean():.3f}")

    def make_models():
        return {
            "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "boosted trees": HistGradientBoostingClassifier(max_iter=300, random_state=0),
            "small neural net": make_pipeline(StandardScaler(),
                                              MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=200,
                                                            early_stopping=True, random_state=0)),
        }

    kinds = {"A": "A: string + coefficient only",
             "B": "B: + raw list of remaining gates",
             "C": "C: + forward-state summary (Bloch vector)"}
    fitted = {}
    results = []
    for kind, desc in kinds.items():
        X = build_matrix(df, circuits, kind)
        for name, model in make_models().items():
            model.fit(X[~is_test], y[~is_test])
            p = model.predict(X[is_test])
            results.append((desc, name, accuracy_score(y[is_test], p),
                            balanced_accuracy_score(y[is_test], p),
                            precision_score(y[is_test], p, zero_division=0),
                            recall_score(y[is_test], p, zero_division=0)))
            fitted[(kind, name)] = model
            # accuracy by number of remaining gates, for the trees
            if name == "boosted trees":
                kk = df.gates_remaining.values[is_test]
                by_k = {int(k): round(balanced_accuracy_score(y[is_test][kk == k], p[kk == k]), 3)
                        for k in sorted(set(kk)) if len(set(y[is_test][kk == k])) > 1}
                print(f"  [{kind}] boosted trees balanced accuracy by gates remaining: {by_k}")
    res = pd.DataFrame(results, columns=["features", "model", "accuracy", "balanced_acc",
                                         "kill_precision", "kill_recall"])
    print("\nPER-STRING RESULTS (test circuits)")
    print(res.round(3).to_string(index=False))
    res.to_csv("results_per_string.csv", index=False)

    # end-to-end
    test_list = sorted(test_ids)[:1000]
    e2e = []
    e2e.append(("no truncation", *evaluate_rule(test_list, circuits, lambda *a: False)))
    for eps in [0.01, 0.03, 0.1, 0.2]:
        e2e.append((f"coefficient threshold {eps}",
                    *evaluate_rule(test_list, circuits, lambda b, c, *a, eps=eps: abs(c) < eps)))
    e2e.append((f"oracle (true |contribution| < {TOL})",
                *evaluate_rule(test_list, circuits,
                               lambda b, c, k, ax, th, bl: abs(c * bl[b]) < TOL)))
    for kind in "ABC":
        e2e.append((f"boosted trees, features {kind}",
                    *evaluate_rule(test_list, circuits, model_rule(fitted[(kind, "boosted trees")], kind))))
    e2e = pd.DataFrame(e2e, columns=["truncation rule", "mean_abs_error", "max_abs_error",
                                     "avg_strings_carried"])
    print("\nEND-TO-END RESULTS (1000 test circuits)")
    print(e2e.round(4).to_string(index=False))
    e2e.to_csv("results_end_to_end.csv", index=False)
