"""
n-qubit sanity check for "AI-learned truncation" in Pauli propagation.

Usage:  python sanity_nqubit.py N_QUBITS [N_CIRCUITS]

Pipeline: random Trotter-style circuits -> propagate Z_i backwards layer by layer
(no truncation) -> forward states -> exact contribution of every Pauli string at
every layer -> sum-check -> features -> train models to predict log|contribution|
-> use them as a "keep the top K strings" truncation rule and compare with the
standard rules at the same budget K.

Conventions (as in the Pauli propagation paper):
  R_G(theta) = exp(-i theta G / 2);  P -> cos(theta) P + sin(theta) (i/2)[G,P]
  Pauli digit per qubit: 0=I, 1=X, 2=Y, 3=Z (product of two Paulis = XOR of digits)
  A string's index is sum_q digit_q * 4^q ; qubit 1 is q=0 and is printed leftmost.
"""
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
DEFAULT_CIRCS = {2: 3000, 3: 2000, 4: 1500, 5: 800, 6: 500}
N_CIRCUITS = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_CIRCS.get(N, 500)
L_MIN, L_MAX = 3, 6
ANGLE_SCALES = [0.1, 0.3, 0.6, 1.0]
ROWS_PER_PAUSE = 200          # training rows sampled per (circuit, layer)
BUDGETS = {2: [2, 4, 8], 3: [4, 8, 16, 32], 4: [8, 16, 32, 64], 5: [16, 64, 256], 6: [16, 64, 256, 1024]}[N]
N_E2E = {2: 300, 3: 200, 4: 150, 5: 100, 6: 60}[N]
FLOOR = 1e-8                  # contributions below this are treated as "zero" in log space
rng = np.random.default_rng(N)

DIM, NP = 2 ** N, 4 ** N
LETTERS = "IXYZ"
SIG = [np.eye(2, dtype=complex),
       np.array([[0, 1], [1, 0]], dtype=complex),
       np.array([[0, -1j], [1j, 0]], dtype=complex),
       np.array([[1, 0], [0, -1]], dtype=complex)]

# ---- Pauli algebra tables --------------------------------------------------
# single-qubit products: sigma_a sigma_b = PH1[a,b] * sigma_{a xor b}
PH1 = np.zeros((4, 4), dtype=complex)
for a in range(4):
    for b in range(4):
        M = SIG[a] @ SIG[b]
        t = SIG[a ^ b]
        i, j = np.argwhere(np.abs(t) > 0)[0]
        PH1[a, b] = M[i, j] / t[i, j]
        assert np.allclose(M, PH1[a, b] * t)

IDX = np.arange(NP)
DIGITS = np.stack([(IDX >> (2 * q)) & 3 for q in range(N)], axis=1)        # (NP, N)
WEIGHT = (DIGITS != 0).sum(1)
NXY = ((DIGITS == 1) | (DIGITS == 2)).sum(1)
IZ_ONLY = NXY == 0                                                          # worth 1 in |0..0>
BITS = np.stack([(np.arange(DIM) >> q) & 1 for q in range(N)], axis=1)      # (DIM, N)

# action of every Pauli string on basis states: P|b> = PHASE[P,b] |PERM[P,b]>
XMASK = sum((((DIGITS[:, q] == 1) | (DIGITS[:, q] == 2)).astype(int) << q) for q in range(N))
PERM = XMASK[:, None] ^ np.arange(DIM)[None, :]
PHASE = np.ones((NP, DIM), dtype=complex)
for q in range(N):
    d = DIGITS[:, q][:, None]
    s = 1 - 2 * BITS[:, q][None, :]                 # (-1)^b
    PHASE *= np.where(d == 2, 1j * s, np.where(d == 3, s, 1))


def code(letters_on_qubits):
    """e.g. {0:'Z', 1:'Z'} -> index of ZZ on qubits 1,2"""
    return sum(LETTERS.index(p) << (2 * q) for q, p in letters_on_qubits.items())


def to_text(idx):
    return "".join(LETTERS[d] for d in DIGITS[idx])


_gate_cache = {}


def gate_tables(g):
    """For generator g: (indices A that anticommute with g, their partners, signs)."""
    if g not in _gate_cache:
        gd = DIGITS[g]
        anti = (((gd[None, :] != 0) & (DIGITS != 0) & (gd[None, :] != DIGITS)).sum(1) % 2) == 1
        A = IDX[anti]
        ph = np.prod(PH1[gd[None, :], DIGITS[A]], axis=1)       # G * P = ph * (G xor P)
        sgn = 1j * ph                                           # P' = i G P
        assert np.allclose(sgn.imag, 0)
        _gate_cache[g] = (A, A ^ g, sgn.real)
    return _gate_cache[g]


def heis_gate(c, g, theta):
    """Push operator (dense coefficient vector c) backwards through R_g(theta)."""
    A, partner, sgn = gate_tables(g)
    new = c.copy()
    new[A] = np.cos(theta) * c[A]
    new[partner] += np.sin(theta) * sgn * c[A]
    return new


def fwd_gate(psi, g, theta):
    Gpsi = np.empty_like(psi)
    Gpsi[PERM[g]] = PHASE[g] * psi
    return np.cos(theta / 2) * psi - 1j * np.sin(theta / 2) * Gpsi


def all_expvals(psi):
    """<psi|P|psi> for every Pauli string P (real)."""
    return np.real(np.sum(np.conj(psi[PERM]) * PHASE * psi[None, :], axis=1))


# ---- circuits ----------------------------------------------------------------
EDGES = [(q, q + 1) for q in range(N - 1)]
G_ZZ = [code({a: "Z", b: "Z"}) for a, b in EDGES]
G_X = [code({q: "X"}) for q in range(N)]
G_Z = [code({q: "Z"}) for q in range(N)]
LAYER_GENS = G_ZZ + G_X + G_Z                 # order the gates act on the state within a layer
SLOTS = len(LAYER_GENS)                       # 3N-1 angles per layer
SINGLE = np.array([[code({q: p}) for p in "XYZ"] for q in range(N)])   # weight-1 indices


def random_circuit():
    """TFIM Trotter layers (RZZ on a chain, RX on all), or 'tilted' (plus RZ on all)."""
    L = int(rng.integers(L_MIN, L_MAX + 1))
    scale = float(rng.choice(ANGLE_SCALES))
    ang = rng.uniform(-scale, scale, size=(L, SLOTS))
    tilted = bool(rng.integers(0, 2))
    if not tilted:
        ang[:, -N:] = 0.0
    return dict(L=L, scale=scale, tilted=tilted, ang=ang, obs=int(rng.integers(0, N)))


def forward_expvals(circ):
    """E[k] = expectation of every Pauli string in the state after the first k layers."""
    psi = np.zeros(DIM, dtype=complex)
    psi[0] = 1
    E = [all_expvals(psi)]
    for l in range(circ["L"]):
        for g, th in zip(LAYER_GENS, circ["ang"][l]):
            if th != 0.0:
                psi = fwd_gate(psi, g, th)
        E.append(all_expvals(psi))
    return E


def heis_layer(c, circ, l):
    for g, th in zip(LAYER_GENS[::-1], circ["ang"][l][::-1]):
        if th != 0.0:
            c = heis_gate(c, g, th)
    return c


# ---- features ------------------------------------------------------------------
def feats(kind, idx, coeff, k, circ, E_k):
    n = len(idx)
    d = DIGITS[idx]
    onehot = np.zeros((n, 4 * N), dtype=np.float32)
    for q in range(N):
        onehot[np.arange(n), 4 * q + d[:, q]] = 1
    obs = np.zeros((n, N), dtype=np.float32)
    obs[:, circ["obs"]] = 1
    base = np.column_stack([np.log10(np.abs(coeff) + 1e-300).clip(-12), WEIGHT[idx], NXY[idx],
                            np.full(n, k), np.full(n, circ["L"])]).astype(np.float32)
    parts = [base, onehot, obs]
    if kind == "B":                       # raw angles of the layers not yet processed, nearest first
        rem = np.zeros((L_MAX, SLOTS, 2), dtype=np.float32)
        a = circ["ang"][:k][::-1]
        rem[:k, :, 0], rem[:k, :, 1] = np.sin(a), np.cos(a)
        parts.append(np.broadcast_to(rem.reshape(1, -1), (n, rem.size)))
    if kind == "C":                       # local summary of the forward state: each qubit's Bloch vector
        bl = E_k[SINGLE]                                              # (N, 3)
        ext = np.concatenate([np.ones((N, 1)), bl], axis=1)           # component 1 for identity
        rel = ext[np.arange(N)[None, :], d]                           # (n, N): r_{q, P_q}
        mf = np.log10(np.abs(np.prod(rel, axis=1)) + 1e-300).clip(-12)
        parts += [np.broadcast_to(bl.reshape(1, -1), (n, 3 * N)).astype(np.float32),
                  rel.astype(np.float32), mf[:, None].astype(np.float32)]
    return np.concatenate(parts, axis=1)


def meanfield_score(idx, coeff, E_k):
    ext = np.concatenate([np.ones((N, 1)), E_k[SINGLE]], axis=1)
    return np.abs(coeff) * np.abs(np.prod(ext[np.arange(N)[None, :], DIGITS[idx]], axis=1))


# ---- self-tests -------------------------------------------------------------------
def self_tests():
    def dense(idx):
        M = np.array([[1.0 + 0j]])
        for q in range(N - 1, -1, -1):          # q=0 is the least significant bit
            M = np.kron(M, SIG[DIGITS[idx, q]])
        return M
    if N <= 3:
        for _ in range(30):
            g = int(rng.integers(1, NP))
            th = rng.uniform(-np.pi, np.pi)
            c = rng.normal(size=NP)
            O = sum(c[i] * dense(i) for i in range(NP))
            G = dense(g)
            U = np.cos(th / 2) * np.eye(DIM) - 1j * np.sin(th / 2) * G
            c2 = heis_gate(c, g, th)
            assert np.allclose(U.conj().T @ O @ U, sum(c2[i] * dense(i) for i in range(NP)), atol=1e-10)
            psi = rng.normal(size=DIM) + 1j * rng.normal(size=DIM)
            psi /= np.linalg.norm(psi)
            assert np.allclose(fwd_gate(psi, g, th), U @ psi)
            ev = all_expvals(psi)
            assert np.allclose(ev, [np.real(np.vdot(psi, dense(i) @ psi)) for i in range(NP)])
        print("self-test passed: Pauli rule, forward gates and expectation values match explicit matrices")
    if N == 2:
        # Theory Box 2: RZZ(-0.8), RX(pi/3) on qubit 2, RX(0.3) on qubit 1; observable ZI
        gates = [(code({0: "Z", 1: "Z"}), -0.8), (code({1: "X"}), np.pi / 3), (code({0: "X"}), 0.3)]
        c = np.zeros(NP)
        c[code({0: "Z"})] = 1
        psi_states = []
        psi = np.zeros(DIM, dtype=complex)
        psi[0] = 1
        psi_states.append(psi)
        for g, th in gates:
            psi = fwd_gate(psi, g, th)
            psi_states.append(psi)
        print("\nTheory Box 2 (expected final operator: 0.96 ZI + 0.21 YI - 0.21 XZ, answer 0.96)")
        for k in (2, 1, 0):
            c = heis_gate(c, *gates[k])
            E = all_expvals(psi_states[k])
            nz = np.flatnonzero(np.abs(c) > 1e-12)
            print(f"  {k} gates left: " + "  ".join(f"{c[i]:+.4f} {to_text(i)}" for i in nz)
                  + "   | contributions: " + "  ".join(f"{to_text(i)}={c[i]*E[i]:+.4f}" for i in nz)
                  + f"   | sum={np.sum(c*E):.4f}")
        final = {to_text(i): c[i] for i in np.flatnonzero(np.abs(c) > 1e-12)}
        assert np.isclose(final["ZI"], np.cos(0.3)) and np.isclose(final["YI"], np.sin(0.3) * np.cos(0.8))
        assert np.isclose(final["XZ"], np.sin(0.3) * np.sin(-0.8)) and len(final) == 3
        assert np.isclose(c[IZ_ONLY].sum(), np.cos(0.3))
        print("  Theory Box 2 reproduced exactly")


# ---- main ---------------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    print(f"===== {N} qubits: {NP - 1} possible non-identity strings, {N_CIRCUITS} circuits =====")
    self_tests()

    circuits = [random_circuit() for _ in range(N_CIRCUITS)]
    n_test = N_CIRCUITS // 5
    is_test_c = np.zeros(N_CIRCUITS, dtype=bool)
    is_test_c[rng.permutation(N_CIRCUITS)[:n_test]] = True

    X = {k: [] for k in "ABC"}
    y, meta, row_test = [], [], []
    max_sum_err, n_strings_seen = 0.0, []
    peak = np.zeros(N_CIRCUITS, dtype=int)
    for cid, circ in enumerate(circuits):
        E = forward_expvals(circ)
        exact = E[circ["L"]][G_Z[circ["obs"]]]
        c = np.zeros(NP)
        c[G_Z[circ["obs"]]] = 1.0
        for l in range(circ["L"] - 1, -1, -1):
            c = heis_layer(c, circ, l)
            k = l                                           # layers not yet processed
            contrib = c * E[k]
            max_sum_err = max(max_sum_err, abs(contrib.sum() - exact))       # SUM-CHECK
            if k == 0:
                continue
            nz = np.flatnonzero(np.abs(c) > 1e-12)
            n_strings_seen.append(len(nz))
            peak[cid] = max(peak[cid], len(nz))
            pick = nz if len(nz) <= ROWS_PER_PAUSE else rng.choice(nz, ROWS_PER_PAUSE, replace=False)
            for kind in "ABC":
                X[kind].append(feats(kind, pick, c[pick], k, circ, E[k]))
            y.append(np.log10(np.maximum(np.abs(contrib[pick]), FLOOR)))
            row_test.append(np.full(len(pick), is_test_c[cid]))
            meta.append(pd.DataFrame(dict(circuit_id=cid, n_layers=circ["L"], layers_remaining=k,
                                          angle_scale=circ["scale"], tilted=circ["tilted"],
                                          pauli_string=[to_text(i) for i in pick], coeff=c[pick],
                                          contribution=contrib[pick], test=is_test_c[cid])))
    X = {k: np.concatenate(v) for k, v in X.items()}
    y, row_test = np.concatenate(y), np.concatenate(row_test)
    meta = pd.concat(meta, ignore_index=True)
    meta.to_csv(f"dataset_{N}qubit.csv", index=False)
    print(f"\nSUM-CHECK: max |sum of contributions - exact answer| over every layer of every circuit = {max_sum_err:.1e}")
    print(f"strings alive per layer: median {int(np.median(n_strings_seen))}, max {max(n_strings_seen)} (of {NP-1})")
    print(f"labelled rows: {len(y)} (train {np.sum(~row_test)}, test {np.sum(row_test)});"
          f" fraction with ~zero contribution: {np.mean(y <= np.log10(FLOOR) + 1e-9):.2f}")

    # ---- train: predict log10|contribution| ----
    models = {}
    print("\nPER-STRING: rank agreement (Spearman) with the true |contribution| on test circuits")
    yt = y[row_test]
    rows = [("|coefficient| (standard rule)", spearmanr(X["A"][row_test][:, 0], yt)[0])]
    for kind, desc in [("A", "model A: string + coefficient only"),
                       ("B", "model B: + angles of remaining layers"),
                       ("C", "model C: + each qubit's Bloch vector")]:
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=0)
        m.fit(X[kind][~row_test], y[~row_test])
        models[kind] = m
        rows.append((desc, spearmanr(m.predict(X[kind][row_test]), yt)[0]))
    per_string = pd.DataFrame(rows, columns=["score used to rank strings", "spearman"])
    print(per_string.round(3).to_string(index=False))
    per_string.to_csv(f"results_per_string_{N}qubit.csv", index=False)

    # ---- end-to-end: keep the top-K strings after each layer ----
    def run(circ, E, rule, K):
        c = np.zeros(NP)
        c[G_Z[circ["obs"]]] = 1.0
        for l in range(circ["L"] - 1, -1, -1):
            c = heis_layer(c, circ, l)
            k = l
            if k == 0:
                break
            nz = np.flatnonzero(np.abs(c) > 1e-12)
            if len(nz) <= K:
                continue
            if rule == "coeff":
                s = np.abs(c[nz])
            elif rule == "weight":
                s = -WEIGHT[nz] + 0.5 * np.abs(c[nz])
            elif rule == "meanfield":
                s = meanfield_score(nz, c[nz], E[k])
            elif rule == "oracle":
                s = np.abs(c[nz] * E[k][nz])
            else:
                s = models[rule].predict(feats(rule, nz, c[nz], k, circ, E[k]))
            drop = nz[np.argsort(s)[: len(nz) - K]]
            c[drop] = 0.0
        return c[IZ_ONLY].sum()

    rules = [("coeff", "largest |coefficient| (Top-K)"), ("weight", "lowest weight first"),
             ("A", "model A: string + coefficient only"), ("B", "model B: + angles of remaining layers"),
             ("C", "model C: + each qubit's Bloch vector"),
             ("meanfield", "no-ML formula: |coeff| x product of Bloch components"),
             ("oracle", "true |contribution| (needs the exact answer)")]
    test_ids = np.flatnonzero(is_test_c)
    # only circuits where truncation actually bites at the largest budget
    errs = {(r, K): [] for r, _ in rules for K in BUDGETS}
    used = 0
    used_ids = []
    # test the hardest circuits first so the 'hard' subset is well populated
    test_ids = test_ids[np.argsort(-peak[test_ids], kind="stable")]
    hard_ids = test_ids[peak[test_ids] >= NP // 4][: N_E2E // 2]
    rest = np.array([i for i in np.flatnonzero(is_test_c) if i not in set(hard_ids.tolist())])
    test_ids = np.concatenate([hard_ids, rng.permutation(rest)]).astype(int)
    for cid in test_ids:
        if used >= N_E2E:
            break
        circ = circuits[cid]
        E = forward_expvals(circ)
        exact = E[circ["L"]][G_Z[circ["obs"]]]
        used += 1
        used_ids.append(cid)
        for r, _ in rules:
            for K in BUDGETS:
                errs[(r, K)].append(abs(run(circ, E, r, K) - exact))
    e2e = pd.DataFrame([[desc] + [np.mean(errs[(r, K)]) for K in BUDGETS] for r, desc in rules],
                       columns=["rule for choosing which strings to keep"] + [f"K={K}" for K in BUDGETS])
    print(f"\nEND-TO-END: mean |error| in the final answer over {used} test circuits, keeping K strings per layer")
    print(e2e.round(4).to_string(index=False))
    e2e.to_csv(f"results_end_to_end_{N}qubit.csv", index=False)
    hard = peak[np.array(used_ids)] >= NP // 4
    if hard.sum() >= 5:
        e2h = pd.DataFrame([[desc] + [np.mean(np.array(errs[(r, K)])[hard]) for K in BUDGETS] for r, desc in rules],
                           columns=["rule for choosing which strings to keep"] + [f"K={K}" for K in BUDGETS])
        print(f"\nEND-TO-END, HARD CIRCUITS ONLY ({hard.sum()} circuits whose string count reaches >= {NP//4})")
        print(e2h.round(4).to_string(index=False))
        e2h.to_csv(f"results_end_to_end_hard_{N}qubit.csv", index=False)
    print(f"hard circuits among all test circuits: {np.mean(peak[np.flatnonzero(is_test_c)] >= NP//4):.2f}")
    print(f"\n(done in {time.time()-t0:.0f}s)")
