"""Independent Monte-Carlo Pauli-trajectory simulator (statevectors, no density matrices).

Noise model identical to the density-matrix code: after every 1- or 2-qubit gate, with
probability eps apply a uniformly random NON-identity Pauli on the gate's qubits.
eps may be a scalar, or a (num_trajectories, num_gates) array for time/trajectory-dependent noise.
"""

from __future__ import annotations

import cirq
import numpy as np

_PAULIS = np.array([
    [[1, 0], [0, 1]],
    [[0, 1], [1, 0]],
    [[0, -1j], [1j, 0]],
    [[1, 0], [0, -1]],
], dtype=np.complex128)


def gate_list(circuit: cirq.Circuit) -> tuple[int, list[tuple[tuple[int, ...], np.ndarray]]]:
    """Return (n, [(qubit indices, unitary), ...]) in execution order (moment order)."""
    qubits = sorted(circuit.all_qubits())
    index = {q: i for i, q in enumerate(qubits)}
    ops = [(tuple(index[q] for q in op.qubits), cirq.unitary(op))
           for m in circuit for op in m.operations]
    return len(qubits), ops


def _apply(states: np.ndarray, U: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
    """Apply a 1- or 2-qubit unitary to a batch of states shaped (T, 2, ..., 2)."""
    m = len(qubits)
    U = U.reshape((2,) * (2 * m))
    axes = [q + 1 for q in qubits]
    out = np.tensordot(U, states, axes=(list(range(m, 2 * m)), axes))
    return np.moveaxis(out, list(range(m)), axes)


# Allowed Pauli codes per gate size. Code = index into _PAULIS (1q) or 4*a+b (2q); 0 is identity.
# Z-type = diagonal Paulis (commute with computational-basis measurement); nonZ = everything else.
_ERROR_TYPES = {
    "all": None,
    "Z": {1: [3], 2: [3, 12, 15]},
    "X": {1: [1], 2: [1, 4, 5]},
    "nonZ": {1: [1, 2], 2: [c for c in range(1, 16) if c not in (3, 12, 15)]},
}


def trajectory_stats_from_rates(circuit: cirq.Circuit, rates, num_trajectories: int,
                                rng: np.random.Generator, error_type: str = "all",
                                return_probs: bool = False) -> dict:
    """Run trajectories with per-trajectory, per-gate error probabilities ``rates``.

    ``rates``: scalar, or array of shape (num_trajectories, num_gates). Returns means and
    standard errors of F = |<psi|phi_t>|^2, of the per-trajectory XEB contribution
    (N*sum(p_ideal*|phi_t|^2) - 1)/(N*sum(p_ideal^2) - 1), of their paired difference, and the
    mean number of injected error events per trajectory.
    """
    if error_type not in _ERROR_TYPES:
        raise ValueError(f"error_type must be one of {sorted(_ERROR_TYPES)}")
    allowed = _ERROR_TYPES[error_type]
    n, ops = gate_list(circuit)
    T = num_trajectories
    if T < 2:
        raise ValueError("need at least 2 trajectories")
    rates = np.broadcast_to(np.asarray(rates, dtype=float), (T, len(ops)))
    if not np.all(np.isfinite(rates)) or rates.min() < 0.0 or rates.max() > 1.0:
        raise ValueError("error probabilities must lie in [0, 1]")

    def evolve(count: int, noisy: bool):
        s = np.zeros((count,) + (2,) * n, dtype=np.complex128)
        s[(slice(None),) + (0,) * n] = 1.0
        n_err = np.zeros(count)
        for g, (qs, U) in enumerate(ops):
            s = _apply(s, U, qs)
            if not noisy or rates[:, g].max() == 0.0:
                continue
            hit = np.flatnonzero(rng.random(count) < rates[:, g])
            if hit.size == 0:
                continue
            n_err[hit] += 1
            if allowed is None:
                k = rng.integers(1, 4 ** len(qs), size=hit.size)  # uniform over non-identity Paulis
            else:
                k = rng.choice(allowed[len(qs)], size=hit.size)
            for code in np.unique(k):
                rows = hit[k == code]
                P = _PAULIS[code] if len(qs) == 1 else np.kron(_PAULIS[code // 4], _PAULIS[code % 4])
                s[rows] = _apply(s[rows], P, qs)
        return s.reshape(count, -1), n_err

    psi = evolve(1, False)[0][0]
    p_ideal = np.abs(psi) ** 2
    N = psi.size
    traj, n_err = evolve(T, True)
    fid = np.abs(traj.conj() @ psi) ** 2
    probs = np.abs(traj) ** 2
    denom = N * np.sum(p_ideal ** 2) - 1.0
    xeb_t = (N * (probs @ p_ideal) - 1.0) / denom
    se = lambda a: float(a.std(ddof=1) / np.sqrt(a.size))
    return {"F": float(fid.mean()), "F_se": se(fid), "xeb": float(xeb_t.mean()), "xeb_se": se(xeb_t),
            "gap_paired": float((xeb_t - fid).mean()), "gap_paired_se": se(xeb_t - fid),
            "mean_errors": float(n_err.mean()), "mean_errors_se": se(n_err),
            "num_trajectories": T, **({"p_noisy": probs.mean(axis=0)} if return_probs else {})}


def pauli_trajectory_stats(circuit: cirq.Circuit, eps: float, num_trajectories: int, seed: int) -> dict:
    """Stationary depolarizing noise with probability ``eps`` after every gate."""
    if not 0.0 <= eps <= 1.0 or num_trajectories < 2:
        raise ValueError("need 0 <= eps <= 1 and at least 2 trajectories")
    out = trajectory_stats_from_rates(circuit, eps, num_trajectories, np.random.default_rng(seed))
    out["seed"] = seed
    return out
