"""Random circuit generation, simulation, XEB scoring, and result persistence."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Callable

import cirq
import numpy as np


def random_circuit(n: int, depth: int, seed: int) -> cirq.Circuit:
    """Build a seeded brickwork circuit with Haar-random SU(2) gates and CZ layers.

    Each layer applies an independently sampled Haar-random single-qubit gate to
    every line qubit, followed by CZ gates on alternating nearest-neighbor pairs.
    The random SU(2) gates are sampled from normalized four-dimensional Gaussian
    vectors, using only the explicitly supplied seed.
    """
    if n < 1 or depth < 1:
        raise ValueError("n and depth must be positive")
    rng = np.random.default_rng(seed)
    qubits = list(cirq.LineQubit.range(n))
    circuit = cirq.Circuit()
    for layer in range(depth):
        single_qubit_ops = []
        for qubit in qubits:
            a, b, c, d = rng.normal(size=4)
            norm = np.sqrt(a * a + b * b + c * c + d * d)
            a, b, c, d = a / norm, b / norm, c / norm, d / norm
            unitary = np.array([[a + 1j * b, c + 1j * d],
                                [-c + 1j * d, a - 1j * b]])
            single_qubit_ops.append(cirq.MatrixGate(unitary).on(qubit))
        circuit.append(single_qubit_ops)
        pair_ops = [cirq.CZ(qubits[i], qubits[i + 1])
                    for i in range(layer % 2, n - 1, 2)]
        if pair_ops:
            circuit.append(pair_ops)
    return circuit


def ideal_probs(circuit: cirq.Circuit) -> np.ndarray:
    """Return the exact computational-basis output probabilities of a unitary circuit."""
    qubits = cirq.QubitOrder.DEFAULT.order_for(circuit.all_qubits())
    if not qubits:
        raise ValueError("circuit must contain at least one qubit")
    if (any(cirq.is_measurement(op) for op in circuit.all_operations())
            or not cirq.has_unitary(circuit)):
        raise ValueError("circuit must contain only unitary operations")
    state = cirq.Simulator(dtype=np.complex128).simulate(
        circuit, qubit_order=qubits
    ).final_state_vector
    return np.abs(state) ** 2


def noisy_density_matrix(circuit: cirq.Circuit, eps: float) -> np.ndarray:
    """Simulate stationary depolarizing noise after each gate as an exact density matrix.

    Cirq applies each depolarizing channel locally on the gate's one or two
    qubits, so this stores the full density matrix but never constructs global
    ``2**n``-dimensional Kraus operators. Circuits over 10 qubits are rejected.
    ``eps`` is Cirq's depolarizing probability for every gate, independent of
    gate arity.
    """
    if not np.isfinite(eps) or not 0.0 <= eps <= 1.0:
        raise ValueError("eps must be finite and lie in [0, 1]")
    qubits = cirq.QubitOrder.DEFAULT.order_for(circuit.all_qubits())
    if not qubits:
        raise ValueError("circuit must contain at least one qubit")
    if len(qubits) > 10:
        raise ValueError("exact density-matrix simulation is limited to 10 qubits")
    if (any(cirq.is_measurement(op) for op in circuit.all_operations())
            or not cirq.has_unitary(circuit)):
        raise ValueError("circuit must contain only unitary gates")

    dimension = 1 << len(qubits)
    qubit_count = len(qubits)
    density_matrix = np.zeros((dimension, dimension), dtype=np.complex128)
    density_matrix[0, 0] = 1.0
    qubit_indices = {qubit: index for index, qubit in enumerate(qubits)}
    basis_indices = np.arange(dimension)
    local_group_cache: dict[tuple[int, ...], list[np.ndarray]] = {}
    for moment in circuit:
        for operation in moment.operations:
            acted = [qubit_indices[qubit] for qubit in operation.qubits]
            local_qubit_count = len(acted)
            if local_qubit_count not in (1, 2):
                raise ValueError("every gate must act on one or two qubits")
            local_dimension = 1 << local_qubit_count
            unitary = cirq.unitary(operation)
            if local_qubit_count == 1:
                qubit_index = acted[0]
                outer_dimension = 1 << qubit_index
                inner_dimension = 1 << (qubit_count - qubit_index - 1)
                row_view = density_matrix.reshape(
                    outer_dimension, 2, inner_dimension, dimension
                )
                rows_zero = row_view[:, 0, :, :].copy()
                rows_one = row_view[:, 1, :, :].copy()
                row_view[:, 0, :, :] = unitary[0, 0] * rows_zero + unitary[0, 1] * rows_one
                row_view[:, 1, :, :] = unitary[1, 0] * rows_zero + unitary[1, 1] * rows_one
                column_view = density_matrix.reshape(
                    dimension, outer_dimension, 2, inner_dimension
                )
                columns_zero = column_view[:, :, 0, :].copy()
                columns_one = column_view[:, :, 1, :].copy()
                column_view[:, :, 0, :] = unitary[0, 0].conjugate() * columns_zero + unitary[0, 1].conjugate() * columns_one
                column_view[:, :, 1, :] = unitary[1, 0].conjugate() * columns_zero + unitary[1, 1].conjugate() * columns_one
            elif np.allclose(unitary, np.diag(np.diag(unitary))):
                local_pattern = (((basis_indices >> (qubit_count - 1 - acted[0])) & 1) << 1)
                local_pattern |= (basis_indices >> (qubit_count - 1 - acted[1])) & 1
                phase = np.diag(unitary)[local_pattern]
                density_matrix *= phase[:, np.newaxis]
                density_matrix *= phase.conj()[np.newaxis, :]
            else:
                remaining = [index for index in range(qubit_count) if index not in acted]
                axes = acted + [qubit_count + index for index in acted]
                axes += remaining + [qubit_count + index for index in remaining]
                inverse_axes = np.argsort(axes)
                tensor_shape = (2,) * (2 * qubit_count)
                local_density = np.ascontiguousarray(
                    density_matrix.reshape(tensor_shape).transpose(axes)
                ).reshape(local_dimension, local_dimension, -1)
                local_density = np.einsum(
                    "ia,abr,jb->ijr", unitary, local_density, unitary.conj(), optimize=True
                )
                restored = local_density.reshape(tensor_shape).transpose(inverse_axes)
                density_matrix = np.ascontiguousarray(restored).reshape(dimension, dimension)

            # Cirq's depolarizing probability eps is a mixture over non-identity
            # Paulis; expressed locally this shrinks traceless components by lambda.
            lambda_ = 1.0 - (local_dimension ** 2 / (local_dimension ** 2 - 1.0)) * eps
            remaining = [index for index in range(qubit_count) if index not in acted]
            rest_dimension = 1 << len(remaining)
            if local_qubit_count == 1:
                channel_view = density_matrix.reshape(
                    outer_dimension, 2, inner_dimension,
                    outer_dimension, 2, inner_dimension,
                )
                reduced_rest = (
                    channel_view[:, 0, :, :, 0, :].copy()
                    + channel_view[:, 1, :, :, 1, :].copy()
                )
                identity_weight = (1.0 - lambda_) / 2
                for local_index in range(2):
                    diagonal_block = channel_view[:, local_index, :, :, local_index, :]
                    diagonal_block *= lambda_
                    diagonal_block += identity_weight * reduced_rest
                channel_view[:, 0, :, :, 1, :] *= lambda_
                channel_view[:, 1, :, :, 0, :] *= lambda_
                continue

            cache_key = tuple(acted)
            if cache_key not in local_group_cache:
                rest_basis = np.arange(rest_dimension)
                local_groups = []
                for local_pattern in range(local_dimension):
                    group = np.zeros(rest_dimension, dtype=np.intp)
                    for local_position, qubit_index in enumerate(acted):
                        bit = (local_pattern >> (local_qubit_count - 1 - local_position)) & 1
                        group |= bit << (qubit_count - 1 - qubit_index)
                    for rest_position, qubit_index in enumerate(remaining):
                        bit = (rest_basis >> (len(remaining) - 1 - rest_position)) & 1
                        group |= bit << (qubit_count - 1 - qubit_index)
                    local_groups.append(group)
                local_group_cache[cache_key] = local_groups
            local_groups = local_group_cache[cache_key]
            reduced_rest = sum(
                (density_matrix[np.ix_(group, group)] for group in local_groups),
                start=np.zeros((rest_dimension, rest_dimension), dtype=np.complex128),
            )
            identity_weight = (1.0 - lambda_) / local_dimension
            for row_pattern, row_group in enumerate(local_groups):
                for column_pattern, column_group in enumerate(local_groups):
                    block = density_matrix[np.ix_(row_group, column_group)]
                    block *= lambda_
                    if row_pattern == column_pattern:
                        block += identity_weight * reduced_rest
                    density_matrix[np.ix_(row_group, column_group)] = block
    return density_matrix


def xeb_exact(p_ideal: np.ndarray, p_noisy: np.ndarray) -> float:
    """Compute exact normalized XEB for ideal and noisy output distributions.

    The distributions must be normalized, nonnegative vectors whose length is a
    power of two. The denominator is zero for a uniform ideal distribution, for
    which this normalized XEB definition is undefined.
    """
    ideal = np.asarray(p_ideal, dtype=float)
    noisy = np.asarray(p_noisy, dtype=float)
    if ideal.ndim != 1 or ideal.size == 0 or noisy.shape != ideal.shape:
        raise ValueError("probability inputs must be non-empty vectors of equal length")
    if ideal.size & (ideal.size - 1):
        raise ValueError("probability vector length must be a power of two")
    if (not np.all(np.isfinite(ideal)) or not np.all(np.isfinite(noisy))
            or np.any(ideal < 0) or np.any(noisy < 0)):
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.isclose(ideal.sum(), 1.0) or not np.isclose(noisy.sum(), 1.0):
        raise ValueError("probability vectors must sum to one")
    dimension = ideal.size
    denominator = dimension * np.sum(ideal * ideal) - 1.0
    if np.isclose(denominator, 0.0):
        raise ValueError("exact normalized XEB is undefined for uniform ideal probabilities")
    return float((dimension * np.sum(ideal * noisy) - 1.0) / denominator)


def true_fidelity(psi_ideal: np.ndarray, rho_or_trajectories: np.ndarray) -> float:
    """Compute ``<psi|rho|psi>`` or mean overlap fidelity over state trajectories.

    A square 2-D array is interpreted as a density matrix. A 1-D state vector or
    a 2-D array with rows of trajectories is interpreted as pure-state trajectory
    data. The ideal state and every trajectory must be normalized.
    """
    psi = np.asarray(psi_ideal, dtype=np.complex128)
    is_trajectory_sequence = isinstance(rho_or_trajectories, (list, tuple))
    states = np.asarray(rho_or_trajectories, dtype=np.complex128)
    if psi.ndim != 1 or psi.size == 0 or not np.all(np.isfinite(psi)):
        raise ValueError("psi_ideal must be a finite, non-empty state vector")
    if not np.isclose(np.vdot(psi, psi).real, 1.0):
        raise ValueError("psi_ideal must be normalized")
    dimension = psi.size
    if states.ndim == 2 and states.shape == (dimension, dimension) and not is_trajectory_sequence:
        if not np.all(np.isfinite(states)):
            raise ValueError("density matrix must be finite")
        if not np.allclose(states, states.conj().T) or not np.isclose(np.trace(states), 1.0):
            raise ValueError("density matrix must be Hermitian with trace one")
        return float(np.vdot(psi, states @ psi).real)
    if states.ndim == 1:
        trajectories = states[np.newaxis, :]
    elif states.ndim == 2:
        trajectories = states
    else:
        raise ValueError("trajectories must be a state vector or a 2-D array of state vectors")
    if trajectories.shape[0] == 0 or trajectories.shape[1] != dimension:
        raise ValueError("trajectories must contain state vectors matching psi_ideal")
    if not np.all(np.isfinite(trajectories)):
        raise ValueError("trajectories must be finite")
    norms = np.sum(np.abs(trajectories) ** 2, axis=1)
    if not np.allclose(norms, 1.0):
        raise ValueError("each trajectory must be normalized")
    overlaps = trajectories.conj() @ psi
    return float(np.mean(np.abs(overlaps) ** 2))


def run_fidelity_xeb_sweep(
    qubit_counts: tuple[int, ...] = (6, 8, 10),
    depths: tuple[int, ...] | None = None,
    eps_values: tuple[float, ...] = (0.001, 0.01, 0.02),
    circuits_per_setting: int = 20,
    seed: int = 20261208,
    output_dir: str | Path = "results",
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run an exact noisy XEB sweep and save grouped CSV, plot, and metadata.

    Each ``(n, depth, eps)`` setting uses the requested number of independently
    seeded random circuits. Means and sample standard deviations are calculated
    for true fidelity and exact XEB. The returned relative-error values report
    ``max(abs(XEB - F) / F)`` across all circuit sizes and depths per ``eps``.
    """
    if not qubit_counts or any(n < 1 or n > 10 for n in qubit_counts):
        raise ValueError("qubit_counts must contain values from 1 through 10")
    if depths is not None and (not depths or any(depth < 1 for depth in depths)):
        raise ValueError("depths must contain positive values")
    if not eps_values or any(not np.isfinite(eps) or not 0.0 <= eps <= 1.0 for eps in eps_values):
        raise ValueError("eps_values must lie in [0, 1]")
    if circuits_per_setting < 1:
        raise ValueError("circuits_per_setting must be positive")

    def depths_for(n: int) -> tuple[int, ...]:
        # Default depth 3n: Porter-Thomas check shows 2^n*sum(p^2) ~ 2 only at depth >~ 2-3n.
        return depths if depths is not None else (3 * n,)

    total = sum(len(depths_for(n)) for n in qubit_counts) * circuits_per_setting * len(eps_values)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    raw_path = output_path / "fidelity_xeb_raw.csv"
    sample_fields = ["n", "depth", "eps", "replicate", "seed", "true_fidelity", "xeb_exact"]
    samples_by_key: dict[tuple[int, int, float, int], dict[str, Any]] = {}
    if raw_path.exists():
        with raw_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                n_value, depth_value = int(row["n"]), int(row["depth"])
                eps_value, replicate_value = float(row["eps"]), int(row["replicate"])
                expected_seed = seed + n_value * 1_000_000 + depth_value * 10_000 + replicate_value
                if (n_value in qubit_counts and depth_value in depths_for(n_value) and eps_value in eps_values
                        and replicate_value < circuits_per_setting and int(row["seed"]) == expected_seed):
                    key = (n_value, depth_value, eps_value, replicate_value)
                    samples_by_key[key] = {
                        "n": n_value, "depth": depth_value, "eps": eps_value,
                        "replicate": replicate_value, "seed": expected_seed,
                        "true_fidelity": float(row["true_fidelity"]),
                        "xeb_exact": float(row["xeb_exact"]),
                    }
    if not raw_path.exists() or raw_path.stat().st_size == 0:
        with raw_path.open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=sample_fields).writeheader()

    def report_progress(item: dict[str, Any]) -> None:
        if progress_callback is not None:
            progress_callback(item)

    for n in qubit_counts:
        for depth in depths_for(n):
            for replicate in range(circuits_per_setting):
                circuit_seed = seed + n * 1_000_000 + depth * 10_000 + replicate
                missing_eps = [eps for eps in eps_values
                               if (n, depth, eps, replicate) not in samples_by_key]
                if not missing_eps:
                    for eps in eps_values:
                        report_progress({
                            "completed": len(samples_by_key),
                            "total": total,
                            "n": n, "depth": depth, "eps": eps,
                        })
                    continue
                circuit = random_circuit(n, depth, circuit_seed)
                qubits = cirq.QubitOrder.DEFAULT.order_for(circuit.all_qubits())
                psi_ideal = cirq.Simulator(dtype=np.complex128).simulate(
                    circuit, qubit_order=qubits
                ).final_state_vector
                p_ideal = np.abs(psi_ideal) ** 2
                for eps in eps_values:
                    key = (n, depth, eps, replicate)
                    if key in samples_by_key:
                        report_progress({
                            "completed": len(samples_by_key),
                            "total": total,
                            "n": n, "depth": depth, "eps": eps,
                        })
                        continue
                    rho_noisy = noisy_density_matrix(circuit, eps)
                    p_noisy = np.real(np.diag(rho_noisy))
                    fidelity = true_fidelity(psi_ideal, rho_noisy)
                    xeb = xeb_exact(p_ideal, p_noisy)
                    sample = {
                        "n": n,
                        "depth": depth,
                        "eps": eps,
                        "replicate": replicate,
                        "seed": circuit_seed,
                        "true_fidelity": fidelity,
                        "xeb_exact": xeb,
                    }
                    samples_by_key[key] = sample
                    with raw_path.open("a", newline="", encoding="utf-8") as stream:
                        csv.DictWriter(stream, fieldnames=sample_fields).writerow(sample)
                    report_progress({
                            "completed": len(samples_by_key),
                            "total": total,
                            "n": n,
                            "depth": depth,
                            "eps": eps,
                        })

    samples = list(samples_by_key.values())

    summary: list[dict[str, Any]] = []
    for n in qubit_counts:
        for depth in depths_for(n):
            for eps in eps_values:
                group = [row for row in samples
                         if row["n"] == n and row["depth"] == depth and row["eps"] == eps]
                fidelities = np.array([row["true_fidelity"] for row in group])
                xeb_values = np.array([row["xeb_exact"] for row in group])
                relative_errors = np.abs(xeb_values - fidelities) / fidelities
                diffs = xeb_values - fidelities  # paired: same circuit
                diff_se = float(diffs.std(ddof=1) / np.sqrt(len(group))) if len(group) > 1 else 0.0
                summary.append({
                    "n": n,
                    "depth": depth,
                    "eps": eps,
                    "circuits": len(group),
                    "true_fidelity_mean": float(fidelities.mean()),
                    "true_fidelity_std": float(fidelities.std(ddof=1)) if len(group) > 1 else 0.0,
                    "xeb_mean": float(xeb_values.mean()),
                    "xeb_std": float(xeb_values.std(ddof=1)) if len(group) > 1 else 0.0,
                    "gap_of_means": float(diffs.mean() / fidelities.mean()),
                    "gap_of_means_se": diff_se / float(fidelities.mean()),
                    "max_relative_error": float(relative_errors.max()),
                })

    max_relative_error_by_eps = {
        eps: max(row["max_relative_error"] for row in summary if row["eps"] == eps)
        for eps in eps_values
    }
    summary_path = output_path / "fidelity_xeb_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "n", "depth", "eps", "circuits", "true_fidelity_mean",
            "true_fidelity_std", "xeb_mean", "xeb_std", "gap_of_means", "gap_of_means_se",
            "max_relative_error",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 6))
    for eps in eps_values:
        points = [row for row in summary if row["eps"] == eps]
        axis.errorbar(
            [row["true_fidelity_mean"] for row in points],
            [row["xeb_mean"] for row in points],
            xerr=[row["true_fidelity_std"] for row in points],
            yerr=[row["xeb_std"] for row in points],
            marker="o", linestyle="none", capsize=3, label=f"eps={eps:g}",
        )
    axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1, label="XEB = F")
    axis.set_xlabel("True fidelity (mean ± std)")
    axis.set_ylabel("Exact XEB (mean ± std)")
    axis.set_title("Exact XEB versus true fidelity")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    plot_path = output_path / "fidelity_xeb.png"
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)

    metadata_path = output_path / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
    metadata.update({
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "sweep": {
            "qubit_counts": list(qubit_counts),
            "depths": {str(n): list(depths_for(n)) for n in qubit_counts},
            "eps_values": list(eps_values),
            "circuits_per_setting": circuits_per_setting,
            "seed": seed,
            "noise_model": "stationary Cirq depolarizing probability after every 1- or 2-qubit gate",
            "simulation": "exact local-channel density matrix, n <= 10",
            "summary_csv": summary_path.name,
            "raw_csv": raw_path.name,
            "plot": plot_path.name,
            "gap_of_means_by_eps": {
                str(eps): max(abs(row["gap_of_means"]) for row in summary if row["eps"] == eps)
                for eps in eps_values
            },
            "max_single_circuit_relative_error_by_eps": {
                str(eps): value for eps, value in max_relative_error_by_eps.items()
            },
        },
    })
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")

    return {
        "summary": summary,
        "max_relative_error_by_eps": max_relative_error_by_eps,
        "summary_path": summary_path,
        "raw_path": raw_path,
        "plot_path": plot_path,
        "metadata_path": metadata_path,
        "samples": samples,
    }


def _git_commit() -> str | None:
    """Return the current Git commit hash, or None when unavailable."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty() -> bool | None:
    """Return True if the working tree has uncommitted changes, None if Git is unavailable."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], check=True,
                             capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(out.strip())
