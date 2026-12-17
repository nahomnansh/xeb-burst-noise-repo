"""Burst-noise model (TLS jumps, cosmic-ray bursts) with a conserved error budget.

eps(gate) = eps0 everywhere, plus amplitude A on gates in layers [t_b, t_b+tau) that touch the
patch of qubits [patch_start, patch_start+patch_size). The burst occurs in a realization with
probability p_burst. eps0 = (1-f)*eps_bar and A is solved so that the EXPECTED NUMBER OF ERROR
EVENTS equals eps_bar * (number of gates) exactly, for every burst shape.

mode "per_shot":  every trajectory (shot) draws its own burst realization.
mode "per_batch": one realization is drawn and shared by all trajectories in the batch
                  (slow drift, e.g. a TLS that is 'on' for a whole acquisition window).
"""

from __future__ import annotations

from dataclasses import dataclass

import cirq
import numpy as np

from .trajectories import gate_list, trajectory_stats_from_rates


@dataclass(frozen=True)
class BurstNoise:
    eps_bar: float
    burst_fraction: float
    t_b: int
    tau: int
    patch_start: int
    patch_size: int
    p_burst: float = 1.0
    mode: str = "per_shot"
    error_type: str = "all"  # "all" | "Z" | "X" | "nonZ": which Paulis errors are drawn from


def gate_table(circuit: cirq.Circuit) -> tuple[int, int, list[tuple[tuple[int, ...], int]]]:
    """Return (n, depth, [(qubits, layer), ...]) in execution order.

    Layer is derived from the circuit's structure, not its moment index (Cirq may pack the next
    layer's single-qubit gates into earlier moments): each qubit gets one single-qubit gate per
    layer, and a CZ belongs to the layer of the single-qubit gates just before it.
    """
    n, ops = gate_list(circuit)
    count = [0] * n
    table = []
    for qs, U in ops:
        if len(qs) == 1:
            table.append((qs, count[qs[0]])); count[qs[0]] += 1
        else:
            if count[qs[0]] != count[qs[1]] or count[qs[0]] == 0:
                raise ValueError("circuit is not a layered brickwork circuit")
            table.append((qs, count[qs[0]] - 1))
    return n, max(count), table


def burst_parameters(noise: BurstNoise, circuit: cirq.Circuit) -> dict:
    """Validate the model against a circuit and solve eps0 and the burst amplitude A."""
    n, depth, table = gate_table(circuit)
    if noise.mode not in ("per_shot", "per_batch"):
        raise ValueError("mode must be 'per_shot' or 'per_batch'")
    if not (np.isfinite(noise.eps_bar) and 0.0 <= noise.eps_bar <= 1.0):
        raise ValueError("eps_bar must lie in [0, 1]")
    if not 0.0 <= noise.burst_fraction <= 1.0 or not 0.0 < noise.p_burst <= 1.0:
        raise ValueError("burst_fraction must lie in [0, 1] and p_burst in (0, 1]")
    if (noise.tau < 1 or noise.t_b < 0 or noise.t_b + noise.tau > depth
            or noise.patch_size < 1 or noise.patch_start < 0 or noise.patch_start + noise.patch_size > n):
        raise ValueError("burst window/patch must lie inside the circuit")
    patch = set(range(noise.patch_start, noise.patch_start + noise.patch_size))
    in_burst = np.array([noise.t_b <= layer < noise.t_b + noise.tau and bool(patch & set(qs))
                         for qs, layer in table])
    g_total, g_burst = len(table), int(in_burst.sum())
    eps0 = (1.0 - noise.burst_fraction) * noise.eps_bar
    if noise.burst_fraction > 0.0 and g_burst == 0:
        raise ValueError("burst touches no gates but burst_fraction > 0")
    amp = (noise.burst_fraction * noise.eps_bar * g_total / (noise.p_burst * g_burst)) if g_burst else 0.0
    if eps0 + amp > 1.0:
        raise ValueError(f"burst error probability {eps0 + amp:.3f} exceeds 1; shrink f/eps_bar or widen the burst")
    return {"eps0": eps0, "amp": amp, "in_burst": in_burst, "g_total": g_total, "g_burst": g_burst,
            "n": n, "depth": depth}


def expected_errors(noise: BurstNoise, circuit: cirq.Circuit) -> float:
    """Expected number of error events per shot; equals eps_bar * (number of gates)."""
    p = burst_parameters(noise, circuit)
    return float(p["eps0"] * p["g_total"] + noise.p_burst * p["amp"] * p["g_burst"])


def burst_batch_stats(circuit: cirq.Circuit, noise: BurstNoise, num_trajectories: int, seed: int,
                      return_probs: bool = False) -> dict:
    """Simulate one batch of shots under the burst model; also reports burst activity."""
    p = burst_parameters(noise, circuit)
    rng = np.random.default_rng(seed)
    if noise.mode == "per_shot":
        active = rng.random(num_trajectories) < noise.p_burst
    else:
        active = np.full(num_trajectories, rng.random() < noise.p_burst)
    rates = p["eps0"] + p["amp"] * np.outer(active, p["in_burst"])
    out = trajectory_stats_from_rates(circuit, rates, num_trajectories, rng, noise.error_type, return_probs)
    out.update({"fraction_active": float(active.mean()), "eps0": p["eps0"], "amp": p["amp"],
                "g_total": p["g_total"], "g_burst": p["g_burst"], "seed": seed})
    return out


def burst_ensemble(circuit: cirq.Circuit, noise: BurstNoise, num_batches: int,
                   num_trajectories: int, seed: int) -> dict:
    """Pool several batches. With >1 batch the SE comes from the spread of batch means, so it
    includes realization-to-realization variance (relevant for per_batch mode)."""
    batches = [burst_batch_stats(circuit, noise, num_trajectories, seed * 10_007 + b)
               for b in range(num_batches)]
    F = np.array([b["F"] for b in batches]); X = np.array([b["xeb"] for b in batches])
    se = (lambda a: float(a.std(ddof=1) / np.sqrt(a.size))) if num_batches > 1 else None
    f_mean, x_mean, d = float(F.mean()), float(X.mean()), X - F
    return {"F": f_mean, "xeb": x_mean,
            "F_se": se(F) if se else batches[0]["F_se"], "xeb_se": se(X) if se else batches[0]["xeb_se"],
            "gap_of_means": float(d.mean() / f_mean),
            "gap_of_means_se": (se(d) if se else batches[0]["gap_paired_se"]) / f_mean,
            "fraction_batches_active": float(np.mean([b["fraction_active"] > 0 for b in batches])),
            "batches": batches}


def tls_preset(eps_bar: float, qubit: int, t_b: int, depth: int, f: float = 0.5) -> BurstNoise:
    """A TLS defect: one qubit's error rate steps up at layer t_b and stays up until the end."""
    return BurstNoise(eps_bar, f, t_b, depth - t_b, qubit, 1, 1.0, "per_batch")


def cosmic_ray_preset(eps_bar: float, patch_start: int, patch_size: int, t_b: int, tau: int,
                      p_burst: float = 0.05, f: float = 0.5) -> BurstNoise:
    """A cosmic-ray-style event: a patch spikes for tau layers in a small fraction of shots."""
    return BurstNoise(eps_bar, f, t_b, tau, patch_start, patch_size, p_burst, "per_shot")
