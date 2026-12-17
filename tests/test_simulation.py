"""Unit tests for every project function."""

import json
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cirq
import numpy as np

from xeb_sim.simulation import (
    _git_commit,
    _git_dirty,
    ideal_probs,
    noisy_density_matrix,
    random_circuit,
    run_fidelity_xeb_sweep,
    true_fidelity,
    xeb_exact,
)
from xeb_sim import cli
from xeb_sim.trajectories import pauli_trajectory_stats


class SimulationTests(unittest.TestCase):
    def test_random_circuit_is_seeded_brickwork_and_validates(self):
        first = random_circuit(4, 3, 21)
        repeat = random_circuit(4, 3, 21)
        self.assertEqual(first, repeat)
        self.assertEqual(len(first.all_qubits()), 4)
        cz_pairs = [tuple(sorted(op.qubits)) for op in first.all_operations()
                    if op.gate == cirq.CZ]
        self.assertIn((cirq.LineQubit(0), cirq.LineQubit(1)), cz_pairs)
        self.assertIn((cirq.LineQubit(1), cirq.LineQubit(2)), cz_pairs)
        with self.assertRaises(ValueError):
            random_circuit(0, 1, 1)

    def test_ideal_probs_exact_distribution_and_validation(self):
        circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
        np.testing.assert_allclose(ideal_probs(circuit), [0.5, 0.5])
        with self.assertRaises(ValueError):
            ideal_probs(cirq.Circuit())
        with self.assertRaises(ValueError):
            ideal_probs(cirq.Circuit(cirq.measure(cirq.LineQubit(0))))

    def test_noisy_density_matrix_applies_local_noise_and_validates(self):
        qubit = cirq.LineQubit(0)
        circuit = cirq.Circuit(cirq.X(qubit))
        noiseless = noisy_density_matrix(circuit, 0.0)
        np.testing.assert_allclose(noiseless, [[0.0, 0.0], [0.0, 1.0]])
        eps_one_result = noisy_density_matrix(circuit, 1.0)
        np.testing.assert_allclose(eps_one_result, np.diag([2 / 3, 1 / 3]))
        self.assertAlmostEqual(np.trace(eps_one_result), 1.0)
        q0, q1 = cirq.LineQubit.range(2)
        two_qubit_circuit = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1))
        reference_circuit = cirq.Circuit()
        for moment in two_qubit_circuit:
            for operation in moment.operations:
                reference_circuit.append(operation, strategy=cirq.InsertStrategy.NEW)
                reference_circuit.append(
                    cirq.depolarize(0.03, n_qubits=len(operation.qubits)).on(*operation.qubits),
                    strategy=cirq.InsertStrategy.NEW,
                )
        reference = cirq.DensityMatrixSimulator(dtype=np.complex128).simulate(
            reference_circuit, qubit_order=[q0, q1]
        ).final_density_matrix
        np.testing.assert_allclose(
            noisy_density_matrix(two_qubit_circuit, 0.03), reference, atol=1e-14
        )
        with self.assertRaises(ValueError):
            noisy_density_matrix(circuit, -0.01)
        with self.assertRaises(ValueError):
            noisy_density_matrix(cirq.Circuit(), 0.01)
        with self.assertRaises(ValueError):
            noisy_density_matrix(cirq.Circuit(cirq.I.on_each(*cirq.LineQubit.range(11))), 0.01)

    def test_xeb_exact_identity_and_uniform_baseline(self):
        p_ideal = ideal_probs(random_circuit(3, 3, 13))
        p_uniform = np.full(p_ideal.size, 1.0 / p_ideal.size)
        self.assertAlmostEqual(xeb_exact(p_ideal, p_ideal), 1.0)
        self.assertAlmostEqual(xeb_exact(p_ideal, p_uniform), 0.0)
        with self.assertRaises(ValueError):
            xeb_exact(p_uniform, p_uniform)

    def test_true_fidelity_density_matrix_and_trajectories(self):
        psi = np.array([1.0, 0.0], dtype=np.complex128)
        plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
        rho = np.outer(plus, plus.conj())
        self.assertAlmostEqual(true_fidelity(psi, rho), 0.5)
        trajectories = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        self.assertAlmostEqual(true_fidelity(psi, trajectories), 0.5)
        with self.assertRaises(ValueError):
            true_fidelity(psi, np.array([2.0, 0.0]))

    def test_run_fidelity_xeb_sweep_saves_summary_plot_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = []
            result = run_fidelity_xeb_sweep(
                qubit_counts=(2,), depths=(1,), eps_values=(0.01,),
                circuits_per_setting=2, seed=17, output_dir=tmp,
                progress_callback=progress.append,
            )
            self.assertTrue(Path(result["summary_path"]).exists())
            self.assertTrue(Path(result["plot_path"]).exists())
            self.assertTrue(Path(result["raw_path"]).exists())
            metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["sweep"]["circuits_per_setting"], 2)
            self.assertEqual(len(result["samples"]), 2)
            self.assertEqual(len(progress), 2)
            self.assertAlmostEqual(result["summary"][0]["circuits"], 2)
            resumed = run_fidelity_xeb_sweep(
                qubit_counts=(2,), depths=(1,), eps_values=(0.01,),
                circuits_per_setting=2, seed=17, output_dir=tmp,
            )
            self.assertEqual(resumed["samples"], result["samples"])

    def test_git_commit_returns_hash_or_none(self):
        commit = _git_commit()
        self.assertTrue(commit is None or isinstance(commit, str))

    def test_git_dirty_is_computed_not_hardcoded(self):
        with mock.patch("xeb_sim.simulation.subprocess.run",
                        return_value=SimpleNamespace(stdout=" M file.py\n")):
            self.assertIs(_git_dirty(), True)
        with mock.patch("xeb_sim.simulation.subprocess.run",
                        return_value=SimpleNamespace(stdout="")):
            self.assertIs(_git_dirty(), False)
        with mock.patch("xeb_sim.simulation.subprocess.run", side_effect=OSError):
            self.assertIsNone(_git_dirty())

    def test_default_depth_is_3n_and_eps_range_is_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = run_fidelity_xeb_sweep(qubit_counts=(2, 3), eps_values=(0.05,),
                                       circuits_per_setting=2, seed=3, output_dir=tmp)
            self.assertEqual({(x["n"], x["depth"]) for x in r["samples"]}, {(2, 6), (3, 9)})
            meta = json.loads(Path(r["metadata_path"]).read_text(encoding="utf-8"))
            self.assertEqual(meta["sweep"]["depths"], {"2": [6], "3": [9]})
            self.assertIn(meta["git_dirty"], (True, False, None))
        with self.assertRaises(ValueError):
            run_fidelity_xeb_sweep(eps_values=(1.5,))

    def test_no_noise_gives_zero_gap_and_gap_fields_match_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            r0 = run_fidelity_xeb_sweep((3,), (6,), (0.0,), 3, 5, tmp)
            row = r0["summary"][0]
            self.assertAlmostEqual(row["gap_of_means"], 0.0, places=10)
            self.assertAlmostEqual(row["true_fidelity_mean"], 1.0, places=10)
        with tempfile.TemporaryDirectory() as tmp:
            r = run_fidelity_xeb_sweep((3,), (6,), (0.02,), 4, 5, tmp)
            F = np.array([x["true_fidelity"] for x in r["samples"]])
            X = np.array([x["xeb_exact"] for x in r["samples"]])
            row = r["summary"][0]
            self.assertAlmostEqual(row["gap_of_means"], (X - F).mean() / F.mean(), places=12)
            self.assertAlmostEqual(row["gap_of_means_se"],
                                   (X - F).std(ddof=1) / 2 / F.mean(), places=12)

    def test_cli_main_prints_test_status_before_result(self):
        fake = {"summary": [{"n": 2, "depth": 6, "eps": 0.01, "true_fidelity_mean": 0.9,
                             "xeb_mean": 0.91, "gap_of_means": 0.01, "gap_of_means_se": 0.001}],
                "summary_path": Path("s.csv"), "metadata_path": Path("m.json")}
        with mock.patch.object(sys, "argv", ["xeb-sim", "-n", "2"]), \
             mock.patch.object(cli.unittest.defaultTestLoader, "discover", return_value=object()), \
             mock.patch.object(cli.unittest, "TextTestRunner") as runner, \
             mock.patch.object(cli, "run_fidelity_xeb_sweep", return_value=fake), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            runner.return_value.run.return_value = SimpleNamespace(wasSuccessful=lambda: True)
            cli.main()
        printed = output.getvalue()
        self.assertLess(printed.index("TEST STATUS: PASS"), printed.index("gap="))

    def test_trajectories_noiseless_is_exact_and_seeded(self):
        c = random_circuit(3, 6, 4)
        r = pauli_trajectory_stats(c, 0.0, 5, 1)
        self.assertAlmostEqual(r["F"], 1.0, places=12)
        self.assertAlmostEqual(r["xeb"], 1.0, places=12)
        a = pauli_trajectory_stats(c, 0.05, 200, 9)
        self.assertEqual(a, pauli_trajectory_stats(c, 0.05, 200, 9))
        with self.assertRaises(ValueError):
            pauli_trajectory_stats(c, 1.5, 10, 1)

    def test_trajectories_agree_with_density_matrix(self):
        c = random_circuit(3, 9, 6)
        rho = noisy_density_matrix(c, 0.03)
        psi = cirq.Simulator(dtype=np.complex128).simulate(c).final_state_vector
        p = ideal_probs(c)
        r = pauli_trajectory_stats(c, 0.03, 20000, 2)
        self.assertLess(abs(r["F"] - true_fidelity(psi, rho)), 4 * r["F_se"])
        self.assertLess(abs(r["xeb"] - xeb_exact(p, np.real(np.diag(rho)))), 4 * r["xeb_se"])


if __name__ == "__main__":
    unittest.main()
