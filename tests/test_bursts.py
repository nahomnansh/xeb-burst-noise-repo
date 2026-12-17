"""Tests for the burst-noise model and generalized trajectory engine."""
import unittest

import cirq
import numpy as np

from xeb_sim.bursts import (BurstNoise, burst_batch_stats, burst_ensemble, burst_parameters,
                            cosmic_ray_preset, expected_errors, gate_table, tls_preset)
from xeb_sim.simulation import ideal_probs, random_circuit, xeb_exact
from xeb_sim.shots import sample_counts, sampled_xeb
from xeb_sim.trajectories import pauli_trajectory_stats, trajectory_stats_from_rates


class BurstTests(unittest.TestCase):
    def test_gate_table_layers_match_construction(self):
        for n in (4, 5):
            c = random_circuit(n, 7, 2)
            nn, depth, table = gate_table(c)
            self.assertEqual((nn, depth), (n, 7))
            for layer in range(7):
                self.assertEqual(sum(1 for qs, l in table if l == layer and len(qs) == 1), n)
                pairs = sorted(qs for qs, l in table if l == layer and len(qs) == 2)
                self.assertEqual(pairs, [(i, i + 1) for i in range(layer % 2, n - 1, 2)])

    def test_expected_error_budget_is_conserved_for_every_shape(self):
        c = random_circuit(6, 12, 1)
        checked = 0
        for f in (0.0, 0.25, 0.5, 1.0):
            for t_b, tau in ((0, 1), (5, 3), (11, 1), (0, 12)):
                for start, k in ((0, 1), (2, 2), (0, 6)):
                    for p in (1.0, 0.1):
                        noise = BurstNoise(0.004, f, t_b, tau, start, k, p)
                        try:
                            g = burst_parameters(noise, c)["g_total"]
                        except ValueError:  # burst probability would exceed 1: correctly rejected
                            continue
                        self.assertAlmostEqual(expected_errors(noise, c), 0.004 * g, places=12)
                        checked += 1
        self.assertGreater(checked, 60)

    def test_zero_fraction_is_stationary(self):
        p = burst_parameters(BurstNoise(0.01, 0.0, 3, 2, 1, 2), random_circuit(5, 8, 0))
        self.assertEqual((p["eps0"], p["amp"]), (0.01, 0.0))

    def test_validation(self):
        c = random_circuit(4, 6, 0)
        bad = [BurstNoise(0.01, 0.5, 5, 3, 0, 1), BurstNoise(0.01, 0.5, 0, 1, 3, 2),
               BurstNoise(0.01, 1.5, 0, 1, 0, 1), BurstNoise(0.01, 0.5, 0, 1, 0, 1, 0.0),
               BurstNoise(0.01, 0.5, 0, 1, 0, 1, 1.0, "bogus"), BurstNoise(0.4, 1.0, 0, 1, 0, 1),
               BurstNoise(-0.1, 0.5, 0, 1, 0, 1)]
        for noise in bad:
            with self.assertRaises(ValueError):
                burst_parameters(noise, c)
        with self.assertRaises(ValueError):
            trajectory_stats_from_rates(c, 1.5, 10, np.random.default_rng(0))

    def test_empirical_error_count_matches_budget(self):
        c = random_circuit(5, 10, 3)
        for noise in (BurstNoise(0.01, 0.6, 4, 2, 1, 2, 1.0), BurstNoise(0.01, 0.6, 4, 2, 1, 2, 0.2)):
            r = burst_batch_stats(c, noise, 6000, 11)
            target = noise.eps_bar * r["g_total"]
            self.assertLess(abs(r["mean_errors"] - target), 4 * r["mean_errors_se"])

    def test_zero_fraction_matches_stationary_trajectories(self):
        c = random_circuit(3, 9, 5)
        a = burst_batch_stats(c, BurstNoise(0.02, 0.0, 2, 2, 0, 1), 20000, 1)
        b = pauli_trajectory_stats(c, 0.02, 20000, 2)
        self.assertLess(abs(a["F"] - b["F"]), 4 * np.hypot(a["F_se"], b["F_se"]))
        self.assertLess(abs(a["xeb"] - b["xeb"]), 4 * np.hypot(a["xeb_se"], b["xeb_se"]))

    def test_no_noise_gives_exact_tracking(self):
        r = burst_batch_stats(random_circuit(3, 6, 4), BurstNoise(0.0, 0.5, 1, 2, 0, 1), 5, 0)
        self.assertAlmostEqual(r["F"], 1.0, places=12)
        self.assertAlmostEqual(r["xeb"], 1.0, places=12)

    def test_jensen_signs(self):
        # Fixed expected error count. (i) burst present in every shot: errors concentrated in
        # space-time lower P(no error) (ln(1-x) concave) -> F below stationary.
        # (ii) burst present in a random fraction of shots: exp(-x) convex -> F above stationary.
        c = random_circuit(4, 10, 8)
        stat = burst_batch_stats(c, BurstNoise(0.01, 0.0, 0, 1, 0, 1), 20000, 3)
        always = burst_batch_stats(c, BurstNoise(0.01, 1.0, 4, 1, 1, 1, 1.0), 20000, 4)
        rare = burst_batch_stats(c, BurstNoise(0.01, 0.9, 4, 2, 1, 1, 0.3), 20000, 5)
        self.assertLess(always["F"], stat["F"] - 3 * np.hypot(always["F_se"], stat["F_se"]))
        self.assertGreater(rare["F"], stat["F"] + 3 * np.hypot(rare["F_se"], stat["F_se"]))

    def test_per_batch_shares_realization_and_per_shot_does_not(self):
        c = random_circuit(3, 6, 1)
        noise = BurstNoise(0.02, 0.5, 1, 2, 0, 1, 0.5, "per_batch")
        flags = [burst_batch_stats(c, noise, 50, s)["fraction_active"] for s in range(30)]
        self.assertTrue(set(flags) == {0.0, 1.0})  # all-or-nothing per batch, both occur
        shot = burst_batch_stats(c, BurstNoise(0.02, 0.5, 1, 2, 0, 1, 0.5, "per_shot"), 4000, 0)
        self.assertTrue(0.4 < shot["fraction_active"] < 0.6)

    def test_ensemble_deterministic_and_presets(self):
        c = random_circuit(4, 8, 2)
        n1 = tls_preset(0.01, 1, 3, 8); n2 = cosmic_ray_preset(0.01, 0, 2, 2, 2)
        self.assertEqual((n1.mode, n1.t_b + n1.tau, n1.patch_size), ("per_batch", 8, 1))
        self.assertEqual((n2.mode, n2.p_burst), ("per_shot", 0.05))
        a = burst_ensemble(c, n1, 3, 100, 7); b = burst_ensemble(c, n1, 3, 100, 7)
        self.assertEqual({k: v for k, v in a.items() if k != "batches"},
                         {k: v for k, v in b.items() if k != "batches"})

    def test_z_type_errors_at_the_end_are_invisible_to_xeb_but_lower_f(self):
        c = random_circuit(3, 6, 2)
        n_gates = len(gate_table(c)[2])
        rates = np.zeros((200, n_gates)); rates[:, -1] = 1.0  # error on the very last gate, always
        z = trajectory_stats_from_rates(c, rates, 200, np.random.default_rng(0), "Z")
        x = trajectory_stats_from_rates(c, rates, 200, np.random.default_rng(0), "X")
        self.assertAlmostEqual(z["xeb"], 1.0, places=10)   # probabilities unchanged
        self.assertLess(z["F"], 0.999)                      # state fidelity reduced
        self.assertLess(x["xeb"], 0.9)                      # bit flips do reduce XEB
        with self.assertRaises(ValueError):
            trajectory_stats_from_rates(c, rates, 200, np.random.default_rng(0), "bogus")

    def test_error_type_sets_partition_nonidentity_paulis(self):
        from xeb_sim.trajectories import _ERROR_TYPES as E
        self.assertEqual(sorted(E["Z"][2] + E["nonZ"][2]), list(range(1, 16)))
        self.assertEqual(sorted(E["Z"][1] + E["nonZ"][1]), [1, 2, 3])

    def test_return_probs_matches_reported_xeb(self):
        c = random_circuit(3, 6, 1)
        r = burst_batch_stats(c, BurstNoise(0.02, 0.5, 2, 2, 0, 1), 500, 3, return_probs=True)
        self.assertAlmostEqual(r["p_noisy"].sum(), 1.0, places=10)
        self.assertAlmostEqual(xeb_exact(ideal_probs(c), r["p_noisy"]), r["xeb"], places=10)
        self.assertNotIn("p_noisy", burst_batch_stats(c, BurstNoise(0.02, 0.5, 2, 2, 0, 1), 50, 3))

    def test_sampled_xeb_unbiased_and_scales_as_one_over_sqrt_m(self):
        c = random_circuit(4, 8, 5)
        p = ideal_probs(c); q = 0.7 * p + 0.3 / p.size
        exact = xeb_exact(p, q)
        self.assertAlmostEqual(float(sampled_xeb(p, 1000 * q)), exact, places=10)  # counts = M*q
        rng = np.random.default_rng(0)
        sd = {}
        for M in (1000, 100000):
            est = sampled_xeb(p, sample_counts(q, M, 4000, rng))
            self.assertLess(abs(est.mean() - exact), 4 * est.std() / np.sqrt(est.size))
            sd[M] = est.std()
        self.assertAlmostEqual(sd[1000] / sd[100000], 10.0, delta=1.0)
        for bad in (lambda: sampled_xeb(p, np.ones(3)), lambda: sample_counts(q, 0, 1, rng),
                    lambda: sampled_xeb(np.full(4, .25), np.ones(4))):
            with self.assertRaises(ValueError):
                bad()


if __name__ == "__main__":
    unittest.main()
