# Pre-registration: does XEB track true fidelity under burst noise?

Written and committed BEFORE any burst-noise result was produced. Thresholds below are frozen;
anything added later is labelled exploratory.

## Definitions
- Noise: after every 1-/2-qubit gate, with probability eps(layer, gate) apply a uniformly random
  non-identity Pauli (verified equal to Cirq depolarize; density-matrix and trajectory codes agree).
- Layer of a gate = index of the random-circuit layer it belongs to (0 .. depth-1).
- Burst model: eps = eps0 everywhere, plus amplitude A on gates that (i) lie in layers
  [t_b, t_b + tau) and (ii) touch a patch of k contiguous qubits. The burst occurs in a realization
  with probability p_burst. eps0 = (1-f)*eps_bar and A is solved so that the EXPECTED NUMBER OF
  ERROR EVENTS equals eps_bar * (number of gates) exactly, for every (t_b, tau, k, f, p_burst).
  f = fraction of the error budget carried by the burst (f = 0 is stationary noise).
- Gap(config) = mean(XEB - F) / mean(F), paired over the same circuits (exact-form XEB, true F).
- Baseline gap G0(eps_bar) = Gap of stationary noise at the same eps_bar, same circuits.
- Delta(config) = Gap(burst) - G0(eps_bar), with paired standard error SE_Delta.
- "Below threshold" = eps_bar values whose stationary gap G0 < 5% at that n.

## Hypotheses
- H0 (XEB keeps tracking): for every swept config, |Delta| < 0.01.
- H1 (primary, XEB breaks): some config at eps_bar with G0 < 5% has |Delta| >= 0.01 AND >= 4*SE_Delta.
  H1 counts as ESTABLISHED only if the strongest config also (a) replicates at n=8 with the same sign,
  |Delta| >= 0.005 and >= 3 SE, and (b) survives finite-shot sampling at M = 1e5 (Step 6).
  Otherwise it is reported as "not established".
- H2 (Jensen/linearity, predicted to hold): at equal expected error count, bursts concentrate errors, so
  P(no error) and hence F are HIGHER than stationary: F_burst > F_stat (4 SE) for every config with f > 0.
  XEB and F are both linear in the state, so XEB is predicted to follow F_burst, not the nominal F_stat:
  |XEB_burst - F_burst| < |XEB_burst - F_stat| for >= 90% of configs with f > 0.
- H3 (timing): Delta is larger for late bursts than early ones: Delta(t_b = 15) - Delta(t_b = 0) >= 0.01
  (4 SE), tau = 3. Candidate mechanism: errors diagonal in the computational basis (Z-type) near the
  end are invisible to XEB but lower F.
- H4 (exploratory): the positive baseline gap (XEB > F under stationary noise) is mostly this same
  final-layer effect; turning noise off in the last layer shrinks G0 by at least half.

## Design for Step 5 (primary)
- n = 6, depth 18 (= 3n), 20 paired circuits, eps_bar in {0.002, 0.005}, T = 20000 trajectories per
  circuit and config, mode per_shot, p_burst = 1.
- Default config: f = 0.5, k = 2 (qubits 2-3), tau = 3, t_b = 9.
- One-at-a-time sweeps around the default: t_b in {0, 3, 6, 9, 12, 15}; k in {1, 2, 3, 6};
  f in {0, 0.25, 0.5, 0.75}; tau in {1, 3, 6, 9}. Always include f = 0 as the stationary control.
- Secondary: p_burst in {1, 0.1, 0.01} (cosmic-ray style, per_shot) and per_batch mode with 50 batches
  (TLS-drift style); k = 1 with burst lasting to the end of the circuit as the TLS preset.
- Controls: eps_bar = 0 gives gap exactly 0; f = 0 reproduces stationary; expected error count
  conserved (checked empirically); two independent seeds per config.
- No config is dropped after seeing results; all are reported.

## ERRATUM 1 (2026-12-09, committed before any Step 5 data)
H2 as written above has the WRONG SIGN for p_burst = 1. A unit test of the new burst code (single
n=4 circuit, F only; no XEB gap was inspected) showed F_burst < F_stat, and the algebra confirms it:
at fixed sum of eps_g, P(no error) = prod(1 - eps_g) is MAXIMISED by uniform rates because ln(1-x)
is concave. I wrongly applied the Jensen argument. The corrected predictions, which replace H2:
- H2' (i) p_burst = 1: errors concentrated in space-time give F_burst <= F_stat (second-order effect).
- H2' (ii) p_burst < 1: burst present in only some shots gives F_burst > F_stat, because
  E[exp(-X)] >= exp(-E[X]) (convex), and the effect grows as p_burst shrinks.
- H2' (iii) XEB follows F_burst in both cases (linearity): |XEB_burst - F_burst| < |XEB_burst - F_stat|
  for >= 90% of configs with f > 0 where |F_burst - F_stat| > 4 SE.
- H2' is falsified by any config with a 4-SE difference of the opposite sign to (i)/(ii).
H0, H1, H3, H4, the thresholds and the Step 5 design are unchanged.

## Step 5 log (appended after the n=6 sweep; no thresholds changed)
- n=6 sweep complete, both seed-sets: results/step5_raw.csv, results/step5_summary_seedset{0,1}.csv.
- H0 rejected; H1 supported at n=6 (t_b=15: Delta +0.023 / +0.065; tau=9: +0.018 at eps_bar=0.005), NOT yet established.
- H3 supported. H2'(i) FALSIFIED by t_b=0 (F_burst > F_stat by +0.012..+0.020, ~9 sigma). Post-hoc, untested guess: early errors
  act on near-product states and keep partial overlap with the ideal state.
- n=8 replication design (pre-registered above, fixed before running): strongest config = burst in the LAST 3 layers
  (t_b = 21, tau = 3, depth 24), f=0.5, qubits 2-3, eps_bar=0.005, 10 paired circuits, T=20000, vs stationary.

## n=8 replication result (eps_bar = 0.005, last 3 layers, 10 circuits)
Stationary gap 0.0766 -> burst gap 0.2105; Delta = +0.134, SE 0.010 (z = 13). F_burst - F_stat = -0.011 (SE 0.001).
Written criterion met (same sign, >= 0.005, >= 3 SE). CAVEAT: stationary gap at n=8, eps_bar=0.005 is 7.7% (> 5%), so this
eps_bar is NOT "below threshold" at n=8; an eligible replication needs a smaller eps_bar (to be run, not yet done).

## EXPLORATORY E1 (logged before running; not part of the confirmatory design)
Question: is the late-burst effect carried by Z-type (diagonal) errors, which commute with measurement and are invisible to XEB?
Design: n=6, depth 18, eps_bar=0.005, 20 circuits (same as Step 5), error_type in {all, Z, nonZ} applied to ALL errors, compare
Delta_type = Gap(last-3-layer burst) - Gap(stationary), both with that error_type. Prediction if the Z-type story is right:
Delta_nonZ is much smaller than Delta_Z (and than Delta_all). Any other outcome is reported as is.
E1 result (n=6, eps_bar=0.005, 20 circuits): Delta_all=+0.065 (z 10), Delta_Z=+0.186 (z 21), Delta_nonZ=+0.025 (z 4.1).
Stationary gaps: all 3.7%, Z-only 8.3%, nonZ 1.9%. Prediction (Delta_nonZ << Delta_Z, Delta_all) held; a smaller residual remains.

## Eligible n=8 replication (eps_bar = 0.002, last 3 layers, 10 circuits, T=20000)
Stationary gap 0.0285 (< 5%, eligible) -> burst gap 0.0709. Delta = +0.0424, SE 0.0037 (z = 11.5). F_burst - F_stat = -0.0072.
H1 condition (a) met. Condition (b), survival at finite shots M = 1e5 (Step 6), still open, so H1 is not yet "established".

## Step 6 design (frozen before running)
n=6, depth 18, eps_bar=0.005, the 20 Step-5 circuits, stationary vs last-3-layer burst (f=0.5, qubits 2-3). Treat each circuit's
trajectory-averaged p_noisy (T=20000) as the true distribution; draw 500 replicate experiments of M in {1e4, 1e5, 1e6} shots per circuit.
Report bias/sd of the sampled XEB, the share of single-circuit runs whose sampled gap exceeds 5% although the exact gap is below 5%,
and the experiment-level Delta_hat = gap_hat(burst) - gap_hat(stationary). H1(b) "survives finite shots" := at M=1e5 at least 95% of
replicate experiments have Delta_hat >= 0.01.

## Step 6 result
Sampled XEB is unbiased (|bias| < 3e-4 at every M) and its sd matches theory and scales as 1/sqrt(M): 0.0129 (M=1e4), 0.0041 (1e5), 0.0013 (1e6).
Experiment-level Delta_hat (20 circuits): mean +0.0657/+0.0653/+0.0653 for M = 1e4/1e5/1e6 (exact +0.0653), sd 0.0080/0.0027/0.0008.
Share of replicates with Delta_hat >= 0.01: 100% at every M (and 0% with Delta_hat <= 0). H1(b) MET. With (a) already met at n=8, H1 is
ESTABLISHED within the stated scope: simulated Pauli noise, n=6 and n=8, density/trajectory simulation, F known exactly.
Single-circuit caveat: at M=1e5 about 8% of stationary single-circuit runs show a sampled gap > 5% although the exact gap is < 5%.
Not yet done: Step 7 (matched-F scaling), TLS/p_burst<1 designs, Step 8 adversarial review, Step 9 literature check.

## Step 7 design (frozen before running): matched-F scaling
- Fixed expected error count lambda = eps_bar * G = 0.4 per shot (G = number of gates), so eps_bar = 0.4 / G(n); this holds F roughly constant across n.
- n in {6, 8, 10}, depth 3n, burst = LAST 3 layers (t_b = depth - 3, tau = 3), f = 0.5, patch = qubits 2-3 (k = 2, absolute), stationary control at the same eps_bar.
- Circuits: 20 / 10 / 8 for n = 6 / 8 / 10; trajectories T = 20000 / 20000 / 5000 (n=10 limited by cost; larger SE expected).
- Prediction (H5): the burst adds a fixed expected error count (f*lambda = 0.2) to a fixed-size patch near the output, so the Z-blind-spot mechanism
  predicts Delta roughly constant in n at matched lambda: Delta(n=10) within a factor 2 of Delta(n=6) and >= 0.005.
  H5 is FALSIFIED if Delta(n=10) < 0.005 or < 0.5 * Delta(n=6). Growth beyond a factor 2 is reported as a deviation, not a failure.
- Scope: n <= 10 only; extrapolation to n = 20-100 is NOT supported by this step.

## Step 7 result (matched lambda = 0.4, F ~ 0.68 at every n)
n=6: Delta +0.0225 (SE 0.0024, z 9.3); n=8: +0.0315 (SE 0.0025, z 12.8); n=10: +0.0311 (SE 0.0037, z 8.4, T=5000, 8 circuits).
Stationary gaps 1.5-2.0% (eligible). Ratio Delta(10)/Delta(6) = 1.38. H5 NOT falsified: Delta persists, roughly constant (mild rise 6->8, flat 8->10).
F_burst - F_stat = -0.006 .. -0.008 at every n (consistent with the corrected H2'(i)).
Scope: n <= 10, matched lambda 0.4 (F ~ 0.7). Real large devices operate at lambda >> 1 (F << 0.1), and patch size / burst duration were not scaled with n. NOT extrapolated.

## Step 8: adversarial review of my own pipeline (all exact density-matrix, no sampling)
(A) Exact burst Delta on the Step-5 circuits (n=6, eps_bar=0.005, last 3 layers): +0.0654 (SE 0.0062); trajectory Step 5: +0.0650 / +0.0669. Agreement.
(B) New circuit seeds, same CZ ensemble: +0.0515 (SE 0.0050).
(C) Different entangler fSim(pi/2, pi/6): +0.0543 (eps_bar 0.005; stationary gap only 0.6%) and +0.0199 (eps_bar 0.002).
(D) Negative control, burst in FIRST 3 layers: Delta = -0.0186 (opposite sign, as required).
(E) Odd n=7: gate layers and burst membership consistent. (F) Porter-Thomas at depth 3n: 1.95 / 2.05 / 2.03 for n = 6 / 8 / 10.
Not covered: non-Pauli noise (coherent, amplitude damping), readout error, p_burst < 1 and TLS-preset designs, n > 10, review by anyone other than the author.

## Step 9 "strengthening" design (frozen before running)
All exact density-matrix (n=6, depth 18, 20 circuits Step-5 seeds 7000+k, eps_bar-equivalent 0.005, burst = f 0.5, qubits 2-3) unless stated.
- S9a p_burst < 1 (cosmic-ray style, per-shot mixture; exact because F and XEB are linear in the state): p in {1, 0.3, 0.1, 0.05}.
  H2'(ii): F_mix > F_stat for each p < 1 (>= 4 SE) and F_mix - F_stat grows as p shrinks. Delta_mix (gap vs stationary) and the burst-ON / burst-OFF
  conditional gaps are reported exploratorily (per_batch interpretation: a batch measured while the burst is on / off).
- S9b TLS preset: one qubit (0 or 2) at elevated error from layer t_b in {0, 6, 12} to the end, f = 0.5, p = 1. Prediction: Delta > 0 (>= 4 SE) for every t_b,
  and Delta(t_b = 12) >= Delta(t_b = 0). Falsified otherwise.
- S9c non-Pauli noise with the same budget bookkeeping (per-gate rate r_g from the burst model): amplitude damping gamma_g = r_g on each gate qubit;
  coherent X over-rotation Rx(theta_g), coherent Z over-rotation Rz(theta_g), theta_g = 2*sqrt(r_g) (so theta^2/4 matches the Pauli infidelity r_g).
  H6a: Rz Delta >= 0.05 (diagonal errors invisible to XEB). H6b: Rx Delta > 0 (>= 3 SE). H6c: amplitude damping, no directional prediction (non-unital; exploratory).
  H6 is falsified for a channel if its Delta < 0 at >= 3 SE.
- S9d fixed-gamma scaling, gamma = n * eps_bar = 0.01 (eps_bar = 0.01 / n), n in {6, 8, 10, 12}, depth 3n, burst last 3 layers (f 0.5, qubits 2-3), trajectories.
  Theory regime: stationary XEB-F gap should stay small/shrink with n at fixed gamma. H7: burst Delta persists: Delta(n_max) >= 0.005 and >= 0.5 * Delta(6). Falsified otherwise.

## Step 9 results (S9a-d; scripts step9abc.py, step9c_followup.py, step9d_run.py/step9d_analyze.py; data results/step9d_raw.csv)
S9a (exact mixture, n=6, 20 circuits, stationary F=0.4913, gap 3.81%): F_mix - F_stat = -0.0111 (p=1), +0.0578 (p=0.3), +0.1413 (p=0.1), +0.1742 (p=0.05), all |z| > 20.
  H2'(ii) CONFIRMED. Delta_mix = +0.0654, +0.0216, -0.0119, -0.0178; burst-ON conditional gaps (relative) 0.10 / 0.39 / 1.50 / 0.67 vs OFF 0.019.
S9b (TLS to end, 20 circuits): qubit 0, t_b = 0/6/12: Delta -0.0041 / +0.0049 / +0.0271 (z -1.0/+1.0/+4.5); qubit 2: -0.0015 / +0.0098 / +0.0335 (z -1.2/+5.2/+7.3).
  Prediction "Delta > 0 (>= 4 SE) for every t_b" FALSIFIED (t_b = 0 and qubit-0 t_b = 6). "Delta(12) >= Delta(0)" held.
S9c original (20 circuits): ad +0.0179 (z 1.8), rx +0.1287 (z 2.2), rz +0.7910 (z 3.1). Follow-up (60 circuits, labelled follow-up; eps 0.005 / 0.002):
  depol +0.0583 / +0.0208 (z 19); ad +0.0185 / +0.0062 (z 3.4); rx +0.0832 / +0.0269 (z 2.7 / 2.2); rz +0.6351 / +0.2159 (z 4.9 / 6.6).
  H6a (Rz >= 0.05) SUPPORTED. H6b (Rx > 0 at >= 3 SE) NOT MET (positive, z < 3). H6c amplitude damping exploratory: small positive.
S9d (fixed n*eps_bar = 0.01, depth 3n, last 3 layers): Delta = +0.0169 (n=6, 20 circ), +0.0219 (n=8, 10), +0.0381 (n=10, 8, T=5000), +0.0511 (n=12, 4 circ, T=2000).
  Stationary gap 1.2% / 1.5% / 1.8% / 1.7% (does not shrink). H7 NOT falsified (ratio Delta(12)/Delta(6) = 3.0), but lambda = eps*G rises 0.25 -> 0.52 and F_stat falls 0.79 -> 0.60,
  so growth is CONFOUNDED with error count. n=12 has only 4 circuits (reduced from the 6 planned, for cost; counts were not pre-registered); its bootstrap SE is unreliable.

## Step 9e design (frozen before running): n=12 at matched lambda
lambda = eps_bar * G = 0.4 (as Step 7), n = 12, depth 36, burst = last 3 layers (f 0.5, qubits 2-3), 6 circuits, T = 2000, stationary control.
Prediction: Delta(12) within a factor 2 of Step-7 Delta(6) = +0.0225 and >= 0.005 (H5 extended). Falsified if Delta(12) < 0.005 or < 0.5 * 0.0225.

## Step 9e result (n=12, matched lambda 0.4, 6 circuits, T=2000)
eps_bar = 0.000635. Stationary: F = 0.6771, gap +1.17%. Burst (last 3 layers): F = 0.6757, gap +4.36%. Delta = +0.0318 (bootstrap SE 0.0035; per-circuit t-SE 0.0039),
all 6 per-circuit Deltas positive (0.017 to 0.043). Ratio to Step-7 n=6 Delta (0.0225) = 1.42 -> H5-ext NOT falsified.
Matched-lambda Delta across n = 6, 8, 10, 12: +0.0225, +0.0315, +0.0311, +0.0318 (roughly constant). The growth seen in S9d (fixed n*eps_bar) is therefore
largely driven by the rising error count lambda, not by system size per se.

## Audit note (paper fact-check against data files)
- step6_output.txt had been overwritten by a failed run (missing import path); regenerated, numbers unchanged from the earlier printed run.
- step9abc_output.txt and step9c_followup_output.txt regenerated from the seeded scripts (they were previously stdout only); values match the earlier printout.
- Baseline summaries res_n6/ res_n8/ res_n10 are now included in the archive. NOTE the baseline table reported |gap|; the SIGNED gap at n=10, eps=0.02 is -13.4% (XEB 0.00110 < F 0.00127, 3 circuits, F ~ 1e-3). In the other 8 baseline cells XEB > F.
