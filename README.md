# XEB vs true fidelity (exact density-matrix baseline)

Cirq builds seeded Haar-random brickwork circuits (random SU(2) + CZ); a local-channel
density-matrix simulator applies stationary depolarizing noise (probability `eps` after
EVERY 1- and 2-qubit gate, same value for both). Normalized exact XEB is compared with
true fidelity <psi|rho|psi> on the same circuits.

    python -m pip install -e .
    python -m unittest discover -s tests -v
    python -m xeb_sim -n 6 8 --eps 0.001 0.005 --circuits 10

- Default depth is 3n (shallower circuits are not scrambled; see Porter-Thomas check).
- Primary statistic: `gap_of_means = mean(XEB - F) / mean(F)` with paired standard error.
  `max_relative_error` is the worst single circuit and is outlier-dominated; do not headline it.
- `metadata.json` records git commit and a computed `git_dirty`.
- n <= 10 (density matrix). The legacy non-Haar / unnormalized-XEB code path was removed.
