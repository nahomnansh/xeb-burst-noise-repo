"""Command-line interface: run unit tests, then the exact XEB-vs-fidelity sweep."""

import argparse
import unittest

from .simulation import run_fidelity_xeb_sweep


def main() -> None:
    """Run the unit tests (status printed first), then the sweep."""
    parser = argparse.ArgumentParser(description="Exact XEB vs true fidelity under depolarizing noise")
    parser.add_argument("--qubits", "-n", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--depth", type=int, nargs="+", default=None, help="default: 3n per n")
    parser.add_argument("--eps", type=float, nargs="+", default=[0.001, 0.005])
    parser.add_argument("--circuits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover("tests")
    test_result = unittest.TextTestRunner(verbosity=1).run(suite)
    print(f"TEST STATUS: {'PASS' if test_result.wasSuccessful() else 'FAIL'}")
    if not test_result.wasSuccessful():
        raise SystemExit(1)
    result = run_fidelity_xeb_sweep(
        tuple(args.qubits), None if args.depth is None else tuple(args.depth),
        tuple(args.eps), args.circuits, args.seed, args.output_dir,
    )
    for row in result["summary"]:
        print(f"n={row['n']} depth={row['depth']} eps={row['eps']:g} "
              f"F={row['true_fidelity_mean']:.5f} XEB={row['xeb_mean']:.5f} "
              f"gap={row['gap_of_means']:+.4f} +/- {row['gap_of_means_se']:.4f}")
    print(f"Summary: {result['summary_path']}\nMetadata: {result['metadata_path']}")


if __name__ == "__main__":
    main()
