# Validation record

Validation date: 9 December 2026. Source snapshot: 7d00a670bc3e6e486ad769fd721fea6dc68671ae.

## Environment

Windows host, Julia 1.10.10, Python 3.10.9, CPU execution. The benchmark used two Julia threads. Python numerical packages were installed in an isolated virtual environment; the main tested versions are NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.3, h5py 3.11.0, matplotlib 3.9.4, scikit-learn 1.5.2, PyTorch 2.5.1+cpu and torchvision 0.20.1+cpu.

Full Python versions and execution commands are recorded under provenance/. The inherited Julia manifest identifies Julia dependencies.

## Executed checks

| Check | Result |
| --- | --- |
| Julia dependency instantiation and loading qADV | Passed |
| Existing Sparse-RS, GAS-BBHT and vanilla-Grover sampler tests | 2,782 assertions passed |
| Counting-only completion logging regression | 10 assertions passed |
| Benchmark metadata adapter and targeted output separation | 11 assertions passed |
| Finite-budget reporting regression tests | 10 tests passed |
| Synthetic benchmark: 3 inputs x 3 methods x 3 seeds, budget 100 | 27 chains completed, zero failures |
| UCI landscape generation, included MLP checkpoint | Selected test-pool indices 3 and 6; each 1/128 strictly negative states |
| UCI benchmark: 2 inputs x 3 methods x 3 seeds, budget 100 | 18 chains completed, zero failures |
| Finite-budget summaries at budgets 10, 30 and 100 | Generated successfully for both examples |
| Supplied closed-loop CSV plot | PNG and PDF generated; PNG visually inspected |
| Python syntax | 29 Python files parsed |
| Julia syntax | 128 Julia files parsed |
| Private-host path and common credential-pattern scan | No remaining matches in selected text files |
| ZIP extraction and synthetic example rerun | 27 raw chains and both summary CSVs were byte-identical; reporting tests passed |

The Python reporting tests cover exact-budget hits, overshooting hits, counting-only failures, incomplete traces, empty CSV files, inconsistent/nonmonotone counters, energy/success agreement, missing seeds and equal-cell aggregation.

The supplementary generator's top-level assignments match the upstream AST. Numerical generation functions were preserved; function-level comparisons are in SOURCE_MANIFEST.json. Transport-related functions were removed/edited. The two supplied classifier checkpoints retain their source hashes.

Executable Julia ASTs for the comment-translated samplers, optional CUDA extension and retained general pipeline matched upstream after excluding documentation. The original clone remained unchanged during packaging.

## Expected small-example summaries

At query budget 100:

| Example | Method | ASR | Restricted mean queries |
| --- | --- | ---: | ---: |
| Synthetic, 3 cells | BBHT-only | 1.000000 | 10.777778 |
| Synthetic, 3 cells | Sparse-RS | 0.777778 | 32.444444 |
| Synthetic, 3 cells | vanilla_Grover | 1.000000 | 43.777778 |
| UCI, 2 cells | BBHT-only | 1.000000 | 15.666667 |
| UCI, 2 cells | Sparse-RS | 0.333333 | 89.166667 |
| UCI, 2 cells | vanilla_Grover | 1.000000 | 65.166667 |

These small examples validate execution and reporting only. They are not replacements for the manuscript's full experiment. Exact summaries are supplied in examples/expected/.

## Scope

No full CIFAR-10/ImageNet reproduction, classifier retraining, closed-loop retraining, native C build, noisy simulation or CUDA test was performed for this release. The complete upstream Julia test suite was not run; selected CPU tests are enumerated above. A missing-C-library warning is expected in this validation environment.

Original production chains and large landscapes are not bundled. Historical tables remain labelled as historical data; no claim is made that their values reproduce a different manuscript version.

For an unpacked archive, run python tools/verify_package.py to check SHA-256 contents. Record a separate environment and validation report when reproducing larger experiments.
