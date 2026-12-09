# qADV: supplementary code for quantum adversarial search

This archive provides Julia implementations of oracle-query attack benchmarks, Python tools for constructing classifier-induced perturbation landscapes, and scripts for analysing attack outcomes. The main comparison can be run with fixed-threshold BBHT search, Sparse-RS and counting-assisted Grover search.

**Source snapshot:** [Meng-Fei/qADV](https://github.com/Meng-Fei/qADV), branch `main`, commit `7d00a670bc3e6e486ad769fd721fea6dc68671ae`. Package version: 0.1.0; supplementary snapshot prepared 9 December 2026.

The simulations operate on enumerated energy landscapes. Their oracle-query counts measure the stated query model; they are not elapsed-time measurements on quantum hardware. Landscape enumeration is a separate preprocessing operation.

## Quick start

Follow [installation instructions](docs/INSTALLATION.md), then run these commands from the archive root:

~~~sh
julia -t 2 --project=. scripts/benchmark/run_attack_benchmark.jl --landscape-dir examples/data/synthetic --output-dir examples/generated/benchmark --t-max 100 --n-seeds 3 --methods SparseRS,BBHTOnly,VanillaGrover --noise-p-eq 0
python tools/summarize_first_hit.py --results-dir examples/generated/benchmark --output-dir examples/generated/summary --budgets 10,30,100 --expected-seeds 3
~~~

This runs 27 chains: three synthetic landscapes, three methods and three seeds. It writes raw query histories, per-landscape statistics and equal-landscape-weighted statistics. Validated example summaries are in `examples/expected/synthetic/`. The synthetic inputs test the software; they are not observations from the manuscript.

**Method selection matters:** `BBHTOnly` is fixed-threshold BBHT. `GASBBHT` additionally tightens the threshold. The inherited benchmark default selects `GASBBHT`; the commands here select methods explicitly. Historical tables retain their original labels.

Continue with the [real-image and larger workflows](docs/REPRODUCING.md) and [method/metric definitions](docs/METHODS.md).

## Contents

| Path | Purpose |
| --- | --- |
| `src/`, `ext/`, `deps/` | Julia library, optional CUDA extension and C build scripts |
| `Project.toml`, `Manifest.toml` | Julia dependencies and supplied Julia 1.10.10 environment |
| `scripts/benchmark/` | HDF5-to-chain benchmark and method dispatch |
| `landscape_gen/` | Data/model loading, encoding and landscape enumeration |
| `models/` | Supplied UCI digits and USPS MLP checkpoints |
| `tools/` | Finite-budget reporting and archive verification |
| `examples/` | Synthetic inputs, generator and expected small-test summaries |
| `test/` | Upstream tests and supplementary reporting tests |
| `landscape_stats/` | Supplied landscape summary tables and metadata |
| `reference_results/` | Historical ablation and closed-loop result tables |
| `analysis/` | Supplied plotting utilities and small analysis tables |
| `workflows/closed_loop/` | Historical CIFAR-10 extraction, training and evaluation scripts |
| `provenance/` | Source mapping, changes and environment records |

Other samplers required by the upstream library are retained in `src/`; their presence does not make them part of the fixed-threshold comparison.

## Reproducibility and availability

The archive contains runnable source, two small classifier checkpoints, small reference tables and a self-contained synthetic example. Full ImageNet/CIFAR-10 landscapes, original production chains and closed-loop training outputs are not in the source snapshot and are not represented as included data. See [the data inventory](docs/DATA.md).

This snapshot does not contain a verified mapping from every figure and numerical claim in the current manuscript to original raw runs. The supplied historical closed-loop tables use **GAS-BBHT**, and should not be relabelled as **BBHT-only**. Changes and actual checks are recorded in [CHANGELOG.md](CHANGELOG.md) and [docs/VALIDATION.md](docs/VALIDATION.md).

The selected core tests and small CPU examples have been run. GPU paths, native C backends and full production experiments require the environments and inputs described in the documentation.

[CITATION.cff](CITATION.cff) records software citation metadata.

## License

The qADV source code and associated documentation are released under the [MIT License](LICENSE). See [LICENSE_STATUS.md](LICENSE_STATUS.md) for the licensing scope and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependencies and external resources.
