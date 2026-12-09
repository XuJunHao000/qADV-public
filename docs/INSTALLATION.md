# Installation

Run commands from the archive root. The examples use `python` for the active environment and `julia` for Julia 1.10.10.

| Component | Environment |
| --- | --- |
| Julia | 1.10.10 matches the supplied Manifest.toml |
| Python | 3.10.9 used for validation; 3.10 or 3.11 for the pinned package set |
| Analytical noiseless benchmarks | CPU; no quantum hardware or GPU required |
| C simulation backends | Linux/Unix-style make, GCC and OpenMP; current loaders expect .so files |
| Larger landscape generation | PyTorch; CUDA GPU recommended for CNN/ViT landscapes |
| Optional Julia GPU acceleration | CUDA.jl and compatible NVIDIA hardware; separate from PyTorch |

The archive was checked on Windows using the analytical CPU paths. The current native build scripts have not been adapted or tested for native Windows. Use Linux for the C/noisy paths.

Storage and simulation memory grow exponentially with the encoded bit count: 128 states for the UCI one-pixel, one-bit-colour example versus 524,288 for ImageNet RGB111. Each active worker can allocate its own simulator state. Set thread and batch counts to fit available memory.

## Python

~~~sh
python -m venv .venv
~~~

Activate on Linux/macOS:

~~~sh
source .venv/bin/activate
~~~

Or in Windows PowerShell:

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

For synthetic examples and analysis:

~~~sh
python -m pip install -r requirements-analysis.txt
~~~

For UCI/USPS, ordinary CIFAR-10 generation and closed-loop training, install CPU PyTorch and the ML dependencies:

~~~sh
python -m pip install -r requirements-analysis.txt
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
~~~

The CPU installation satisfies the same Torch/Torchvision versions in requirements-ml.txt. A matching CUDA build can be installed instead; consult [PyTorch's installation instructions](https://pytorch.org/get-started/previous-versions/).

For additional model/data loaders:

~~~sh
python -m pip install -r requirements-optional.txt
~~~

Optional dependencies retain upstream minimum versions and were not part of CPU validation. Record resolved package versions and model/data revisions for production runs. `provenance/python-validation-freeze.txt` records the full small-test environment; it is not a portable CUDA lock file.

## Julia

~~~sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using qADV'
~~~

With Juliaup, `julia +1.10.10` explicitly selects the tested version. Initial dependency installation and compilation take longer than subsequent runs and require internet access; installation time depends on network and cache state.

For native backends on Linux, first install GCC, GNU Make and OpenMP support, then run:

~~~sh
julia --project=. -e 'using Pkg; Pkg.build()'
~~~

The build runs make in `src/quantum_core_algorithms/c_grover/` and `c_exact_trotter/`. Their Makefiles use `-march=native`; build on the execution machine. Precompiled binaries are not supplied.

Without native libraries, loading qADV can emit a missing-C-library warning. The documented analytical noiseless benchmark can still run. Do not ignore that warning when using a path that needs a native backend.

The optional CUDA extension activates when CUDA.jl is installed and loaded. Keep a separate project copy when adding optional dependencies so the supplied manifest remains identifiable. CUDA execution was not performed for this release.

## Checks

~~~sh
python -m unittest discover -s test -p test_release_metrics.py -v
julia --project=. test/run_submission_core.jl
julia --project=. test/test_submission_pipeline.jl
python tools/verify_package.py
~~~

These check finite-budget reporting, three core attack samplers and shipped file hashes. Generated files are not included in the hash manifest. The synthetic example requires no external dataset/model download after dependency installation.

The retained upstream landscape-statistics tests additionally use pytest; install requirements-test.txt to run those. The full upstream Julia suite includes native/GPU-related tests and is distinct from the selected CPU checks above.
