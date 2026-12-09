# Reproducing computations

Run from the archive root after installation. Use a fresh output directory for each configuration.

## Synthetic demonstration

The three included landscapes have 128 states, with 1, 8 and 32 negative-energy states; generation seed 2026.

~~~sh
python examples/make_synthetic_landscapes.py --output-dir examples/generated/landscapes
julia -t 2 --project=. scripts/benchmark/run_attack_benchmark.jl --landscape-dir examples/generated/landscapes --output-dir examples/generated/benchmark --t-max 100 --n-seeds 3 --methods SparseRS,BBHTOnly,VanillaGrover --noise-p-eq 0
python tools/summarize_first_hit.py --results-dir examples/generated/benchmark --output-dir examples/generated/summary --budgets 10,30,100 --expected-seeds 3
~~~

Alternatively, use `examples/data/synthetic` directly. Expected summaries are in `examples/expected/synthetic`. Warm small-benchmark runs took roughly 20 seconds in validation; initial compilation takes longer. These are software checks, not manuscript results.

## Real classifier example: UCI digits

The included checkpoint is `models/uci_digits_mlp.pt`. UCI digits data are available through scikit-learn.

~~~sh
python landscape_gen/ez_landscape.py --dataset uci_gray1 --pixel-count 1 --device cpu --precision fp32 --n-images 2 --output-root examples/generated/uci_landscapes
julia -t 2 --project=. scripts/benchmark/run_attack_benchmark.jl --landscape-dir examples/generated/uci_landscapes/UCI-Gray1-1pixel --output-dir examples/generated/uci_benchmark --t-max 100 --n-seeds 3 --methods SparseRS,BBHTOnly,VanillaGrover --noise-p-eq 0
python tools/summarize_first_hit.py --results-dir examples/generated/uci_benchmark --output-dir examples/generated/uci_summary --budgets 10,30,100 --expected-seeds 3
~~~

The tested environment selected zero-based test-pool indices 3 and 6, each with one strictly negative state among 128. Expected summaries are in `examples/expected/uci`. Metadata, successful-perturbation CSV files and preview files are also generated. No automatic cloud upload occurs.

Set `QADV_MODELS_DIR` to change checkpoint location. Different weights produce different landscapes. The training script is included:

~~~sh
python landscape_gen/train_grayscale_mlp.py --help
~~~

Classifier retraining was not repeated for release validation.

## Larger landscapes

These generate candidate input sets, not an exact manuscript figure's image list.

| Setting | Generator arguments | Output subdirectory |
| --- | --- | --- |
| UCI, two pixels | --dataset uci_gray1 --pixel-count 2 | UCI-Gray1-2pixel |
| UCI, three pixels | --dataset uci_gray1 --pixel-count 3 | UCI-Gray1-3pixel |
| CIFAR-10 M1, one pixel | --dataset cifar10_rgb111 --model M1 | CIFAR10-RGB111-M1-1pixel |
| CIFAR-10 M2, one pixel | --dataset cifar10_rgb111 --model M2 | CIFAR10-RGB111-M2-1pixel |
| CIFAR-10 M1, correlated two pixels | --dataset cifar10_2pix_corr_rgb111 --model M1 | CIFAR10-RGB111-2pixCorr-M1-2pixel |
| ImageNet M5/M6/M7, one pixel | --dataset imagenet_rgb111 --model M5 (or M6/M7) | ImageNet-RGB111-M5-1pixel (corresponding model name) |

For correlated CIFAR, the dataset name selects two pixels; do not add --pixel-count 2, which this CLI reserves for UCI.

~~~sh
python landscape_gen/ez_landscape.py --dataset cifar10_rgb111 --model M1 --n-images 50 --device cuda --precision fp32 --output-root data/landscapes
julia -t 8 --project=. scripts/benchmark/run_attack_benchmark.jl --landscape-dir data/landscapes/CIFAR10-RGB111-M1-1pixel --output-dir results/cifar10_m1_fixed --t-max 10000 --n-seeds 10 --methods SparseRS,BBHTOnly,VanillaGrover --noise-p-eq 0
python tools/summarize_first_hit.py --results-dir results/cifar10_m1_fixed --output-dir results/cifar10_m1_fixed_summary --budgets 100,200,400,1000,10000 --expected-seeds 10
~~~

--n-images requests the total retained count and resumes an existing directory. Images without a negative-energy perturbation are skipped. Preserve original indices/checkpoints rather than assuming a request for 50 images always selects the same set.

Models: M1 = CIFAR-10 ResNet-20; M2 = RobustBench Wang2023Better_WRN-28-10; M5 = torchvision ResNet-50 IMAGENET1K_V2; M6 = RobustBench Salman2020Do_R50; M7 = timm vit_base_patch16_224.augreg_in21k_ft_in1k. See cnn_loaders.py for preprocessing.

## Component and noise experiments

Use common input landscapes for an ablation:

~~~sh
julia -t 8 --project=. scripts/benchmark/run_attack_benchmark.jl --landscape-dir data/landscapes/CIFAR10-RGB111-M1-1pixel --output-dir results/cifar10_ablation --t-max 1000 --n-seeds 10 --methods SparseRS,BBHTOnly,GASBBHT,GASBBHT_NoFloor,GASCount,GASBBHT_NoReset,BBHTOnly_NoReset,VanillaGrover --noise-p-eq 0
~~~

For noise, build native backends first:

~~~sh
julia -t 8 --project=. scripts/benchmark/run_attack_benchmark.jl --landscape-dir data/landscapes/CIFAR10-RGB111-M1-1pixel --output-dir results/cifar10_noise --t-max 1000 --n-seeds 10 --methods SparseRS,BBHTOnly,VanillaGrover --noise-p-eq 0,0.001,0.005,0.01
~~~

Sparse-RS runs at noise zero only; it has no quantum channel. Noisy simulation costs more than the analytical path. Larger and noisy examples were not run for this release.

## Historical closed-loop workflow

The supplied workflow uses GAS-BBHT/Sparse-RS/vanilla-Grover. Its method lists, seed-batch selection and anchor-only extraction assumptions are historical. It is not a validated fixed-threshold BBHT closed-loop reproduction.

Plot the included CSV directly:

~~~sh
python workflows/closed_loop/plot_main.py --csv reference_results/closed_loop/data_closed_loop_cifar.csv --out-png examples/generated/closed_loop.png --out-pdf examples/generated/closed_loop.pdf
~~~

To rerun training, supply original chains, landscapes and stage1_index.json:

~~~text
<results-root>/<setting>/stage1_index.json
<results-root>/<setting>/cells/<cell>/raw/chain_history_<method>_seed<N>.csv
<landscape-root>/<setting>/img<index:04d>.h5
~~~

The index is a JSON list containing at least cell_dir and image_index per entry. Complete original indices/chains are not bundled. The unified benchmark does not create that historical index.

With those inputs:

~~~sh
python workflows/closed_loop/phase4_extract_cifar_single_seed.py --results-root data/original_results --landscape-root data/original_landscapes --datasets CIFAR10-RGB111-M1-1pixel --out-json results/closed_loop/samples.json --workers 2
python workflows/closed_loop/phase4_finetune_cifar.py --samples-json results/closed_loop/samples.json --save-dir results/closed_loop/models --cache-dir data/cache/cifar --T-grid 100,200,400,1000 --rng-seed 2026 --device cuda
python workflows/closed_loop/phase4_eval_cifar.py --samples-json results/closed_loop/samples.json --phase4-summary results/closed_loop/models/phase4_summary.json --out-json results/closed_loop/robust_acc.json --cache-dir data/cache/cifar --rng-seed 2026 --device cuda
python workflows/closed_loop/extract_data.py --robust-acc-json results/closed_loop/robust_acc.json --samples-json results/closed_loop/samples.json --out-csv results/closed_loop/summary.csv
~~~

Check each script's --help. The multi-seed extractor selects sorted chain ranks and restricts a historical vanilla-Grover filename batch. That rule must be reconsidered for new results; it can otherwise select no chain.

Held-out robustness is estimated under random single-pixel perturbations, not exhaustive worst-case adversarial accuracy. This CSV does not independently establish a result for the manuscript's fixed-threshold BBHT method.
