# Data and model inventory

## Included

| Material | Location | Meaning |
| --- | --- | --- |
| Three synthetic vectors | examples/data/synthetic/ | 128 states; 1, 8 and 32 negative states; seed 2026 |
| Small-run summaries | examples/expected/ | Synthetic and real UCI smoke tests generated for this release |
| UCI digits and USPS MLPs | models/ | Two trained checkpoints from upstream |
| Landscape statistics | landscape_stats/ | Per-image/aggregate metadata, not full energy vectors |
| Component ablations | reference_results/component_ablation/ | Supplied summary/chain-summary CSV tables |
| Closed-loop table | reference_results/closed_loop/data_closed_loop_cifar.csv | Historical single-seed CIFAR-10 results |
| Other analysis tables | analysis/data/ | Small plotting/analysis inputs |

Original paths/hashes are in `provenance/SOURCE_MANIFEST.json`. `SHA256SUMS.txt` covers final contents. Checkpoints are copied byte for byte.

## External inputs

Full production landscapes, raw chains, closed-loop trained model sets and the current manuscript's complete figure-to-run mapping are absent from this snapshot. Summary tables do not replace raw inputs.

Loaders use:

- UCI digits: scikit-learn load_digits; the generator selects the test split and maps digit values to the implemented grayscale range.
- USPS/CIFAR-10: torchvision dataset loaders.
- ImageNet: Hugging Face dataset benjamin-paine/imagenet-1k-256x256, using a validation subset.
- Tiny ImageNet: Hugging Face dataset zh-plus/tiny-imagenet; the separate resnet50_tin200_best.pt checkpoint is not included.
- CIFAR-10 M1: chenyaofo/pytorch-cifar-models via torch.hub.
- Other classifiers: torchvision, RobustBench or timm; see REPRODUCING.md.

Use resources under their respective terms. Download availability/revisions are external to this archive. Loaders do not pin every model repository or dataset to an immutable revision. Record resolved versions, weight hashes and image indices for production.

QADV_ROOT changes the project/cache root in several scripts. QADV_MODELS_DIR overrides checkpoint location. There is no automatic upload step.

## HDF5 schema

~~~text
/Ez          one-dimensional energy vector, length 2^n
/metadata    group with attributes
~~~

Required attributes: dataset, image_index, n_qubits, color_bits_per_channel, and either n_position_bits or both x_bits/y_bits. n_pixels defaults to 1. Correlated two-pixel inputs use n_pixels=-2; the adapter converts this to two correlated pixels. The targeted adapter optionally reads target_label.

Real-image files also record true_label, rho and n_solutions. Untargeted energy is the original-class score minus the largest competing-class score. Encoding/preprocessing are in landscape_gen/ez_landscape.py; the closed-loop decoder is workflows/closed_loop/encoding.py.

## Chains

~~~text
<output>/cells/<dataset>_img<index>/raw/
    chain_history_<method>[_p<noise>]_seed<N>.csv
~~~

Targeted runs add a target-label suffix. Preserve chains together with the exact command and software versions.
