# Methods, query accounting and metrics

## Names

Use these exact symbols in the benchmark `--methods` argument.

| CLI symbol | CSV label | Role |
| --- | --- | --- |
| SparseRS | Sparse-RS | Classical score-based search in encoded sparse perturbation space |
| BBHTOnly | BBHT-only | BBHT with threshold fixed at zero |
| VanillaGrover | vanilla_Grover | Counting-assisted fixed-iteration Grover search |
| GASBBHT | GAS-BBHT | Adaptive threshold tightening with a zero floor |
| GASBBHT_NoFloor | GAS-BBHT-NoFloor | Adaptive ablation without the floor |
| GASCount | GAS-Count | Counting-assisted threshold-tightening ablation |
| GASBBHT_NoReset | GAS-BBHT-NoReset | Adaptive variant without window reset |
| BBHTOnly_NoReset | BBHT-only-NoReset | Fixed-threshold variant without window reset |

The authoritative dispatch/display definitions are in `scripts/benchmark/run_neurips_pipeline.jl`. BBHTOnly passes `E_init=0.0` and `threshold_floor=0.0`. The inherited default list is `SparseRS,GASBBHT,VanillaGrover`. Always specify it explicitly.

Sparse-RS here is the repository's encoding-space implementation, including single-/multi-pixel adapters, not an unmodified distribution of an external Sparse-RS library.

## Oracle-query model

The benchmark simulates queries to an enumerated energy vector. Constructing that vector requires classifier evaluations before benchmarking. Preprocessing evaluations, wall time, circuit synthesis and hardware overhead are outside the reported query counter.

A BBHT round with k Grover iterations is charged k+1: k quantum oracle uses and one classical verification. Counting-assisted methods additionally charge counting. The total is the sum of three cumulative components.

~~~text
seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total
~~~

`z` is zero-based; Julia accesses `Ez[z+1]`. A completed counting-only run has a diagnostic row with `step=0`, `z=-1`, `E_z=NaN`, `is_solution=false` and the counting charge. Counting consumed the budget before a candidate was evaluated. This row was added for this release; historical header-only files cannot establish completion.

A round can finish beyond `--t-max`. A hit recorded after the analysis budget does not count as success within that budget.

## Boundary and image selection

The benchmark records success using `E_z <= 0`. The generator's solution tables and positive-density selection use `E_z < 0`. BBHT's adaptive engine also has its own strict threshold predicate. These inherited conventions are preserved. Consider zero-energy ties when comparing densities, sidecars and outcomes; the supplied zero-energy sensitivity table is a historical reference.

The generator retains correctly classified images with at least one successful perturbation. Thus its usual output is conditional on nonzero density. ASR on those retained images is not automatically an estimate over the full dataset.

Image indices refer to the loader's ordered test/validation pool. Preserve the loader, checkpoint, split, precision and indices for replication.

## Finite-budget first-hit statistics

Let H be the cumulative query cost at the first successful candidate and B the analysis budget.

- **Attack success rate:** mean of 1[H <= B] across chains.
- **Budget-restricted first-hit cost:** mean of min(H, B), assigning B to no success within budget.
- A hit exactly at B counts as success and contributes cost B.
- A hit beyond B counts as failure at that budget and contributes cost B.

`tools/summarize_first_hit.py` computes these per cell (one image/setting), then averages cells equally. ASR is a fraction. The script rejects incomplete failure traces, inconsistent counters, duplicate chains and unexpected seed counts when `--expected-seeds` is set. Inspect n_cells/n_chains to ensure methods cover the intended common image set. Analyse different dataset/setting directories separately unless pooling is intended.

The inherited `analysis/plotting/aggregate_first_hit.py` uses conditional-on-success summaries. Do not substitute that conditional mean for the restricted metric. Some library functions named compute_attack_success_rate measure solution-set coverage; chain ASR here means finding at least one attack.

Method-specific seed offsets are defined by `_method_seed_offset`. Methods use different streams; identical offset numbers do not imply shared random draws. `--n-seeds` controls chains per image/method/noise rate.

Use fresh output directories for different settings. The inherited resume check uses the final query count and does not verify all prior configuration fields.
