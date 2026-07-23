# TEMPURA

**Privacy-Preserving Federated Learning on Temporal Transaction Graphs**

Reference implementation for manuscript **TKDE-2026-03-0762** (IEEE Transactions on
Knowledge and Data Engineering, major revision). This repository contains the code,
configuration, and experiment runners that produce every table in the paper.

The three contributions map onto the source as follows.

| Contribution | What it is | Where |
|---|---|---|
| **TNP** — Temporal Neighborhood Privacy | Smooth-sensitivity DP for temporally weighted node neighborhoods | `models.py` |
| **PRFGA** — Provably Robust Federated Graph Aggregation | Coordinate-wise trimmed mean with spectral outlier screening, private adaptive clipping, Rényi accountant | `federated.py` |
| **ATDL** — Adaptive Temporal Discrepancy Learning | Multi-scale temporal attention with discrepancy-aware message passing | `models.py` |

---

## Contents

```
config.yaml        Single source of configuration; validated against the code
data.py            Loading, temporal splits, partitioning, edge-sequence batching
models.py          ATDL architecture, TNP mechanism, baselines, build_model factory
federated.py       PRFGA server, private adaptive clipping, RDP accountant, attacks
train.py           Centralized and federated training loops, metrics, significance tests
experiments.py     Eight experiment runners, figure and table generation, CLI
engine.py          Temporal index / sharding / streaming engine (see note below)
requirements.txt   Python dependencies
CHANGELOG.md       What changed in this revision and why
```

`engine.py` backs the streaming evaluator and is **not** used by any result reported in
the paper. It is retained for completeness; see *Scope* below.

The supplementary appendix (`tempura_appendix.tex`) contains the formal privacy analysis
and is distributed with the manuscript, not with this repository.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer. `torch-geometric` and `torch-scatter` must match your installed
PyTorch and CUDA build; install them from the corresponding wheel index rather than PyPI:

```bash
pip install torch-scatter torch-geometric \
  -f https://data.pyg.org/whl/torch-<VERSION>+<CUDA>.html
```

### Verify the install before committing to a full run

```bash
# 1. Confirm the headline arithmetic (should print 10.438, 0.209, 4.79, 79.1)
python -c "
import math
a, W = 0.10, 50
s = (1 - math.exp(-a*W)) / (1 - math.exp(-a))
print(f'temporal mass s_hat = {s:.3f}')
print(f'noise-scale ratio rho = {s/W:.3f}')
print(f'sigma reduction factor = {W/s:.2f}x')
print(f'noise reduction = {(1 - s/W)*100:.1f}%')
"

# 2. Smoke-test the pipeline on synthetic data (metrics will be at chance — see below)
python experiments.py --experiment standard --dataset ethereum_s --seeds 1 \
  --config config.yaml   # requires data.allow_synthetic: true
```

---

## Data setup (required)

The pipeline **requires real dataset files** and raises a detailed `FileNotFoundError` if
they are absent. Place each dataset under its configured path (see `datasets:` in
`config.yaml`), with a `raw/` subdirectory:

```
data/ethereum_s/raw/edges.csv    # src, dst, timestamp, amount, [edge features...]
data/ethereum_s/raw/nodes.csv    # node_id, label, [node features...]
```

Sources: BitcoinHeist, Etherscan label cloud, WalletExplorer, and the phishing and
mixing-service label sets cited in the paper. Labels are cross-validated across providers.

### Synthetic data is opt-in and never reportable

Synthetic placeholder data exists solely for code smoke-tests. It is generated with
**random labels**, so every metric derived from it is at chance and must not appear in any
table. Enable it deliberately with `data.allow_synthetic: true` (global) or
`datasets.<name>.allow_synthetic: true` (per dataset). Every synthetic run prints a loud
warning and carries an `is_synthetic: true` flag through the statistics and every result
dictionary, and `run_all_experiments` writes a top-level provenance banner. This is a
guard, not a convenience: an earlier version of this code fell back to synthetic data
silently when a file was missing, which can produce plausible-looking but meaningless
numbers.

**Before reporting anything, check the provenance banner.**

---

## Running

```bash
python experiments.py --config config.yaml --experiment all
```

Flags: `--dataset <name>` restricts to one dataset, `--seeds N` overrides the seed count,
`--gpus 0,1,2,3` selects devices. Results are written under `experiments.output_dir`
(default `results/`).

### Which command produces which table

| Paper table | Command | Notes |
|---|---|---|
| Table IV — dataset statistics | any run; printed by the data pipeline | Measured from the real files, not declared |
| Table V — centralized | `--experiment standard` | No federation, no DP; isolates ATDL |
| Table VI — federated | `--experiment federated` | Requires `partitioning.method: ownership` |
| Table VII — ablation | `--experiment ablation` | One component removed per row |
| Table VIII — privacy sweep | `--experiment privacy` | TNP vs. genuine standard-Gaussian arm |
| Table IX — federation scaling | `--experiment scalability` | K = 5, 10, 20, 50, 100 |
| Table X — Byzantine resilience | `--experiment byzantine` | **DP disabled by design** — see below |
| — (fair baseline set) | `--experiment baselines` | Feeds Table VI |
| — (not in the paper) | `--experiment streaming` | `engine.py`; out of scope |
| Figures | `--experiment figures` | Regenerates from saved results |
| LaTeX tables | `--experiment tables` | Regenerates from saved results |

---

## Settings that change what the numbers mean

These are not style preferences. Each one alters the semantics of the reported result.

### `privacy.tnp.composition_steps`

TNP perturbs embeddings on every forward pass, and the per-step noise is calibrated so
that all applications compose to the target `(epsilon_total, delta)`. **The count must
equal the true number of applications**: `num_rounds × local_epochs × batches_per_client`
for federated training, `epochs × batches_per_epoch` for the centralized sweep. For the
reported federated configuration this is `T = 150`.

Leaving the key `null` **fails closed** — the mechanism refuses to add noise until it is
recalibrated by the trainer or the orchestrator, rather than proceeding on a guess.
Setting it too low understates the privacy cost and invalidates the guarantee.

### `training.federated.local_batch_size`

Random node mini-batches over a sparse graph yield subgraphs with few or no edges, which
degrades the GNN and breaks the one-application-per-epoch assumption above. Set this at
least as large as the largest client so each client trains on its whole subgraph in one
step. This also preserves the intra-organization structure the cross-silo experiment
depends on.

### `federated.partitioning.method`

- `dirichlet` — standard label-skew simulation. Models class imbalance across clients, but
  the cut is close to random, so most edges cross a client boundary. This is *not* the
  setting the paper evaluates.
- `ownership` — the realistic cross-silo partition. Nodes are assigned to organizations by
  connectivity via a balanced, edge-cut-minimizing traversal; **every edge spanning two
  organizations is hidden from every client** (11.4–17.6% of edges, by dataset). The
  partition reports the cross-organization edge count and edge-cut ratio.

All federated results in the paper use `ownership`. Two implementation details make the
hiding genuine: client batches are drawn from the induced subgraph, and per-client node
sequences are rebuilt from that client's own subgraph rather than sliced from a global
tensor. Without the second, the sequence encoder would consume exactly the
cross-organization transactions the partition withholds.

### `privacy.tnp.noise_mechanism`

Selects the comparison arm: `tnp` (smooth sensitivity) or `standard_gaussian` (constant
scale `B · D_max · ν`). The standard arm is a genuine global-sensitivity mechanism. An
earlier version emulated it by zeroing the temporal decay, which still produced
degree-dependent noise and understated the baseline.

### `data.allow_synthetic`

See *Data setup*. Default `false`. Leave it that way.

---

## Reported quantities

At the operating point `alpha = 0.1`, `W = 50`:

| Quantity | Symbol | Value |
|---|---|---|
| Temporal mass (**a sum of decay weights**) | ŝ | 10.438 |
| Noise-scale ratio | ρ = ŝ / W | 0.209 |
| Std-deviation reduction factor | 1 / ρ | 4.79× |
| Noise reduction vs. standard Gaussian | (1 − ρ) × 100% | **79.1%** |

> **Do not quote `10.438` as a reduction factor or percentage.** It is the numerator of
> ρ, not a ratio. Reporting it as a factor, and computing `1 − 1/ŝ` instead of `1 − ŝ/W`,
> is how the superseded "10.43× / 90.4%" figures arose. The correct headline is
> **4.79× lower sigma, a 79.1% reduction**.

Headline results (Ethereum-S, K = 10, ε = 1.0, δ = 1e-5, 50 rounds, ownership partition):

| Result | Value |
|---|---|
| Centralized F1 (no federation, no DP) | 0.9012 |
| Federated F1 under composed ε = 1.0 | 0.8654 |
| Centralized → federated cost | 3.58 pp (1.21 federation + 2.37 privacy) |
| Margin over strongest federated baseline | 6.2 pp |
| TNP advantage over standard Gaussian at ε = 1.0 | 5.31 pp |
| PRFGA under ALIE at β = 0.3 | F1 = 0.8189 |

Reproduction tolerance: five seeds, mean ± std as reported in the tables. Differences
within one standard deviation are expected across hardware and CUDA versions; larger
deviations usually indicate a configuration mismatch in one of the settings above.

---

## Scope of the privacy guarantee

Two regimes must not be conflated.

**Federated training (model-level).** One Rényi ledger composes the per-step TNP noise
with the per-round aggregation noise, so the reported `(epsilon, delta)` bounds the entire
training transcript an observer sees. The released model is differentially private, and
inference on it is post-processing costing nothing. The budget split is therefore **100%
training, 0% inference**.

**Centralized privacy sweep (embedding-level).** TNP perturbs released embeddings.
Gradients still flow through an un-noised encoder, so the trained weights are *not*
themselves private. Read Table VIII as a comparison of noise calibration under a common
budget, not as a claim about private weights.

### What the code enforces under DP

When DP is enabled, three behaviors are forced because the alternatives have unbounded or
data-dependent sensitivity:

1. **Client selection is uniform without replacement.** Entropy- and reputation-weighted
   selection is data-dependent, leaks, and voids subsampling amplification.
2. **The trimming fraction is frozen.** Adaptive trimming makes the trim count
   data-dependent and invalidates the calibrated sensitivity.
3. **Spectral screening runs for monitoring and reputation only.** Flagged clients are
   *not* excluded, because hard exclusion is discontinuous with unbounded sensitivity.

Full exclusion and adaptive trimming remain available in the robustness-only (DP-off)
configuration. **This is why Table X disables DP** — so the aggregator comparison is not
confounded by privacy noise, and so the adaptive components are active as designed.

Server noise is calibrated to the *exact* replace-one-edge sensitivity of the deployed
estimator, `2 · C_r / (m − 2t)`, derived from the trimmed mean's piecewise-linear
structure — not to the sensitivity of a plain mean.

---

## Known limitations

Stated plainly, because they bear on how the results should be read.

- **Spectral detection fails against adaptive attacks.** Detection rates are 88–96% for
  sign-flip, Gaussian, and label-flip, but **3–7%** for ALIE, min-max, and min-sum, which
  are constructed to sit inside the honest update spread. PRFGA's robustness against
  adaptive adversaries comes from the trimmed mean, whose sensitivity bound is proved, not
  from the screening heuristic.
- **The Byzantine floor does not vanish with K.** Convergence is to a *neighborhood* of a
  stationary point, with floor `O(β²·C_r² + ζ²)`. The `1/K` scaling applies to the
  estimator's excess variance, not to its bias.
- **Cross-organization edges are not recovered.** Federation transfers the detector, not
  the data. Hidden hops stay hidden; each organization applies the shared model to the
  view it already holds.
- **Accuracy degrades below ε = 0.5**, and the exponential-decay assumption suits
  transaction graphs better than fraud types with long flat influence profiles.
- **Spectral detection is sequential in K**, which dominates wall-clock time at large
  federation sizes.

---

## Reproducibility notes

- **Seeds.** Five per configuration; `--seeds N` overrides. Significance is assessed by
  paired *t*-test with Bonferroni correction.
- **Decision threshold.** Selected on the validation split at the best epoch (the global
  validation split in federated runs) and applied **frozen** to test and to every
  per-client partition. It is never re-fit on test.
- **Temporal splits.** 70/15/15, chronological. Edge sequences are built under a causal
  filtration: training sees only edges up to the training cutoff, validation up to the
  validation cutoff, test the full history. A node's history never contains its own future.
- **Hardware used.** 4 × NVIDIA RTX 3090, PyTorch 2.1. Bitcoin-L (99.4M nodes, 203.1M
  edges) is the memory-limiting case; reduce `local_batch_size` or shard if you have less
  device memory, noting the composition-count consequence above.

---

## Citation

```bibtex
@article{gao2026tempura,
  title   = {{TEMPURA}: Privacy-Preserving Federated Learning on
             Temporal Transaction Graphs},
  author  = {Gao, Jianbin and Victor, Kombou and Xia, Qi and
             Xia, Hu and Kuiche Sop, Brinda Leaticia},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2026},
  note    = {Manuscript TKDE-2026-03-0762}
}
```

## Acknowledgments

Supported by the National Natural Science Foundation of China (No. U22B2029) and the Open
Research Fund of the State Key Laboratory of Blockchain and Data Security, Zhejiang
University.
