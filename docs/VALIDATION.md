# Release validation

Validated locally on 2026-11-29 using Python 3.11, PyTorch 2.4.1+cu124,
Triton 3.0.0 and NVIDIA RTX A6000. The initial validation below used TF32
disabled. Its [record](../results/release_validation.json) retains the original
source hashes; subsequent COCO integration checks are reported separately.

| Check | Result |
| --- | --- |
| Source syntax, three Hydra configs, citation and credential/path scan | Passed |
| CelebA / COCO architecture construction | 129,017,751 / 237,832,653 parameters |
| COCO text-conditioned BF16 forward/backward | Passed with random weights and synthetic caption embeddings |
| CelebA EMA loading | Strict load; all 810 entries present |
| EMA export | Every tensor and dtype bitwise equal to source |
| Curated vs unpruned BF16 model | 48/48 cases bitwise equal |
| Original vs graph BF16 forward | 160/160 cases bitwise equal, routes match |
| Forced encoder branches / decoder routes | 15/15 and 3/3 bitwise equal |
| ODE generation, seeds 0–3 | Latents, decoded floats and uint8 pixels bitwise equal |
| Per-call ODE comparisons | 278/278 bitwise equal, routes match |
| Returned graph output storage | Retains values after later graph calls |
| Public sample CLI | Four accelerated images and one baseline image saved |
| One-step BF16 training | Forward/backward, AdamW, EMA and checkpoint save passed |
| Training FID integration | Passed with two real/fake synthetic-data images |
| Standalone FID CLI | Same four-image directory: FID -0.000257, numerical zero |
| Original-directory integrity | 83 source files checked in each of two original directories; no changes |

The training smoke test uses synthetic latent shards and a newly initialized
model. Its FID is only a test of the evaluation code, not a model-quality
measurement. The small negative same-directory FID is floating-point error
from rank-deficient covariance matrices, not a meaningful negative distance.

## BF16 timing

Batch-one denoiser forward, 30 warmup iterations, 100 measured iterations,
graphs captured before timing, diagnostic runtime statistics disabled:

| Metric | Measured value |
| --- | --- |
| Mean latency | 15.4320 ms |
| Median latency | 15.3825 ms |
| Throughput | 64.8004 evaluations/s |
| Peak allocated CUDA memory in timed loop | 515.059 MiB |
| Peak reserved CUDA memory in timed loop | 626.000 MiB |

The [raw timing record](../results/bf16_latency.json) includes the settings.
Memory includes the loaded model and captured graph state; VAE decoding,
graph capture, training and image-file I/O are outside the timed loop.
These BF16 measurements are separate from historical paper-table FP16 values.

## Exactness boundary

The strict comparison uses one process, shared native kernel choices and
matching execution settings. Detailed routes, comparisons and source hashes
are in [bf16_equivalence.json](../results/bf16_equivalence.json).

Independent sample CLI processes were also exercised. Their seed-zero
latents were not bitwise identical: relative latent L2 was about 0.0094 and
mean uint8 pixel difference was about 0.423/255. This release therefore does
not assert byte-for-byte identity across separate processes with cuDNN
autotuning enabled. The strict validator establishes original/accelerated
agreement under its shared-process conditions. Re-run it on another stack
before making a broader numerical claim.

![Original and accelerated BF16 generations, seeds 0–3](assets/bf16_comparison.png)

## Integration validation on GPUs 0–3 (2026-11-29–30)

Both EMA exports strictly load the common model. The restored COCO model and
the public model were compared with shared current dependencies; this does
not reconstruct every historical dependency.

| Check | Result |
| --- | --- |
| COCO EMA export | All 934 tensors and dtypes bitwise equal to recovered 90k EMA |
| Recovered vs public COCO forward | 48/48 FP32/BF16 cases bitwise equal, TF32 on/off |
| ODE output grid 50 vs 250 | Same denoiser times/outputs and final latents; COCO FP32 56 calls, CelebA BF16 graphs 62 calls |
| COCO ODE with actual stored captions | 62 FP32 + 74 BF16 denoiser calls bitwise equal; final latents and pixels equal |
| CelebA BF16 graph regression after integration | TF32 off: 24 forwards + 160 ODE calls; TF32 on: 24 forwards + 142 ODE calls; all expert/route tests passed in both settings |
| Public sample CLI | CelebA graphs, COCO FP32 prompts and COCO BF16 prompts passed |
| COCO preprocessing | Two-image raw-layout smoke; FP16 extraction, float32 shard arrays, finite features and checker passed |
| EMA initialization across ranks | Four distinct pre-DDP states; all four EMA hashes identical after optimizer steps 1 and 2 |
| Four-GPU COCO training | Two BF16 steps on actual shards; optimizer, EMA and saved checkpoint verified |
| Four-GPU training FID | Reported global counts 16/16; automatic FID batch-size cap also passed with FP32 training |
| Distributed FID vs serial | Identical FID for 14/14 images, including unequal local counts |
| Original-directory integrity | 83 files in each original source directory unchanged; all 65 release computation-core files unchanged |

The training smoke starts from random weights; its FID is not a quality
measurement. The COCO 128-image and CelebA 64-image smoke evaluations likewise
exercise the pipeline only. Original/release COCO outputs are compared at the
same precision; FP32 and BF16 are not asserted to be equal to each other.
See [COCO forwards](../results/coco_source_equivalence.json) and
[COCO trajectories](../results/coco_trajectory_equivalence.json). CelebA
graph checks are available for [TF32 off](../results/celeb_bf16_integration.json)
and [TF32 on](../results/celeb_bf16_integration_tf32.json). The validator accepts
`--allow-tf32` to repeat the latter configuration.

To test distributed accumulation independently:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  tests/check_distributed_fid.py
```

## Fresh 4,992-image evaluations

Both evaluations completed on GPUs 0–3, with TF32 explicitly enabled for
eligible FP32 operations. Real/fake input selection uses the fixed-seed
protocol described in [reproducibility](REPRODUCIBILITY.md).

| Dataset | Denoiser | Historical-style aggregation | Real 19,968 / fake 4,992 | Real 4,992 / fake 4,992 |
| --- | --- | --- | --- | --- |
| CelebA-HQ | BF16 graphs / batch 1 | 7.9987 | 7.9980 | 10.2088 |
| COCO 2014 | FP32 baseline / batch 4 | 20.6557 | 20.6572 | 25.0206 |

Historical-style aggregation repeats the 4,992 unique fakes four times in
the sufficient statistics. Removing that repetition while retaining 19,968
real images has a small covariance-denominator effect. Reducing the real
sample count to 4,992 is a separate change and gives the last column; the
higher value there should not be attributed to fake deduplication alone.

These are fresh reevaluations, not exact replays of historical 7.9919/20.0046.
Historical training RNG states and image lists were not preserved, and the
COCO runtime differs from the recorded stack. The CelebA measurement uses the
current BF16 graph path; its historical record used the FP32 raw EMA.
All generated PNGs and serialized moment counts were checked. The two jobs
overlapped on these GPUs, so their wall times are not latency benchmarks.

Raw records: [COCO FP32](../results/coco_fid_4992_fp32.json),
[CelebA BF16 graphs](../results/celebahq_fid_4992_bf16_graphs.json), and
[all integration checks](../results/integration_validation.json).

## Inference timing after integration

Measured separately on GPU 0 after generation jobs exited: batch one,
30 warmup iterations and 100 timed denoiser forwards, with graphs captured
before timing and runtime statistics disabled. VAE/FID/file I/O are outside
the timed loop.

| BF16 graph setting | Mean latency | Throughput | Peak allocated memory |
| --- | --- | --- | --- |
| TF32 off | 15.4103 ms | 64.8918 evaluations/s | 515.059 MiB |
| TF32 on | 15.3589 ms | 65.1089 evaluations/s | 515.059 MiB |

Raw timing records: [TF32 off](../results/bf16_latency_after_integration_tf32_off.json),
[TF32 on](../results/bf16_latency_after_integration_tf32_on.json).
These BF16 values remain separate from the historical paper-table FP16 values.

## COCO BF16 graph exactness (2026-11-30)

A separate runner supports the recovered COCO architecture: fixed-depth Mamba
processors, two local compression routers, and a fixed decoder. The common
model, original checkpoint and existing CelebA graph runner are unchanged.

| Check | TF32 off | TF32 on |
| --- | --- | --- |
| BF16 native vs graph forwards, eight actual captions and six times | 48/48 exact | 48/48 exact |
| Forced CMR branches / decoder | 6/6 and 1/1 exact | 6/6 and 1/1 exact |
| Per-call ODE outputs and compression routes, seeds 0–3 | 284/284 exact | 308/308 exact |
| Final latents, decoded floats and release uint8 pixels | 4/4 exact | 4/4 exact |
| In-place caption changes/restoration, invalid input rejection, output ownership | Passed | Passed |

The same BF16 computation is compared in one process. This does not assert
FP32/BF16 equality or separate-process bitwise identity with cuDNN autotuning.
The TF32 setting also applies to eligible FP32 operations and VAE decoding;
denoiser autocast remains BF16 in both columns.

Raw records: [TF32 off](../results/coco_bf16_graphs_exact_tf32_off.json),
[TF32 on](../results/coco_bf16_graphs_exact_tf32_on.json).
The [CelebA regression](../results/celeb_bf16_after_coco_graphs.json) also passed
eight forwards, all 15 encoder branches/three decoder routes, and 74 ODE calls
with identical final latents and pixels. See [commands](COCO_BF16.md) to repeat
the COCO validation and benchmark.

## COCO BF16 quality and speed (2026-11-30)

Each quality evaluation generated 4,992 unique images on GPUs 0–3. Captions
and per-image noise seeds were checked against the preceding FP32 evaluation.
TF32 was enabled for eligible FP32 operations; both BF16 paths retain FP32 VAE decoding.

| COCO denoiser | Historical-style aggregation | Real 19,968 / fake 4,992 | Real 4,992 / fake 4,992 |
| --- | --- | --- | --- |
| FP32 native / batch 4 | 20.6557 | 20.6572 | 25.0206 |
| BF16 native / batch 4 | 20.6302 | 20.6317 | 24.9839 |
| BF16 graphs / batch 1 | 20.6638 | 20.6653 | 25.0218 |

The native FP32/BF16 batch-four comparison changes precision while keeping the
input selection and batching fixed. The graph result uses batch one for both
denoising and VAE decoding. Numerical exactness was tested against native BF16
at batch one; no full-run batch-four/batch-one bitwise equivalence is asserted.
A single fixed-seed FID evaluation is not a statistical equivalence test.

After both evaluation jobs exited, GPU 0 was benchmarked in fresh processes,
batch one, with 30 warmup and 100 timed forwards. Loading, graph capture,
prompt encoding, FID and file I/O are excluded. ODE plus VAE timing averages
four actual captions/seeds after a separate generation warmup.

| Batch-one path | Mean denoiser latency | Evaluations/s | Mean ODE + VAE time | Peak denoiser allocation |
| --- | --- | --- | --- | --- |
| FP32 native | 43.3486 ms | 23.0688 | 3.0919 s | 1012.195 MiB |
| BF16 native | 49.7324 ms | 20.1076 | 3.9467 s | 991.279 MiB |
| BF16 graphs | 19.8768 ms | 50.3100 | 1.6650 s | 947.771 MiB |

The table above measures separate processes. Independent native kernel choices
can change adaptive ODE call counts, so their generation-time ratio includes
that variation. A separate paired benchmark shares one process and alternates
the two BF16 paths; forward outputs, final latents, release pixels and NFE
must agree exactly. Per-path memory is not isolated in the paired process.

| Paired BF16 path | Mean denoiser latency | Mean ODE + VAE time |
| --- | --- | --- |
| Native | 50.1964 ms | 3.7300 s |
| Graphs | 19.9694 ms | 1.5411 s |

Paired BF16 graphs/native speedup: 2.514× for the fixed-input denoiser and 2.420× for ODE plus VAE on the four benchmark cases.

Raw records: [BF16 native FID](../results/coco_fid_4992_bf16_native.json),
[BF16 graph FID](../results/coco_fid_4992_bf16_graphs.json),
[FP32 native timing](../results/coco_timing_fp32_native.json),
[BF16 native timing](../results/coco_timing_bf16_native.json),
[BF16 graph timing](../results/coco_timing_bf16_graphs.json),
[paired BF16 timing](../results/coco_timing_bf16_paired.json), and
[verification summary](../results/coco_bf16_validation.json).

## Remaining reproducibility work

A clean installation/native extension rebuild in a fresh environment and full
training from initialization remain unverified. Historical training RNG states
and complete historical dependency trees were not recovered. Fresh fixed-seed
FID measurements are recorded separately from the historical 7.9919/20.0046
results; read the [distributed count audit](REPRODUCIBILITY.md).
