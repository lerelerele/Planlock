# Reproducibility and sealing

The preregistration is not active until E0 is closed. Before that point, the
document is a draft and no study outputs should be treated as evidence.

All generated study data must live outside the Git checkout. The `--out-root`
argument is mandatory and rejects paths inside the checkout; this is stronger
than relying on `.gitignore`.

The local structural calibration harness can be run without PyTorch:

```text
python scripts/e0_calibration.py --reference-repo <torchtitan-checkout>
```

Its output is explicitly `SYNTHETIC_STRUCTURAL_ONLY`; it does not close E0,
derive fingerprints from the PR population, or replace the real multi-GPU
validation.

A second calibration script checks real group formation (§8.3, point 2)
without a GPU, using torch's CPU `gloo` backend:

```text
python scripts/e0_mesh_validation.py \
    --pe-name PE_moe --dp-replicate 1 --dp-shard 2 --cp 1 --tp 2 --pp 2 --ep 2 \
    --world-size 8 --torchtitan-repo <torchtitan-checkout> --out-root <external-output>

python scripts/e0_mesh_validation.py \
    --pe-name PE_dense --dp-replicate 2 --dp-shard 2 --cp 2 --tp 2 --pp 2 --ep 1 \
    --world-size 32 --torchtitan-repo <torchtitan-checkout> --out-root <external-output>
```

It requires an external Python environment with CPU-only `torch` and
`spmd_types==0.2.3` installed (not vendored by this repository). Its output
is explicitly labelled `gloo (CPU) -- NOT NCCL/GPU`: it confirms the
reference code forms the declared communication groups and that real
collectives run over them, but it does not validate performance, bandwidth,
or behavior over real interconnects. It does not close E0 either.

An experimental, provenance-first inventory for §8.3 point 3 is available:

```bash
python scripts/e0_reference_extractor.py \
  --reference-repo /path/to/torchtitan-at-reference-head \
  --manifest e0-manifest-candidate.json \
  --output /external/path/e0-reference-inventory.json
```

This prototype statically inventories declarative `ShardingConfig` boundaries
and explicit communication calls for the dense and MoE reference paths. Its
output is a review queue, not a complete fingerprint: it deliberately reports
`e0_closed=false`, `e6_computed=false`, and makes no coverage claim until it is
cross-checked manually and against runtime traces. It never reads the PR
population, and rejects output paths inside the Planlock checkout.
The current Llama3/DeepSeek V3 routes are explicitly hypotheses: §1.0 does
not yet freeze each PE's `function_config`, `overrides`, or `hash_manifiesto`,
so the prototype reports that omission as a blocking gap rather than claiming
complete coverage or calculating E6.

The concrete proposal is stored in `e0-manifest-candidate.json` and can be
validated without importing TorchTitan:

```text
python scripts/e0_manifest.py --reference-repo <torchtitan-checkout>
```

It uses the six-layer `llama3_debugmodel` and `deepseek_v3_debugmodel`, fixes
every parallel degree and pipeline module partition explicitly, checks the
registry functions against the pinned HEAD, and emits a canonical SHA-256.
Its status remains `CANDIDATE_NOT_FROZEN` until the complete fingerprints and
runtime cross-check demonstrate that both proposed PEs are valid.
The extractor validates that manifest first, records its canonical hash, then
builds a static call graph from each model's sharding entrypoint. Candidates
are labelled `ACTIVE_STATIC`, `ACTIVE_MANIFEST`, `CONDITIONAL_RUNTIME`,
`UNREACHABLE_STATIC`, or `UNREACHABLE_MANIFEST`; unreachable candidates remain
in the audit output but cannot contribute to a future E6 calculation.
The prototype transition inventory counts each active `ShardingConfig`
boundary declaration once and collapses alternate backend implementations of
the same explicit communication helper into one logical template. These are
still candidate transitions, not the complete seven-field fingerprints.
Framework-generated communication is emitted separately with symbolic
multiplicity. Pipeline uses `P - 1` exactly as required by §1.7/§1.8 Q2.
FSDP/HSDP events retain their mesh group and payload class but remain marked
`REQUIRES_SEMANTIC_DECOMPOSITION` or `REQUIRES_RUNTIME_CROSSCHECK`; they are
not added to E6 until physical units are decomposed into the seven semantic
template fields.

HSDP mechanics can be cross-checked with a real four-process CPU/Gloo trace:

```text
python scripts/e0_hsdp_trace.py --output <new-external-directory>
python scripts/e0_reference_extractor.py \
  --reference-repo <torchtitan-checkout> \
  --manifest e0-manifest-candidate.json \
  --hsdp-trace <external-directory>/report.json \
  --output <external-inventory.json>
```

The trace runs FSDP2 on a `dp_replicate=2 × fsdp=2` mesh and requires profiler
evidence for all-gather, reduce-scatter, and all-reduce before upgrading the
HSDP candidates to `CONFIRMED_CPU_GLOO_MECHANICS`. This confirms the mechanism,
not the complete reference-model fingerprint or GPU/NCCL behavior.

The extractor also emits `dense_storage_semantics`, a logical-parameter
catalog for the Llama3 debugmodel. It separates parameters before FSDP
flattening, assigns their §1.3 roles, §1.6.4.A forms, TP storage placements,
and symbolic multiplicities. Parameter and reduction dtype classes are frozen
explicitly in the candidate manifest. During this decomposition E0 added
`2·L` to §1.7 because SwiGLU `w1` and `w3` collapse to the same structural
template in every layer.
`moe_storage_semantics` applies the same logical decomposition to the router,
shared experts, and routed grouped-GEMM parameters. Dense and sparse mesh
families remain distinct, and identical `w1/w3` expert templates use the
calibrated multiplicity `2·L_moe`.
On 2026-12-31, before signing and without reading any pull request of the
study population, E0 replaced the closed list of multiplicities in §1.7 with a
sum rule: a template that collapses several occurrences carries the sum of
their multiplicities, written in one canonical form that depends only on the
total. `scripts/e0_map.py::canonical_sum` implements it and reproduces every
expression calibrated so far, including `2·L + 1` for the `D`-wide
normalization weights (five templates across both PEs). The archived map also
lists `2·L - L_moe` for the `PE_moe` TP reduce-scatter of the attention and
dense-FFN output projections; it only arises because that map uses the module
names `MoE` and `SharedExperts` as roles, which §1.3 does not define. With the
role correction of `docs/E010/INICIO-03.md` the shared experts join the same
template and its multiplicity is `2·L`, leaving 39 `PE_moe` templates.
`scripts/e0_native_reconcile.py <trace-folder> <map.json> [output.json]` checks
the corrected map against a native `PE_moe` trace; its result is
`e0-nccl-pe-moe-trace-evidence.json`. The `PE_dense` assignments still await
their own native trace. `scripts/e0_complete_map.py <map.json> <output.json>`
adds the backward and loss communications and writes the complete candidate
(`e0-fingerprint-candidate.json`, 37 and 54 templates), and
`scripts/e0_template_reconcile.py <trace-folder> <complete-map.json>` compares
every call of a schema 3 trace with it. The map applies three
protocol rules added on 2026-12-31: forks (§1.3.4), loss chunks (§1.8 Q2) and the
closed list of auxiliary communications (§1.8). The map's `in_v14` field still means "listed by v14 before the E0
amendments", so archived maps remain reproducible byte for byte.
Both storage catalogs now emit and validate the complete §1.6 tensor signature
for each logical parameter family: canonical semantic axes and expressions,
the manifest-frozen dtype class, and `tensor_class=param`. The validator rejects
unknown or repeated known axes, empty expressions, and unsupported dtype or
tensor classes. These are tensor signatures, not yet seven-field templates:
producer/consumer placements and framework transitions still require semantic
composition.
The extractor additionally emits `gradient_tensor_signatures`. Each logical
parameter family has one corresponding gradient family with the same semantic
form, role, TP component, and symbolic multiplicity; its dtype is the
manifest-frozen `grad_reduce` class and its tensor class is `grad`. This is a
provenance-preserving signature derivation only: it does not assume the
producer/consumer placement of an FSDP/HSDP reduction.
The candidate manifest also freezes the selected optimizer as fused AdamW with
AMSGrad disabled. `scripts/e0_optimizer_state_probe.py` materializes one real
optimizer step for both fp16 and bf16 parameters and requires `exp_avg` and
`exp_avg_sq` to preserve the parameter dtype and shape while `step` is a scalar
fp32 tensor. The extractor consequently emits 42
`optimizer_state_tensor_signatures`: two shaped moments plus one scalar step
for each of the 14 parameter families. These remain signature records, not
claims about FSDP/HSDP transition placements.

```text
python scripts/e0_optimizer_state_probe.py --output-root <external-directory>
```
The MoE candidate additionally freezes `moe_comm_backend=standard`, selecting
`AllToAllTokenDispatcher` at the pinned HEAD. The extractor emits five
`control_metadata_tensor_signatures` per logical MoE layer: top-k expert IDs,
the boolean routing map, expert-sorted token mapping, local and exchanged
expert counts, and the post-exchange permutation. IDs/counts are `i64`; the
routing map is `bool`. The pre-flatten top-k IDs preserve `[B,S,K]`, while
post-flatten token-slot mappings use calibrated `routed_item=B*S*K`.
`moe_routing_activation_tensor_signatures` separately records full and top-k
router scores (`f32`), reordered differentiable scores (`f32`), routed expert
inputs/outputs (manifest low precision), and the combined `[B,S,D]` output.
`dense_nonattention_activation_tensor_signatures` records the Llama embedding,
per-layer norms, attention boundary output, SwiGLU projections/product, rowwise
FFN output, final norm, and LMHead logits. It preserves the calibrated `2*L`
coefficient for the structurally identical `w1/w3` outputs. QKV projections,
head splits, positional tensors, and attention score/value forms are excluded
until their attention-specific identities are decomposed.
The dense manifest now also freezes `attn_backend=flex` and fused QKV. The
`dense_attention_activation_tensor_signatures` catalog records the fused
linear output with the phase-2 `output_feature=(H+2*Hkv)*Dh` fallback, then the
post-split query `[B,S,H,Dh]`, key/value `[B,S,Hkv,Dh]` (multiplicity `2*L`),
inner-attention output, and flattened residual form. It does not invent a
materialized attention-score tensor: FlexAttention may fuse that internal.
The first MLA audit emitted `HUELLA_NO_DERIVABLE`, which triggered the §9 E0
exception before signing. The minimal vocabulary extension adds architectural
symbols `Qn`, `Qr`, `Dv`, `Rkv` and semantic identities `kv_latent` and
`attention_feature`. Q/K/V retain `head_dim` with different expressions
(`Qn+Qr`, `Qn+Qr`, `Dv`) rather than forcing `Dh`; the compressed KV axis uses
`Rkv`, and the flattened pre-`wo` output uses `H*Dv`. The audit now reports
`MLA_VOCABULARY_SUFFICIENT`, and `moe_mla_activation_tensor_signatures` emits
14 reviewed families without `axis_opaque`.
`attention_internal_materialization_audit` closes the remaining ambiguity
without fabricating tensors: both selected PEs use FlexAttention, so QK score,
softmax/probability, and probability-value operations remain fused rather than
observable tensor families. The audit requires the reviewed dense and MLA
Q/K/V/output boundaries and reports `FUSED_INTERNAL_NOT_MATERIALIZED` as a
non-blocking result.
Before composing seven-field templates, the framework audit also corrected the
dense FSDP group. At the pinned default backend, TorchTitan defines
`fsdp=dp_shard*cp`; therefore `PE_dense` communicates over the canonical
composite group `product(dp_s,cp)` (size four), not over `dp_s` alone. `PE_moe`
has `cp=1`, so its dense FSDP group remains the simple `dp_s` axis; routed
experts remain on `efsdp`.
`dense_framework_seven_field_templates` is the first fully composed template
set. For each of the nine dense logical parameter families it emits parameter
AllGather (`OptimizerUpdate → operator`), gradient ReduceScatter
(`operator → OptimizerUpdate`) over `product(dp_s,cp)`, and the HSDP gradient
AllReduce over `dp_r`: 27 seven-field candidates total. Placements expand the
flattened FSDP product onto both `dp_s` and `cp`, preserve the reviewed TP
component, and use the first canonical semantic parameter axis as the FSDP
shard identity. They remain candidates until the complete reference footprint
and runtime-path cross-check are closed.
`moe_framework_seven_field_templates` composes the five reviewed MoE-specific
parameter families into ten more candidates. Router/shared-expert states use
the dense `dp_s` FSDP group while preserving their TP component; routed
grouped-GEMM states use `efsdp` while preserving `ep:Shard(expert)`. Each
family contributes one parameter AllGather and one gradient ReduceScatter.
`moe_common_storage_semantics` closes the former common-family omission: eleven families
cover root embedding/norm/LMHead, paired per-layer norms, five MLA parameter
families, and the single dense-FFN region. The manifest distinguishes
`Fd=1024` (dense FFN) from `F=256` (expert FFN). Together with the five
MoE-specific families, PE_moe now emits 32 FSDP seven-field candidates (16
AllGather and 16 ReduceScatter); it has no HSDP `dp_r` transition.
Pipeline is now composed rather than left symbolic. The manifest freezes `P`
as the number of virtual stages (`4` dense, `2` MoE), distinct from the two
physical PP ranks. Each PE emits one residual-activation `SendRecv` template
with multiplicity `P-1`, group `pp`, and no `pp` placement. The stage producer
is conservatively `Opaque`: the block-ending residual add is non-transparent;
the next stage begins at `attention_norm`, so the consumer is `Norm`.
The standard MoE dispatcher contributes three explicit seven-field templates
per logical layer: expert-count `AllToAll`, payload `Dispatch`, and result
`Combine`, all on `ep`. Counts move from `ep:Replicate` to
`ep:Shard(expert)` while remaining partial over `efsdp`. Routed payloads retain
`Shard(routed_item)` syntactically across Dispatch/Combine; their transition is
still observable because §1.2 changes ownership token→expert and expert→token.
Dense activation communication is now composed into six templates. TP covers
embedding ReduceScatter, the two identical Norm→ColLinear input AllGathers
(collapsed to `2*L`), the two rowwise output ReduceScatters (`2*L`), and the
final Norm→LMHead AllGather. CP contributes forward K/V AllGather and backward
activation-cotangent ReduceScatter, both `2*L`; activation cotangents remain
class `activation` under §1.6.6.
PE_moe adds eight TP activation templates: embedding and pre-LMHead boundaries,
MLA input/output for all `L` layers, dense-FFN input/output for `L_dense`, and
shared-expert input/output for `L_moe`. Router and routed-expert boundaries
remain sequence-sharded under EP and therefore introduce no additional TP
collective.
`framework_template_coverage_audit` now joins every symbolic FSDP, HSDP, and
pipeline event to at least one seven-field expansion by PE, transition, group,
and tensor class. It fails closed on an orphan event; the pinned manifest
reports `ALL_FRAMEWORK_EVENTS_EXPANDED`.
The extractor accepts the two external mesh results with repeated
`--mesh-report` arguments. It requires the exact dense and MoE axis sets,
their frozen sizes, CPU/Gloo provenance, and a confirmed collective on every
axis before reporting `CONFIRMED_CPU_GLOO_GROUPS`.
`scripts/e0_model_config_trace.py` executes each selected registry function,
applies the manifest parallelism overrides, and calls the real model config's
`update_from_config()` before any device setup. At the pinned HEAD it confirms
69 configured sharding routes for PE_dense and 107 for PE_moe. This is real
configuration-path evidence, but explicitly not tensor execution; the full
Trainer fake backend still requires a CUDA-capable PyTorch runtime.

`scripts/e0_fake_backend_validation.py` is the CUDA follow-up harness. It
requires a clean checkout at the manifest's pinned SHA, probes CUDA in the same
Python environment, constructs each PE directly from the frozen manifest, and
runs one real Trainer step with TorchTitan's `comm.mode=fake_backend`. Reports
must be written outside this checkout and are only labelled
`CONFIRMED_CUDA_FAKE_BACKEND` after the device mesh is built and training
finishes successfully for every selected PE. The harness disables CUDA Graphs
because the pinned TorchTitan SHA rejects them when pipeline parallelism is
active.

The pinned stack may instead stop after CUDA mesh/model initialization with
`BLOCKED_FAKE_BACKEND_PIPELINE_DYNAMIC_SHAPES`: PyTorch's pipeline scheduler
cannot dynamically infer stage metadata through a fake process group. This is
a known, structured partial result, not a successful training step. The harness
records it for every PE and never promotes it to `CONFIRMED_CUDA_FAKE_BACKEND`.
The observed 2026-08-18 run is summarized without local paths or stack traces
in `e0-cuda-fake-backend-evidence.json`; that record pins the SHA-256 of the
external raw report and is checked against the candidate manifest by the test
suite.

```text
python scripts/e0_fake_backend_validation.py \
  --reference-repo <pinned-torchtitan-checkout> \
  --manifest e0-manifest-candidate.json \
  --output <external-output>/e0-fake-backend.json
```

The fake backend uses one physical CUDA device while emulating the manifest
world sizes (32 for PE_dense and 8 for PE_moe). Consequently, this evidence
does **not** validate physical multi-GPU execution, NCCL collectives, bandwidth,
or communication timing, and the generated report always records
`e0_closed: false`. It is a fail-closed bridge between the existing CPU/Gloo
mechanics evidence and the still-required real multi-GPU/NCCL validation.

### Eight-GPU physical NCCL validation

`scripts/e0_nccl_validation.py` is the fail-closed physical follow-up for
`PE_moe`. It requires a clean TorchTitan checkout at the pinned SHA and exactly
eight visible CUDA devices. Before training it launches eight real processes,
binds one process to each GPU, and requires an NCCL AllReduce of rank values
`1..8` to produce exactly `36`. Only then does it execute the frozen PE_moe
configuration for one Trainer step. The report records the Planlock commit,
manifest digest, CUDA/NCCL versions, GPU UUID inventory, topology, and bounded
log tails. A successful PE_moe result still records `e0_closed: false`, because
it does not validate the 32-GPU `PE_dense` candidate.

For a fresh eight-GPU rental, clone Planlock and run the bootstrap from that
clean checkout:

```text
git clone https://github.com/lerelerele/Planlock.git
cd Planlock
bash scripts/e0_vast_bootstrap.sh
```

The bootstrap creates `~/planlock-e0-rental`, installs PyTorch nightly CUDA 13
and the pinned TorchTitan dependencies in an isolated virtual environment, and
writes the raw report under `~/planlock-e0-rental/evidence`. Both locations can
be overridden with environment variables. Start billing only after this commit
is present on `origin/main`, use an on-demand eight-GPU instance, and destroy
the rental after copying the report and its printed SHA-256 digest.

The 2026-08-18 physical run completed on eight NVIDIA GeForce RTX 4090 GPUs.
The eight-rank NCCL probe reduced rank values `1..8` to `36`, and the frozen
`PE_moe` Trainer run completed its step. The sanitized record is
`e0-nccl-pe-moe-evidence.json`; it pins the external raw report by SHA-256
`c43f9688c9d5ee7b7a2defc921c8ef1bf406f79c691ef0f924fc3f778d28cf35`.
This confirms physical NCCL execution for `PE_moe`, but not the 32-GPU
`PE_dense` candidate, so `e0_closed` remains `false`.

### Thirty-two-GPU multi-node PE_dense validation

`scripts/e0_dense_multinode_validation.py` is the fail-closed physical
follow-up for `PE_dense`. It requires a uniform multi-node layout totaling
exactly 32 visible CUDA devices (for example 4 nodes x 8 GPUs or 8 x 4), a
private address for node 0 reachable from every node, and
the same clean Planlock and pinned TorchTitan checkouts everywhere. It first
runs a 32-rank NCCL probe, gathers hostname/GPU UUID metadata for every rank,
and requires the reduction of rank values `1..32` to equal `528`. Only after
that probe succeeds does it run one frozen `PE_dense` Trainer step.

The validator also verifies `e0-nccl-pe-moe-evidence.json` against the same
manifest digest and reference SHA. When the new physical `PE_dense` run
succeeds and the prior physical `PE_moe` evidence is valid, it sets
`both_pes_physical_nccl_validated: true`. It deliberately leaves
`e0_closed: false`: §8.3.3 additionally requires the complete reference
fingerprints and all four E6 results. Only node 0 writes the final report;
worker nodes return their local status without creating competing artifacts.

Before starting billable nodes, make this commit available on every node. The
cluster must permit private TCP traffic to the rendezvous port (default
`29500`) and NCCL traffic between nodes. Prefer the provider's private
high-speed interface; do not expose the rendezvous port to the public Internet.

On every node, clone the same Planlock commit and start the bootstrap at
approximately the same time. Use the private address of node 0, assign each
node one unique rank, and pass the same uniform node/GPU counts everywhere:

```text
git clone https://github.com/lerelerele/Planlock.git
cd Planlock

export NNODES=4
export NPROC_PER_NODE=8
export MASTER_ADDR=<private-address-of-node-0>
export MASTER_PORT=29500
export NODE_RANK=<0-or-1-or-2-or-3>
export NETWORK_INTERFACE=<private-network-interface>
bash scripts/e0_dense_multinode_bootstrap.sh
```

`NETWORK_INTERFACE` is optional when the provider configures NCCL routing
correctly. The bootstrap uses a separate node-local work directory per rank,
installs the pinned runtime, and joins two distinct rendezvous sessions: one
for the NCCL probe and one for training. On node 0 the resulting raw report is
written to:

```text
~/planlock-e0-dense-evidence/e0-nccl-pe-dense.json
```

Copy that report and verify its printed SHA-256 before destroying the rented
nodes. A missing rank, wrong GPU count, failed AllReduce, failed Trainer step,
dirty checkout, mismatched manifest, or invalid prior `PE_moe` evidence leaves
E0 open and returns a nonzero status.

The 2026-08-20 physical run used eight distinct hosts with four NVIDIA RTX PRO
4500 Blackwell GPUs each. All 32 UUIDs were unique, the NCCL reduction of rank
values `1..32` produced the expected value `528`, and the frozen `PE_dense`
Trainer step completed. The sanitized record is
`e0-nccl-pe-dense-evidence.json`; it pins the external raw report by SHA-256
`29d489668016b6f7afa4b092ded046d885fa9ef5a18ecffdf24d0617ef161cf5`.
Together with the prior physical `PE_moe` record, this sets
`both_pes_physical_nccl_validated: true`; E0 remains open pending complete
reference fingerprints and the four E6 calculations required by §8.3.3.

The checked-in evidence files are sanitized summaries. The raw reports and log
tails are not published because they contain provider-specific host, network,
and workload identifiers. Their SHA-256 values are integrity commitments, not
availability guarantees: a third party cannot independently reproduce their
contents from a digest alone. Claims intended for public verification must
therefore be supported by the sanitized records and validators in this
repository; access to a raw artifact must not be assumed.

Typical workflow:

```text
python scripts/population.py --repo <torchtitan> --out-root <external-output>
python scripts/sample.py --out-root <external-output>
python scripts/anchor.py --out-root <external-output>
python scripts/make_pairs.py --repo <torchtitan> --out-root <external-output>
```

The `sealed/` directory contains the deblinding maps and must remain private
until the blind review is complete. Do not copy it into this repository or
publish it alongside the blinded pairs.

## E0.10 process groups on Windows

The [Windows A1 replay](docs/E010/A1-Windows.md) compares the registered
eight-rank Gloo run against the original E0.10 vocabulary archive. Run
`python scripts/e0_vocab_replay.py <run> <reference>` for each saved round.
The reference can be the original structural ZIP or its vocabulary subset.
This check does not require PyTorch and cannot qualify a native NCCL trace.

## Native collective trace

The launcher in `scripts/e0_native_trace.py` runs the pinned TorchTitan trainer
for one step by default. It records Python calls to instrumented process-group
methods and functional operators. A compiler or a C++ path can bypass these
hooks. This is a logical call log. It does not measure wire traffic, timings
or peak memory.

Use a clean Linux checkout of the reviewed branch. Start with one node with
eight visible NVIDIA GPUs for PE_moe. The first command checks the dependencies
and devices, then runs a local NCCL AllReduce. Each of the eight workers must
see 36. It does not run the trainer. The second command repeats this check
and launches training. Use the second command alone for a single attempt.

~~~sh
PE=PE_moe PREFLIGHT_ONLY=1 bash scripts/e0_native_trace_bootstrap.sh
PE=PE_moe bash scripts/e0_native_trace_bootstrap.sh
~~~

The default PyTorch requirement is `torch==2.16.0`. Use `TORCH_SPEC` and
`TORCH_INDEX_URL` together to select another compatible CUDA build. The
bootstrap constrains tokenizers to the 0.x API and runs pip check. It uses
a new directory for each attempt, keeps the launch and worker logs and
creates a tar.gz archive. Copy the file off the node before releasing it.
Inspect logs for paths and hostnames before sharing. A preflight exit of zero
only verifies local devices and a short local collective. Distributed
training, FlexAttention compilation, memory use and convergence remain to
be tested.

### Imagen Docker para Vast

La instalación de PyTorch 2.16.0 (CUDA 13.2) y de las dependencias de
TorchTitan puede tardar decenas de minutos con la GPU ya en facturación.
La imagen `ghcr.io/lerelerele/planlock-e0-trace` parte de
`vastai/pytorch:cuda-13.2.1-auto` y deja preparado el mismo entorno que
construye `scripts/e0_native_trace_bootstrap.sh`: Python 3.12 del sistema,
`torch==2.16.0` desde `https://pypi.org/simple` (queda `2.16.0+cu132`),
TorchTitan en `9a711521ac2973fe230a3f38efc6aedfc7d1f9c6` y las mismas
restricciones de tokenizers. No incluye el checkout de Planlock ni secretos.
El lanzador reutiliza `/opt/planlock-e0` si está presente, comprueba la
versión de torch, el commit de TorchTitan y `pip check`, y se detiene si
algo no coincide. Sin esa imagen el bootstrap se comporta como antes.

Publicar la imagen:

1. En GitHub, ejecutar el workflow `e0-trace-image` (`workflow_dispatch`)
   o esperar a un push que cambie el Dockerfile o el bootstrap.
2. Las etiquetas publicadas son el SHA del commit y el nombre de la rama,
   por ejemplo `ghcr.io/lerelerele/planlock-e0-trace:claude-nice-allen-k0arhm`.
3. El paquete de GHCR nace privado. Hay que hacerlo público una vez, o
   rellenar en la plantilla de Vast el usuario y un token de lectura del
   registro (`-u USUARIO -p TOKEN ghcr.io`).

Si el runner de GitHub se queda sin disco (la imagen base ocupa unos 32 GB
ya descomprimida), construirla en una instancia barata de Vast, CPU o 1 GPU,
con al menos 80 GB de disco:

```text
git clone -b <rama> https://github.com/lerelerele/Planlock.git
cd Planlock
docker build -t ghcr.io/lerelerele/planlock-e0-trace:<rama> docker/e0-trace
echo "$GHCR_TOKEN" | docker login ghcr.io -u <usuario> --password-stdin
docker push ghcr.io/lerelerele/planlock-e0-trace:<rama>
```

Plantilla de Vast:

- Imagen: `ghcr.io/lerelerele/planlock-e0-trace:<etiqueta>`
- Modo de arranque: Jupyter + SSH
- Disco: 80 GB como mínimo
- No añadir puertos inválidos. Un valor como `-p 72299:72299` supera 65535
  y no es un puerto TCP. Jupyter y SSH ya publican 8080 y 22.

En el nodo, clonar la rama revisada y lanzar primero la comprobación previa:

```text
git clone -b claude/nice-allen-k0arhm https://github.com/lerelerele/Planlock.git
cd Planlock
PE=PE_moe PREFLIGHT_ONLY=1 bash scripts/e0_native_trace_bootstrap.sh
```

Si `probe-node0.txt` muestra `sum=36`, lanzar el paso real:

```text
PE=PE_moe bash scripts/e0_native_trace_bootstrap.sh
```

Copiar el `.tar.gz` antes de liberar la máquina.

For PE_dense the frozen configuration requires 32 GPUs. For example, on
eight nodes with four GPUs each, set the same new RUN_ID on every node to
prevent mixing attempts. Start with node 0. Set NODE_RANK from 0 to 7 and
MASTER_ADDR to the private address of node 0. Local collective probes run
independently on each node.

~~~sh
PE=PE_dense NNODES=8 NODE_RANK="$k" MASTER_ADDR="$host" RUN_ID="$job" \
  bash scripts/e0_native_trace_bootstrap.sh
~~~

Extract each archive separately. For multiple nodes, copy the distinct
`run-node*.json` and `rank*.json` files from one attempt into an empty
directory. Audit the single-node directory or the merged directory with

~~~sh
python scripts/e0_native_trace.py --audit /path/to/trace
~~~

The offline audit needs Python only. Schema 3 adds module, placement, parameter and pipeline-edge context, and the
audit rejects a trace without it. Schema 2 remains valid but cannot feed
`scripts/e0_template_reconcile.py`. Both schemas tie each node's file inventory
to its job and checks the manifest, pinned source, device metadata, completion
on every rank, step coverage, group membership, tensor metadata and collective
order. It compares point-to-point payload counts within the group and permits
unequal all-to-all splits. The stored checksums detect file changes relative to
the launch inventory. They are not independent attestation of the machine.
Earlier schema 1 traces lack these checks and cannot qualify. Only a native
result with status `NATIVE_NCCL_TRACE_COMPLETE`, no problems and no unknown
or unlabelled calls can be used for reconciliation. The status does not
reconcile seven fields, compute E6 or close E0.

`--cpu-smoke-test` rehearses the same path with CPU processes and Gloo. It
replaces the FlexAttention kernel, makes FSDP divide locally instead of using a
premultiplied sum, and shortens the sequence to 256 tokens, so its status is
`CPU_SMOKE_TEST_ONLY` and it is never evidence. On 2026-12-31 the `PE_moe`
rehearsal (Linux, PyTorch 2.16.0, eight processes) completed one step with
6,156 recorded calls, 5,608 of them inside the step, none unresolved and none
in an unlabelled group. With `--dispatch-check`, a dispatch-mode observer saw
an ordered subset of those calls on every rank. It cannot see collectives that
DTensor issues from its own dispatch handler or that run in the backward of
functional collectives, so earlier dispatch-mode counts are lower bounds.
`PE_dense` was rehearsed only at half size (`dp_replicate=1`, 16 processes),
which is not the frozen PE, and without the cross-check, because its mask
builder requires `torch.compile`.

When E0 is closed:

1. record the final SHA-256 digest of `preregistro-huella-estructural-v14.md`;
2. record the final Git commit containing that exact document;
3. create an annotated, signed tag named `prereg-v14`;
4. publish the tag and digest together with the study record.

Until those steps happen, the repository must not claim that v14 is signed or
frozen.
