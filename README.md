# Planlock

[![Tests](https://github.com/lerelerele/Planlock/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/lerelerele/Planlock/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[Guía en español](INFERENCIA.md) · [Model advisor](ADVISOR.md) · [Training research](TRAINING.md)

**Hardware-aware AI optimization, from model inference to distributed training.**

Planlock helps find an efficient way to execute a model using the hardware available and investigates communication regressions in distributed training. Its long-term goal is to support personal computers, workstations and data centers through a common workflow of planning, measurement and validation.

The inference preview splits local GGUF model weights between GPU and system memory, benchmarks feasible placements and remembers which worked best. For supported GPT-OSS models, it can also load experts from disk on demand.

```console
planlock gpt-oss:20b
```

With the model available locally, this one command shows the selected placement, time to first token and generation speed, then asks whether to start a session.

| What you want to do | What is available |
| --- | --- |
| [Run a model locally](#planlock-inference) | **Planlock Inference** is a working preview. The CLI measures placements and launches the best one it tested that still fits. |
| [Investigate a distributed training run](#planlock-training) | **Planlock Training** provides research scripts for studying communication between GPUs. Automatic regression checks for pull requests are still under evaluation. |

## Planlock Inference

The optional [llmfit advisor](ADVISOR.md) adds hardware diagnostics, model recommendations,
catalog comparisons, hardware simulations and read-only cluster planning. It can guide
the placement candidates for recognized local GGUF artifacts, while Planlock selects only
from measured, feasible configurations. External predictions remain separate from benchmarks.

```console
planlock doctor
planlock recommend --coding
planlock upgrade --ram 128 --models openai/gpt-oss-120b
```

### Get started

You need Python 3.10 or later, a compatible llama.cpp `llama-server` and a single-file GGUF text model. The repository includes no model weights.

```sh
git clone https://github.com/lerelerele/Planlock.git
cd Planlock
python -m pip install .
```

On Windows x64, you can also open [Abrir-Planlock.cmd](Abrir-Planlock.cmd) in the checkout to use the command without installing the Python package. Run `planlock --setup` to install the pinned Vulkan engine if needed. Elsewhere, put a compatible `llama-server` on your `PATH` or set `PLANLOCK_SERVER` to its executable.

```console
planlock --list
planlock ./model.gguf
```

Replace `./model.gguf` with a local path or use an exact name from `--list`. Planlock discovers compatible model files through local Ollama manifests and `PLANLOCK_MODELS`. Listing a file does not establish that the engine can load it. Use `--pull` with an explicit tag to request a missing model through Ollama.

### What gets measured

Planlock estimates memory requirements, checks what the engine actually loaded, then compares up to two valid placements by default. Each gets one warm-up and two timed 16-token numeric completions with a 2,048-token context. Planlock checks that the control outputs match across placements and ranks them by median response time after loading.

| Command | Use it to |
| --- | --- |
| `planlock gpt-oss:120b --plan` | Preview the memory estimates without loading model weights. |
| `planlock gpt-oss:20b --bench --json` | Read a saved benchmark or measure a new one and export JSON. |
| `planlock gpt-oss:20b --refresh --rounds 5` | Repeat calibration with five timed runs per placement. |
| `planlock gpt-oss:20b --metric generation` | Favor generation speed over total response time. |

Profiles stay local. The model, detected hardware, engine, available driver information and benchmark settings determine which profile to use. Planlock checks free memory again before launch. Profiles contain performance measurements and hashes of control outputs. Your questions and answers stay out of the profile.

### Why test more than one placement?

On Windows with a **16 GB RTX 5080, 32 GB of RAM and llama.cpp Vulkan b13815**, Qwen2.5 Coder 32B Instruct ran faster with 39 layers on the GPU than with 47. Reversing the test order gave the same ranking.

| GPU layers | First run, tokens/s | Reversed order, tokens/s | First run, median response |
| ---: | ---: | ---: | ---: |
| **39** | **3.58** | **3.52** | **5.28 s** |
| 47 | 2.87 | 2.95 | 6.55 s |

On the same machine, GPT-OSS 120B used a 10 GiB GPU expert cache, a 10 GiB host cache and direct disk reads. It generated **3.70 tokens/s** with **14.63 s to first token** after loading. The initial load took 46.7 s.

Additional local measurements from the December 31, 2026 calibration:

| Model | Selected generation speed |
| --- | ---: |
| Qwen3.5 4B (text-only compatibility copy) | 200.95 tokens/s |
| GPT-OSS 20B | 174.80 tokens/s |
| Qwen2.5 Coder 14B | 85.99 tokens/s |
| GPT-OSS 120B | 3.70 tokens/s |
| Qwen2.5 Coder 32B Instruct | 3.58 tokens/s |

These short tests illustrate the choice on one machine. Chat quality, long contexts and concurrent requests need separate tests. Multi-GPU inference is experimental. Inference on DGX Spark and data-center hardware still needs validation.

See the [GPT-OSS memory-tiering pilot](experiments/E019/README.md) for reproduction instructions and the [E0.22 experiment](experiments/E022/README.md) for an example of a candidate optimization rejected after measurement. The figures above are indicative local measurements; independent reproduction and comparisons against competing engines remain future work.

## Planlock Training

A change to a training step can add an expensive collective operation even when the loss looks normal. The research scripts in [scripts/](scripts/) examine how TorchTitan distributes work and moves tensors. The study asks whether a structural fingerprint can identify communication regressions while tolerating harmless refactors.

### Status and validation

The project records physical NCCL probes and a training step for [an 8-GPU mixture-of-experts configuration](e0-nccl-pe-moe-evidence.json) and [a 32-GPU dense configuration](e0-nccl-pe-dense-evidence.json). These runs establish that the reference setups executed. The reliability of the proposed regression detector remains an open question.

In the ongoing [training research PR #8](https://github.com/lerelerele/Planlock/pull/8), a subsequent native trace on eight RTX 5080 GPUs recorded 6,336 calls with every group identified. The [template reconciliation report](https://github.com/lerelerele/Planlock/blob/7eb4463a1c487bbb94b0d2ee55da7ccf65de0844/e0-nccl-pe-moe-template-evidence.json) covers all 54 MoE templates through 51 distinct comparison keys. Roles and some placements are inferred, and the equivalent native dense trace on 32 GPUs is outstanding. The four E6 coverage ratios reported in the [research notes](https://github.com/lerelerele/Planlock/blob/7eb4463a1c487bbb94b0d2ee55da7ccf65de0844/docs/E0-pendientes.md) are provisional.

**E0 is still open.** The training lockfile, training CLI and automated CI gate are proposals. The current `planlock` command runs inference. See the [training design](TRAINING.md), [draft study protocol](preregistro-huella-estructural-v14.md) and [reproduction instructions](REPRODUCIBILITY.md).

## Roadmap

| Area | Next steps |
| --- | --- |
| Training | Complete native dense validation, finish E0/E6, and test fingerprint stability in the blinded study before any automated regression gate. |
| Inference | Qualify more model families, quantization formats, engines and operating systems; validate multi-GPU and unified-memory machines. |
| Benchmark | Compare with current engine defaults and competing runtimes; extend measurements to real chat, longer contexts, concurrent requests, memory, energy and cost. |
| Deployment | Support portable installation, a stable API and repeatable configurations on desktops, workstations and servers. |
| Cluster | Investigate placement across heterogeneous nodes and network links after single-node validation. |

These are development goals. Availability and compatibility depend on the specific model, engine and hardware.

## Tests and license

Run `python -m pytest -q` with pytest installed. The [inference CLI tests](tests/test_inference_cli.py) run offline without a GPU or model weights. Some training tests require additional dependencies.

Planlock is licensed under [Apache 2.0](LICENSE). See the [TorchTitan license](TorchTitan-LICENSE.txt) for the corresponding third-party material.
