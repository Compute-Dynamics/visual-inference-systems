![Visual Inference Systems banner](docs/assets/readme-banner-orange.png)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-9D3A17)](pyproject.toml)
[![Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon-9D3A17)](#quick-start)
[![MLX-VLM 0.8.4](https://img.shields.io/badge/Runtime-MLX--VLM%200.8.4-9D3A17)](#benchmark-results)
[![Benchmark results](https://img.shields.io/badge/Benchmarks-EXP--001%20%7C%20EXP--002-9D3A17)](#experiments)

| **[Quick start](#quick-start)** | [Key results](#key-results) | [Experiments](#experiments) | [Repository layout](#repository-layout) | [Roadmap](#roadmap) |
| --- | --- | --- | --- | --- |


A benchmark for multimodal inference on Apple Silicon. Given an image and a text instruction, it measures whether Molmo3 points at the requested object, how long inference takes, and how much memory it uses.

**Research question.** How do inference settings affect spatial accuracy, latency, and memory use on Apple Silicon?

**Objective.** Establish a reproducible baseline for Molmo3 on MLX-VLM, then compare inference settings on the same annotated workload.

## When to use this repository

- Check whether a model can point to an object in an image using a reference mask.
- Measure latency and memory across repeated calls on identical input.
- Inspect and regenerate benchmark figures from raw request traces.

## Key results

| Result | Context |
| --- | --- |
| 300 of 300 points inside the target mask | One synthetic image and one prompt repeated across three processes |
| 2,599 to 2,619 ms median latency | 100 measured calls per process on Apple M3 Pro |
| 2,739 to 3,042 ms p95 latency | The third process had more slow calls |
| 3.70 GiB active MLX memory after each call | Peak MLX memory per call ranged from 5.17 to 5.20 GiB |

## Quick start

Use Python 3.12 and `uv`. Running the baseline requires Apple Silicon with Metal access. The first run downloads the model if the checkpoint is absent from the local cache.

Run EXP-001 to print the result as JSON and write `outputs/scene.annotated.png`.

```bash
uv run --locked main.py
```

Run the reference-mask tests.

```bash
uv run --locked python -m unittest -v test_evaluation
```

Regenerate the EXP-002 summary and figures from the saved traces. This command runs without model inference.

```bash
uv run --group analysis --locked plot_runtime_stability.py
```

## What the benchmark measures

Spatial grounding links a text instruction to a location in an image. In the baseline, Molmo3 receives a synthetic scene and the instruction `Locate the red cube in the image.` The adapter decodes the model's grounding output into an `(x, y)` point in the original image, with the origin at the top left.

| Measure | How the experiment measures it |
| --- | --- |
| Spatial accuracy | Check whether the point falls inside the target's reference mask. Track missing points and compare repeated predictions with the baseline point. |
| Inference latency | Measure wall time inside `mlx_vlm.generate`. The timer includes image preprocessing, prefill, and generation. Model loading, prompt formatting, spatial decoding, and scoring are outside the timed interval. |
| Memory use | Read MLX active memory before and after each request, reset and read the MLX peak per request, and sample the process's resident set size (RSS) before and after each request. |

## Experiments

### Level 1 — Characterization

| Experiment | Scientific question | Status | Results |
| --- | --- | --- | --- |
| EXP-001 · Spatial Grounding Baseline | Does the model return a decodable point inside the target mask? | Complete on the synthetic scene | [Annotated result](outputs/scene.annotated.png) |
| EXP-002 · Runtime Stability | How do latency, memory, and the predicted point vary across repeated calls on identical input? | Complete on the synthetic scene | [Read the results](docs/exp-002/README.md#results) |
| EXP-003 · Scene Complexity | How do added distractors affect point accuracy and inference cost? | Complete on synthetic scenes | [Read the results](docs/exp-003/README.md#results) |

## Benchmark results

Both experiments use `VisualInference/Molmo3-4B-MLX-4bit` at revision `9cb5e06ca7e0e2cf0fadf5d621142ccaffe6fab1`, with MLX-VLM 0.8.4 and MLX 0.32.5.

### Spatial grounding baseline

On the [640 × 480 synthetic scene](data/synthetic/scene.png), Molmo3 returned **(151.30, 293.48) px**. The point falls within the red cube's reference mask. The [annotated result](outputs/scene.annotated.png) shows the point and the mask overlay.

### Runtime stability

EXP-002 repeats the same scene and prompt in **three independent processes on an Apple M3 Pro**. Each process loads the model once, creates a fresh generation cache for each call, and records one warm-up call followed by 100 measured calls. The [pilot and measurement protocol](outputs/exp-002/protocol.json) gives the reason for the warm-up choice.

| Session | Measured calls | Median | p95 | Maximum | Median jitter |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 100 | 2,599 ms | 2,740 ms | 2,847 ms | 16 ms |
| 2 | 100 | 2,619 ms | 2,739 ms | 2,827 ms | 15 ms |
| 3 | 100 | 2,603 ms | 3,042 ms | 3,267 ms | 29 ms |

Percentiles use linear interpolation. Jitter is the absolute latency difference between consecutive measured calls, with 99 differences per session. All 300 calls succeeded and returned the same point as EXP-001. All 300 points were inside the mask.

![Latency by request for three sessions, with the warm-up shaded](outputs/exp-002/latency-by-call.png)

The chronological view shows when the third session slows down. Its longest call occurs mid-session, and several other slow calls cluster near the end. The [cumulative latency distribution](outputs/exp-002/latency-ecdf.png) shows how those calls raise the p95 while leaving the median close to the other sessions.

MLX active memory returned to 3.70 GiB after each measured call. The per-call MLX peak ranged from 5.17 to 5.20 GiB. Process RSS after a call ranged from 0.83 to 3.03 GiB across sessions. System swap use rose during the experiment. The [memory and point consistency figure](outputs/exp-002/memory-and-point.png) plots these memory measures separately and shows the zero-pixel difference from EXP-001.

The [session 1 trace](outputs/exp-002/session-1.jsonl), [session 2 trace](outputs/exp-002/session-2.jsonl), and [session 3 trace](outputs/exp-002/session-3.jsonl) include the warm-up calls. The results characterize one input on one machine. A repeatable upper latency tail and the trade-off between accuracy, latency, and memory remain open research questions.

## Repository layout

```text
main.py                      EXP-001 entry point
molmo3.py                    Model loading, inference timing, and point decoding
evaluation.py                Reference mask, spatial verdict, and annotation
runtime_stability.py         EXP-002 per-process trace collection
plot_runtime_stability.py    EXP-002 trace validation, summary, and figures
test_evaluation.py           Spatial verdict tests
data/
    synthetic/               Red cube scene
    satellite_building/      Public aerial image and reference mask
outputs/
    scene.annotated.png      EXP-001 result
    exp-002/                 Protocol, traces, metadata, summary, and figures
```

The aerial example comes from the validation split of `merve/satellite-building-segmentation`, image ID 23 and annotation ID 189. The [photo](data/satellite_building/building.jpg) and [reference mask](data/satellite_building/building-mask.png) are available locally. This example is pending evaluation. [Hugging Face dataset](https://huggingface.co/datasets/merve/satellite-building-segmentation)

## Roadmap

1. Run the baseline on the annotated aerial image.
2. Repeat the stability measurement with lower system memory pressure to check whether the slower tail recurs.
3. Vary one inference setting at a time and measure the effect on spatial accuracy, latency, and memory.

Latency and memory budgets, and spatial acceptance thresholds, remain open decisions.
