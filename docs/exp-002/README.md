# EXP-002 · Runtime Stability

**Research question.** How do latency, memory, and the predicted point vary when Molmo3 processes the same image and prompt repeatedly?

Median latency stayed near 2.6 seconds in all three sessions, while the third session's p95 rose to 3.04 seconds. Active MLX memory returned to the same level after every call, while process RSS differed across sessions. All 300 measured calls returned the same point, and the point fell inside the red cube's reference mask each time.

## Protocol

Three independent processes ran on an Apple M3 Pro with 18 GiB of unified memory. Each process loaded Molmo3 once and used a fresh generation cache for each call. Each session recorded one warm-up call and 100 measured calls on the same [640 × 480 synthetic image](../../data/synthetic/scene.png), with the prompt `Locate the red cube in the image.`

The first pilot call took 3,185 ms. The next 11 took 2,561 to 2,863 ms. The [frozen protocol](../../outputs/exp-002/protocol.json) therefore specifies one warm-up call per process. The traces retain those calls, and the table below uses the 100 measured calls per session.

The timer starts just before `mlx_vlm.generate` and stops when the call returns. It includes image preprocessing, prefill, and generation. Model loading, prompt formatting, spatial decoding, and scoring take place outside the timed interval. The run uses `VisualInference/Molmo3-4B-MLX-4bit` at revision `9cb5e06ca7e0e2cf0fadf5d621142ccaffe6fab1`, MLX-VLM 0.8.4, and MLX 0.32.5.

## Results

### Latency

| Session | Measured calls | Median (ms) | p95 (ms) | Maximum (ms) | Median jitter (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 100 | 2,599 | 2,740 | 2,847 | 16 |
| 2 | 100 | 2,619 | 2,739 | 2,827 | 15 |
| 3 | 100 | 2,603 | 3,042 | 3,267 | 29 |

All 300 measured calls succeeded. The p95 uses linear interpolation. Jitter is the absolute latency change between successive measured calls, with 99 differences per session.

![Cumulative latency distribution for the three sessions, with median and p95 markers](../../outputs/exp-002/latency-ecdf.png)

*Figure 1. Compare the circles at the median and the diamonds at the p95. The median markers sit near 2,600 ms, while session 3's p95 is about 302 ms higher than session 1's.*

The cumulative distribution comes first because it shows the gap at p95 alongside the similar medians. The chronological chart locates the slow calls within the session.

![Per-call latency for three sessions, with the warm-up shaded](../../outputs/exp-002/latency-by-call.png)

*Figure 2. Read left to right in call order. The shaded region is the warm-up. Session 3 peaks at call 47 and has another cluster of slower calls late in the session.*

### Memory and point consistency

MLX active memory measures the bytes in use by MLX allocations. It returned to **3.70 GiB** after every measured call. The per-call **MLX peak** is the highest tracked allocation level since the counter reset before that call. It ranged from **5.17 to 5.20 GiB**. **Process RSS** measures resident memory reported by macOS. RSS after a measured call ranged from **0.83 to 3.03 GiB** across processes.

- **Repeatability.** All 300 calls returned **(151.30, 293.48) px**, with zero displacement from the EXP-001 point and zero missing points.
- **Spatial accuracy.** All 300 points fell inside the red cube's reference mask. [Annotated EXP-001 image](../../outputs/scene.annotated.png)

![Active and peak MLX memory, process RSS, and distance from the baseline point by call](../../outputs/exp-002/memory-and-point.png)

*Figure 3. Compare the overlapping active MLX curves with the separate RSS bands. The distance panel stays at zero pixels for all three sessions.*

System swap use rose during all three sessions. These measurements cover one image and one prompt on one machine. The cause of the slower tail remains open, as do the acceptance thresholds for latency, memory, and spatial error.

## Reproduce the figures

Run this command from the repository root. It regenerates the figures and the summary from the saved traces without model inference.

```bash
uv run --group analysis --locked plot_runtime_stability.py
```

[Session 1 trace](../../outputs/exp-002/session-1.jsonl) · [Session 2 trace](../../outputs/exp-002/session-2.jsonl) · [Session 3 trace](../../outputs/exp-002/session-3.jsonl) · [Pilot trace](../../outputs/exp-002/pilot.jsonl) · [JSON summary and session metadata](../../outputs/exp-002/summary.json)
