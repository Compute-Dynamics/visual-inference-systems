# EXP-003 · Scene Complexity

**Research question.** How does adding visible distractors affect Molmo3's ability to point at a red cube, and what happens to inference cost?

**Result.** Every measured call pointed inside the target mask, from 1 to 32 objects. Median latency and peak MLX memory stayed close across conditions. The p95 was higher at 16 and 32 objects in this run.

## Protocol

The pilot compares one target cube with the same target surrounded by 31 distractors. Both 512 × 512 images contain the exact same 2,300 target pixels. Both calls return a point in the target mask, 752 visual prompt tokens, and 16 generated tokens. The MLX peak counter resets to zero before each call, and the generation stream exposes the first token.

<table>
  <tr>
    <th>1 object: target only</th>
    <th>32 objects: target and 31 distractors</th>
  </tr>
  <tr>
    <td><a href="../../data/exp-003/pilot/family-00-objects-01.png"><img src="../../data/exp-003/pilot/family-00-objects-01.png" width="360" alt="One red cube alone on a white background"></a></td>
    <td><a href="../../data/exp-003/pilot/family-00-objects-32.png"><img src="../../data/exp-003/pilot/family-00-objects-32.png" width="360" alt="The same red cube in the top-right corner among 31 cubes of other colors"></a></td>
  </tr>
</table>

[Pilot trace](../../outputs/exp-003/pilot.jsonl)

The full experiment uses 30 families with 1, 2, 4, 8, 16, and 32 objects including the target. Each family keeps its target position while adding distractors to the same perspective view. Cube dimensions, camera, lighting, and the 512 × 512 resolution stay fixed. A segmentation render labels the target as 1, distractors as 2 through 32 when present, and background as 0. Every target mask matches its one-object control pixel for pixel. [Frozen protocol](../../outputs/exp-003/protocol.json) · [Scene manifest](../../data/exp-003/scenes/manifest.json)

Molmo3 uses the same checkpoint as EXP-002, the exact prompt `Locate the red cube.`, temperature 0, and a 256-token limit. One process loads the model once, runs one warm-up, and processes the 180 images once each in a seeded random order. Each call uses a fresh generation cache. Each trace records the raw output, point, outcome, and runtime measurements.

- **Grounding.** A point is classified as target, distractor, background, outside the image, or missing. Runtime errors are counted separately. Distance is zero inside the mask. For a finite point outside it, distance is measured to the nearest target pixel center. Missing points and runtime errors contribute to outcome counts.
- **Inference.** The latency timer covers entry to return of `mlx_vlm.generate`, the EXP-002 boundary. Time to first token starts at generation entry and ends at the first token yielded to Python. Visual prompt tokens count actual prepared IDs matching the model's vision-token set, including delimiters. Patch tokens and generated tokens are also tracked separately. Peak MLX memory uses a reset before each call.
- **Analysis.** Per-level summaries use linear percentiles. Paired effects compare each scene with its one-object control. Intervals use 10,000 bootstrap resamples of whole families. Rate differences use the mean within-family difference. Numeric effects use the median within-family difference over complete pairs.

## Results

| Objects | Target hits | Distractor hits | Distance median (px) | Latency median (ms) | Latency p95 (ms) | TTFT median (ms) | Paired latency change and 95% CI (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 30/30 | 0 | 0.0 | 2,562.1 | 2,603.8 | 1,994.7 | Reference |
| 2 | 30/30 | 0 | 0.0 | 2,547.0 | 2,611.1 | 1,987.3 | -6.6 [-37.2, +19.2] |
| 4 | 30/30 | 0 | 0.0 | 2,521.0 | 2,600.7 | 1,974.0 | -20.2 [-51.2, +6.0] |
| 8 | 30/30 | 0 | 0.0 | 2,541.4 | 2,619.8 | 1,977.4 | -3.1 [-23.8, +15.2] |
| 16 | 30/30 | 0 | 0.0 | 2,547.7 | 2,658.6 | 1,979.7 | -0.8 [-42.6, +20.5] |
| 32 | 30/30 | 0 | 0.0 | 2,537.1 | 2,659.5 | 1,981.5 | -8.1 [-23.8, +22.6] |

### Spatial grounding

All 180 calls produced a decodable point inside the mask. There were zero distractor hits, background hits, out-of-frame points, missing predictions, and runtime errors. Distance was 0 px in all 30 cases per level. Paired hit-rate and mask-distance intervals collapse to zero because the recorded differences are all zero.

![Target hits, distractor hits, and distance to the target mask by object count](../../outputs/exp-003/grounding.png)

*Figure 1. Target hit rates stay at 100%, distractor hits stay at zero, and paired hit-rate differences and distances stay at zero.*

### Inference cost

Each measured call used 752 visual prompt tokens, including 725 patch tokens, and generated 16 tokens. Median per-call MLX peak was 5.197 GiB at every level. The observed per-call range was about 5.165 to 5.197 GiB. Median latency ranged from 2,521 to 2,562 ms. All paired median latency intervals include zero. The p95 was about 56 ms higher at 32 objects than at one object. That tail difference is descriptive for this run with 30 calls per level.

![Latency, first-token latency, MLX memory, token counts, and paired latency intervals](../../outputs/exp-003/inference-cost.png)

*Figure 2. Compare the stable token lengths and MLX peak with the higher p95 at 16 and 32 objects. The paired median intervals cross zero.*

### Limits

The 180 renders include 168 distinct RGB images, with 19 distinct one-object controls. Families can reuse a target placement while drawing different distractors. The target stays unobscured and is the only red object. These scenes leave open what happens with similar-colored distractors, occlusion, or photos. The Mac ran on battery and system swap use rose from 19,821 to 20,914 MiB. Practical accuracy and latency thresholds remain open.

## Reproduce the analysis

From the repository root, regenerate both figures and the summary from the saved trace.

```bash
uv run --group analysis --locked plot_scene_complexity.py
```

The [MuJoCo generator](../../scene_complexity.py) can regenerate the scenes with `uv run --locked scene_complexity.py`. Use `--pilot` for the two pilot images. The [inference runner](../../run_scene_complexity.py) creates each JSONL trace exclusively. To repeat inference, use a fresh copy without the existing EXP-003 JSONL files.

[Measured trace](../../outputs/exp-003/measured.jsonl) · [Run metadata](../../outputs/exp-003/measured-metadata.json) · [Summary and paired intervals](../../outputs/exp-003/summary.json)
