"""Validate the EXP-003 traces and regenerate the statistics and two figures."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from scene_complexity import BOOTSTRAP_SEED, DATA, LEVELS, ORDER_SEED, OUTPUT, ROOT

OUTCOMES = ("target", "distractor", "background", "outside_image", "missing_point", "runtime_error")
METRICS = ("distance_px", "latency_ms", "ttft_ms", "mlx_peak_bytes",
           "visual_tokens", "image_patch_tokens", "prompt_tokens", "generation_tokens")


def read_json(path: Path):
    return json.loads(path.read_text())


def validate() -> tuple[list[dict], int]:
    protocol = read_json(OUTPUT / "protocol.json")
    rows = [json.loads(line) for line in (OUTPUT / "measured.jsonl").read_text().splitlines()]
    manifest = read_json(DATA / "scenes/manifest.json")
    n_warmup = protocol["warmup"]
    expected = [manifest[int(i)] for i in np.random.default_rng(ORDER_SEED).permutation(len(manifest))]
    if len(rows) != len(expected) + n_warmup:
        raise ValueError("Trace length differs from the frozen schedule")
    for index, (row, scene) in enumerate(zip(rows, [manifest[0]] * n_warmup + expected), 1):
        phase = "warmup" if index <= n_warmup else "measured"
        if row["index"] != index or row["phase"] != phase or any(
            row[key] != value for key, value in scene.items()
        ):
            raise ValueError(f"Trace row {index} differs from the frozen scene and order")
    signatures = set()
    for family in range(protocol["families"]):
        control = None
        scenes = [scene for scene in manifest if scene["family"] == family]
        if [scene["objects"] for scene in scenes] != list(LEVELS):
            raise ValueError(f"Missing conditions in family {family}")
        for scene in scenes:
            with Image.open(ROOT / scene["mask"]) as source:
                labels = np.asarray(source)
            target = labels == 1
            if set(np.unique(labels)) != set(range(scene["objects"] + 1)):
                raise ValueError(f"Missing labels in {scene['mask']}")
            if control is None:
                control = target
                signatures.add(sha256((ROOT / scene["image"]).read_bytes()).hexdigest())
            elif not np.array_equal(control, target):
                raise ValueError(f"Target mask changed in family {family}")
    return rows[n_warmup:], len(signatures)


def describe(values: np.ndarray) -> dict:
    values = values[np.isfinite(values)]
    if not values.size:
        return {"n": 0}
    p50, p95 = np.percentile(values, [50, 95], method="linear")
    return {"n": int(values.size), "median": float(p50), "p95": float(p95),
            "min": float(values.min()), "max": float(values.max())}


def paired_delta(values: np.ndarray, baseline: np.ndarray, draws: np.ndarray,
                 *, rate: bool = False) -> dict:
    delta = values - baseline
    usable = delta[np.isfinite(delta)]
    if not len(usable):
        return {"n_pairs": 0}
    statistic = np.mean if rate else np.median
    bootstrap_statistic = np.nanmean if rate else np.nanmedian
    sampled = delta[draws]
    sampled = sampled[np.isfinite(sampled).any(axis=1)]
    samples = bootstrap_statistic(sampled, axis=1)
    return {
        "n_pairs": int(len(usable)), "estimate": float(statistic(usable)),
        "ci95": np.percentile(samples, [2.5, 97.5], method="linear").tolist(),
    }


def values(rows: list[dict], field: str) -> np.ndarray:
    return np.array([row.get(field) if row.get(field) is not None else np.nan for row in rows])


def summarize(rows: list[dict], n_families: int, n_resamples: int) -> dict:
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, n_families, (n_resamples, n_families)
    )
    by_level = {
        level: sorted((row for row in rows if row["objects"] == level), key=lambda row: row["family"])
        for level in LEVELS
    }
    baseline = by_level[1]
    result = {}
    for level, scene_rows in by_level.items():
        outcome = np.array([row["outcome"] for row in scene_rows])
        base_outcome = np.array([row["outcome"] for row in baseline])
        result[level] = {
            "attempted": len(scene_rows), "outcomes": dict(Counter(outcome.tolist())),
            "rates": {name: float(np.mean(outcome == name)) for name in OUTCOMES},
            "metrics": {field: describe(values(scene_rows, field)) for field in METRICS},
            "paired_rate_deltas": {
                name: paired_delta((outcome == name).astype(float),
                                   (base_outcome == name).astype(float), draws, rate=True)
                for name in OUTCOMES
            },
            "paired_metric_deltas": {
                field: paired_delta(values(scene_rows, field), values(baseline, field), draws)
                for field in METRICS
            },
        }
    return result


def figures(rows: list[dict], summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [str(x) for x in LEVELS]
    x = np.arange(len(LEVELS))

    def decorate(axes):
        for axis in axes:
            axis.set_xticks(x, labels)
            axis.set_xlabel("Objects including target")
            axis.grid(axis="y", alpha=.22)

    def series(field, statistic="median", factor=1):
        return [summary[level]["metrics"][field].get(statistic, np.nan) / factor for level in LEVELS]

    def plot_pair(axis, field, ylabel, factor=1):
        axis.plot(x, series(field, factor=factor), "o-", label="Median")
        axis.plot(x, series(field, "p95", factor), "s--", label="p95")
        axis.set_ylabel(ylabel)
        axis.legend()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    bottoms = np.zeros(len(x))
    for outcome, color in zip(OUTCOMES, ("#00847d", "#ed854c", "#b8a47f", "#975eae", "#788395", "#aa2222")):
        percentages = 100 * np.array([summary[level]["rates"][outcome] for level in LEVELS])
        if percentages.any() or outcome in ("target", "distractor"):
            axes[0].bar(x, percentages, bottom=bottoms, color=color, label=outcome.replace("_", " "))
            bottoms += percentages
    axes[0].set_ylabel("Outcome rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    effects = [summary[level]["paired_rate_deltas"]["target"] for level in LEVELS]
    for i, effect in enumerate(effects):
        low, high = 100 * np.asarray(effect["ci95"])
        axes[1].vlines(i, low, high, color="#00847d", linewidth=2)
        axes[1].scatter(i, 100 * effect["estimate"], color="#00847d", zorder=3)
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].set_ylabel("Paired hit-rate difference (pp)")
    plot_pair(axes[2], "distance_px", "Distance to target mask (px)")
    axes[2].set_ylim(bottom=-.05)
    for i, level in enumerate(LEVELS):
        n = summary[level]["metrics"]["distance_px"]["n"]
        axes[2].annotate(f"n={n}", (i, .98), xycoords=("data", "axes fraction"),
                         ha="center", va="top", fontsize=8)
    decorate(axes)
    fig.suptitle("EXP-003 · Spatial grounding across clutter levels")
    fig.savefig(OUTPUT / "grounding.png", dpi=160)
    plt.close(fig)

    fig, grid = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    latency, memory, tokens, association = grid.ravel()
    plot_pair(latency, "latency_ms", "Generation latency (ms)")
    latency.plot(x, series("ttft_ms"), ".:", label="Median time to first token")
    latency.legend()
    plot_pair(memory, "mlx_peak_bytes", "MLX peak (GiB)", factor=2**30)
    memory.vlines(x, series("mlx_peak_bytes", "min", 2**30),
                  series("mlx_peak_bytes", "max", 2**30),
                  color="gray", alpha=.55, label="Observed range")
    memory.ticklabel_format(useOffset=False, axis="y")
    memory.legend()
    tokens.plot(x, series("visual_tokens"), "o-", color="#00847d", label="Visual prompt tokens")
    tokens.set_ylabel("Visual prompt tokens", color="#00847d")
    secondary = tokens.twinx()
    secondary.plot(x, series("generation_tokens"), "s--", color="#a9531e", label="Generated tokens")
    secondary.set_ylabel("Generated tokens", color="#a9531e")
    tokens.set_title("Median token counts")
    generated_counts = {r["generation_tokens"] for r in rows if r["error"] is None}
    visual_counts = {r["visual_tokens"] for r in rows if r["error"] is None}
    if len(visual_counts) == 1 and len(generated_counts) == 1:
        visual, generated = next(iter(visual_counts)), next(iter(generated_counts))
        tokens.set_ylim(visual - 3, visual + 1)
        secondary.set_ylim(generated - 1, generated + 3)
    if len(generated_counts) > 1:
        for level in LEVELS:
            matched = [r for r in rows if r["objects"] == level and r["error"] is None]
            association.scatter([r["generation_tokens"] for r in matched],
                                [r["latency_ms"] for r in matched], alpha=.52, label=str(level))
        association.set(xlabel="Generated tokens", ylabel="Generation latency (ms)")
        association.legend(title="Objects", ncols=2)
        association.grid(alpha=.22)
    else:
        for i, level in enumerate(LEVELS):
            effect = summary[level]["paired_metric_deltas"]["latency_ms"]
            if effect["n_pairs"]:
                association.vlines(i, *effect["ci95"], color="#00847d", linewidth=2)
                association.scatter(i, effect["estimate"], color="#00847d", zorder=3)
        association.axhline(0, color="gray", linewidth=1)
        association.set_ylabel("Paired median latency difference (ms)")
        association.set_title("Difference from one object, with 95% intervals")
        decorate((association,))
    decorate((latency, memory, tokens))
    fig.suptitle("EXP-003 · Measured inference cost")
    fig.savefig(OUTPUT / "inference-cost.png", dpi=160)
    plt.close(fig)


def main() -> None:
    rows, control_count = validate()
    protocol = read_json(OUTPUT / "protocol.json")
    pilot = [json.loads(line) for line in (OUTPUT / "pilot.jsonl").read_text().splitlines()]
    if len(pilot) != 2 or any(
        row["error"] or row["ttft_ms"] is None or row["reset_peak_bytes"] != 0
        for row in pilot
    ):
        raise ValueError("The instrumentation pilot did not pass")
    summary = summarize(rows, protocol["families"], protocol["bootstrap_resamples"])
    figures(rows, summary)
    result = {
        "protocol": protocol, "metadata": read_json(OUTPUT / "measured-metadata.json"),
        "distinct_one_object_images": control_count, "levels": summary,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validated {len(rows)} measured calls and {control_count} distinct control images.")


if __name__ == "__main__":
    main()
