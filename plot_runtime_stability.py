"""Validate saved EXP-002 traces and regenerate the summary and figures."""

import json
from collections import Counter
from math import dist
from pathlib import Path

import numpy as np

from runtime_stability import OUTPUT

MEMORY_LABELS = {
    "mlx_active_before_bytes": "MLX active before (GiB)",
    "mlx_active_after_bytes": "MLX active after (GiB)",
    "mlx_peak_bytes": "MLX peak per call (GiB)",
    "rss_before_bytes": "Process RSS before (GiB)",
    "rss_after_bytes": "Process RSS after (GiB)",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_session(name: str) -> tuple[dict, list[dict]]:
    metadata = read_json(OUTPUT / f"{name}.json")
    rows = [
        json.loads(line)
        for line in (OUTPUT / f"{name}.jsonl").read_text().splitlines()
    ]
    expected_phases = ["warmup"] * metadata["warmup"] + ["measured"] * metadata["measured"]
    if (
        metadata["session"] != name
        or [row["phase"] for row in rows] != expected_phases
        or [row["index"] for row in rows] != list(range(1, len(expected_phases) + 1))
        or any(row["session"] != name for row in rows)
    ):
        raise ValueError(f"{name}: trace does not match the scheduled calls")
    for row in rows:
        if row["error"] is None and (
            row["latency_ms"] is None or not row["generation_tokens"]
        ):
            raise ValueError(f"{name}: no timed generation on call {row['index']}")
    return metadata, rows


def distance_px(row: dict, reference: list[float]) -> float | None:
    point = row["point_px"]
    return None if point is None else dist(point, reference)


def describe(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    p50, p95, p99 = np.percentile(values, [50, 95, 99], method="linear")
    return {
        "n": len(values),
        "min": min(values),
        "median": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "max": max(values),
    }


def drift(values: list[float | None]) -> dict:
    window = min(20, len(values) // 2)
    if not window:
        return {}
    first = [value for value in values[:window] if value is not None]
    last = [value for value in values[-window:] if value is not None]
    if not (first and last):
        return {"window": window, "first_n": len(first), "last_n": len(last)}
    first_median, last_median = float(np.median(first)), float(np.median(last))
    return {
        "window": window,
        "first_n": len(first),
        "last_n": len(last),
        "first_median": first_median,
        "last_median": last_median,
        "delta": last_median - first_median,
    }


def summarize(rows: list[dict], reference: list[float]) -> dict:
    latencies = [row["latency_ms"] if row["error"] is None else None for row in rows]
    valid_latencies = [value for value in latencies if value is not None]
    jitter = [
        abs(current - previous)
        for previous, current in zip(latencies, latencies[1:])
        if previous is not None and current is not None
    ]
    successful = [row for row in rows if row["error"] is None]
    verdicts = dict(Counter(row["verdict"] for row in successful))
    distances = [
        distance_px(row, reference) for row in successful if row["point_px"] is not None
    ]
    return {
        "attempted": len(rows),
        "successful": len(successful),
        "errors": dict(Counter(row["error"] for row in rows if row["error"] is not None)),
        "latency_ms": describe(valid_latencies),
        "latency_drift_ms": drift(latencies),
        "jitter_ms": describe(jitter),
        "verdicts": verdicts,
        "inside_cube_fraction_attempted": verdicts.get("inside_cube", 0) / len(rows),
        "inside_cube_fraction_successful": (
            verdicts.get("inside_cube", 0) / len(successful) if successful else None
        ),
        "missing_points_successful": sum(row["point_px"] is None for row in successful),
        "point_distance_px": describe(distances),
        "distinct_points": len({tuple(row["point_px"]) for row in successful if row["point_px"]}),
        "distinct_raw_texts": len({row["raw_text"] for row in successful}),
        "generation_token_counts": dict(Counter(row["generation_tokens"] for row in successful)),
        "memory_bytes": {
            field: {
                **describe([row[field] for row in rows]),
                "drift": drift([row[field] for row in rows]),
            }
            for field in MEMORY_LABELS
        },
    }


def figures(sessions: list[tuple[dict, list[dict]]], warmup: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_latency, latency = plt.subplots(figsize=(11, 5), layout="constrained")
    fig_cdf, cdf = plt.subplots(figsize=(9, 5), layout="constrained")
    fig_resources, resources = plt.subplots(5, 1, figsize=(11, 12), sharex=True, layout="constrained")
    for metadata, rows in sessions:
        label = metadata["session"]
        indices = [row["index"] for row in rows]
        line, = latency.plot(indices, [row["latency_ms"] for row in rows], lw=1.1, label=label)
        color = line.get_color()
        values = sorted(
            row["latency_ms"] for row in rows if row["phase"] == "measured"
            and row["error"] is None
        )
        if values:
            cdf.step(values, np.arange(1, len(values) + 1) / len(values),
                     where="post", label=f"{label} (n={len(values)})", color=color)
            for percentile, y, marker in ((50, .5, "o"), (95, .95, "D")):
                cdf.scatter(np.percentile(values, percentile, method="linear"), y,
                            marker=marker, color=color, zorder=3)
        for axis, field in zip(resources, (
            "mlx_active_after_bytes", "mlx_peak_bytes", "rss_after_bytes", "point_distance",
        )):
            values = (
                [distance_px(row, metadata["reference_px"]) for row in rows]
                if field == "point_distance"
                else [row[field] / 2**30 for row in rows]
            )
            axis.plot(indices, values, lw=1.1, color=color, label=label)
            axis.set_ylabel(MEMORY_LABELS.get(field, "Distance to EXP-001 (px)"))
        resources[4].plot(
            indices,
            [(row["rss_after_bytes"] - row["rss_before_bytes"]) / 2**20 for row in rows],
            lw=1.1, color=color, label=label,
        )
        resources[4].set_ylabel("RSS after − before (MiB)")

    latency.set(title="Latency by request", xlabel="Request in process", ylabel="Latency (ms)")
    cdf.set(title="Latency after warm-up   ·   ○ median   ◇ p95",
            xlabel="Latency (ms)", ylabel="Cumulative fraction", ylim=(0, 1.03))
    resources[4].set_xlabel("Request in process")
    resources[0].set_title("Request memory and point consistency")
    for axis in (latency, *resources):
        axis.axvspan(.5, warmup + .5, color="gray", alpha=.18)
        axis.grid(axis="y", alpha=.25)
    latency.text(.99, .98, "Shaded region: warm-up", transform=latency.transAxes,
                 ha="right", va="top", fontsize=9)
    cdf.grid(alpha=.25)
    for axis in (latency, cdf, resources[0]):
        axis.legend(loc="best")
    for figure, name in (
        (fig_latency, "latency-by-call.png"),
        (fig_cdf, "latency-ecdf.png"),
        (fig_resources, "memory-and-point.png"),
    ):
        figure.savefig(OUTPUT / name, dpi=160)
        plt.close(figure)


def main() -> None:
    import matplotlib

    protocol = read_json(OUTPUT / "protocol.json")
    pilot_metadata, pilot = read_session("pilot")
    sessions = [read_session(name) for name in protocol["sessions"]]
    if len({metadata["pid"] for metadata, _ in sessions}) != len(sessions):
        raise ValueError("Measured sessions must run in distinct processes")
    for metadata, _ in sessions:
        if (metadata["warmup"], metadata["measured"]) != (
            protocol["warmup_per_session"], protocol["measured_per_session"]
        ):
            raise ValueError(f"{metadata['session']}: session diverges from frozen protocol")
        for field in ("model_revision", "mlx_vlm_version", "mlx_version", "image_sha256",
                      "prompt", "max_tokens", "sampling", "reference_px"):
            if metadata[field] != pilot_metadata[field]:
                raise ValueError(f"{metadata['session']}: {field} differs from pilot")

    warmup = protocol["warmup_per_session"]
    report = {
        "percentile_method": "NumPy linear interpolation (Hyndman–Fan type 7)",
        "software": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "jitter": "Absolute latency difference between consecutive successful calls within the phase",
        "memory": "Sample counts include failed attempts when telemetry was collected",
        "protocol": protocol,
        "pilot": {
            "all": summarize(pilot, pilot_metadata["reference_px"]),
            "after_warmup": summarize(pilot[warmup:], pilot_metadata["reference_px"]),
        },
        "sessions": {
            metadata["session"]: {
                "metadata": metadata,
                "warmup": summarize(rows[:warmup], metadata["reference_px"]),
                "measured": summarize(rows[warmup:], metadata["reference_px"]),
            }
            for metadata, rows in sessions
        },
    }
    figures(sessions, warmup)
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Validated {sum(len(rows) for _, rows in sessions)} calls across {len(sessions)} sessions")


if __name__ == "__main__":
    main()
