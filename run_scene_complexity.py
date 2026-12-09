"""Measure EXP-003 using the same timed generation call as EXP-002."""

import argparse
import json
import os
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image

from molmo3 import Molmo3
from scene_complexity import DATA, OUTPUT, ORDER_SEED, PROMPT, ROOT

MODEL_REVISION = "9cb5e06ca7e0e2cf0fadf5d621142ccaffe6fab1"


class Measurements:
    """Observe prepared prompt IDs and the first yielded token."""

    def __init__(self, engine: Molmo3):
        from mlx_vlm.generate import dispatch

        self.original_generate = engine.generate
        self.original_prepare = dispatch._prepare_generation_inputs
        self.original_stream = dispatch.stream_generate
        self.dispatch = dispatch

    def prepare(self, *args, **kwargs):
        result = self.original_prepare(*args, **kwargs)
        self.input_ids = result[0]
        return result

    def stream(self, *args, **kwargs):
        for result in self.original_stream(*args, **kwargs):
            if self.first_token is None and result.token is not None:
                self.first_token = perf_counter()
            yield result

    def generate(self, *args, **kwargs):
        self.input_ids = None
        self.first_token = None
        self.start = perf_counter()
        return self.original_generate(*args, **kwargs, temperature=0.0)


def score(point: tuple[float, float] | None, labels: np.ndarray) -> dict:
    if point is None or not np.isfinite(point).all():
        return {"outcome": "missing_point", "object_label": None, "distance_px": None}
    x, y = point
    inside = 0 <= x < labels.shape[1] and 0 <= y < labels.shape[0]
    label = int(labels[int(y), int(x)]) if inside else None
    outcome = {1: "target", 0: "background", None: "outside_image"}.get(label, "distractor")
    if label == 1:
        distance = 0.0
    else:
        yy, xx = np.where(labels == 1)
        distance = float(np.min(np.hypot(xx + .5 - x, yy + .5 - y)))
    return {"outcome": outcome, "object_label": label, "distance_px": distance}


def system_state() -> dict:
    return {"uptime": subprocess.check_output(["/usr/bin/uptime"], text=True).strip(),
            "swap": subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True).strip(),
            "power": subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True).splitlines()[0]}


def collect(pilot: bool) -> None:
    import mlx.core as mx

    protocol = json.loads((OUTPUT / "protocol.json").read_text())
    root = DATA / ("pilot" if pilot else "scenes")
    records = json.loads((root / "manifest.json").read_text())
    warmup = 0 if pilot else protocol["warmup"]
    order = np.random.default_rng(ORDER_SEED).permutation(len(records))
    workload = records if pilot else [records[int(index)] for index in order]
    schedule = [records[0]] * warmup + workload
    tag = "pilot" if pilot else "measured"
    before = system_state()
    start = perf_counter()
    engine = Molmo3()
    load_seconds = perf_counter() - start
    if engine.metadata["model_revision"] != MODEL_REVISION:
        raise ValueError(f"Expected {MODEL_REVISION}, got {engine.metadata['model_revision']}")
    observer = Measurements(engine)
    engine.generate = observer.generate
    config = engine.model.config
    with (
        (OUTPUT / f"{tag}.jsonl").open("x", buffering=1) as trace,
        patch.object(observer.dispatch, "_prepare_generation_inputs", observer.prepare),
        patch.object(observer.dispatch, "stream_generate", observer.stream),
    ):
        for index, scene in enumerate(schedule, 1):
            row = {**scene, "index": index, "phase": "warmup" if index <= warmup else tag}
            mx.reset_peak_memory()
            peak_reset = mx.get_peak_memory()
            try:
                result = engine.infer(ROOT / scene["image"], PROMPT)
                peak = mx.get_peak_memory()
                if observer.input_ids is None:
                    raise RuntimeError("no prepared input IDs were observed")
                ids = np.asarray(observer.input_ids)
                with Image.open(ROOT / scene["mask"]) as source:
                    labels = np.asarray(source)
                row.update(
                    **asdict(result), **score(result.point_px, labels),
                    latency_ms=1000 * result.inference_seconds,
                    ttft_ms=None if observer.first_token is None
                    else 1000 * (observer.first_token - observer.start),
                    visual_tokens=int(np.isin(ids, config.vision_token_ids).sum()),
                    image_patch_tokens=int(np.isin(ids, [config.image_patch_id, config.image_low_res_id]).sum()),
                    prompt_tokens=int(ids.size), mlx_peak_bytes=peak,
                    reset_peak_bytes=peak_reset, error=None,
                )
            except Exception as error:
                row.update(outcome="runtime_error", error=f"{type(error).__name__}: {error}")
            finally:
                observer.input_ids = None
            trace.write(json.dumps(row) + "\n")
            if pilot or index % 20 == 0:
                print(f"{tag}: {index}/{len(schedule)} {row['outcome']}", flush=True)

    metadata = {**engine.metadata, "platform": platform.platform(), "pid": os.getpid(),
                "mujoco": version("mujoco"), "load_seconds": load_seconds, "before": before,
                "after": system_state(), "warmup": warmup, "planned": len(records)}
    (OUTPUT / f"{tag}-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{tag}: recorded {len(schedule)} calls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    collect(parser.parse_args().pilot)
