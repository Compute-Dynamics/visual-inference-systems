"""Collect one EXP-002 session in the current process."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from PIL import Image

from evaluation import cube_mask, evaluate
from main import PROMPT
from molmo3 import MAX_TOKENS, Molmo3

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "data/synthetic/scene.png"
OUTPUT = ROOT / "outputs/exp-002"
REFERENCE_PX = (151.30434782608694, 293.4782608695652)


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def rss_bytes() -> int:
    return int(command("/bin/ps", "-o", "rss=", "-p", str(os.getpid()))) * 1024


def probe_peak_reset() -> None:
    import mlx.core as mx

    mx.reset_peak_memory()
    allocation = mx.full((2**21,), 42.0)
    mx.eval(allocation)
    peak = mx.get_peak_memory()
    del allocation
    active = mx.get_active_memory()
    mx.reset_peak_memory()
    reset = mx.get_peak_memory()
    next_allocation = mx.full((2**22,), 42.0)
    mx.eval(next_allocation)
    next_peak = mx.get_peak_memory()
    assert reset < peak < next_peak, (peak, reset, next_peak)
    print(json.dumps({"peak_before_reset_bytes": peak, "active_bytes": active,
                      "peak_after_reset_bytes": reset, "next_peak_bytes": next_peak}))


def collect(name: str, warmup: int, measured: int) -> None:
    import mlx.core as mx

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with Image.open(IMAGE) as image:
        mask = cube_mask(image.size)

    started = datetime.now(timezone.utc).isoformat()
    uptime_before = command("/usr/bin/uptime")
    swap_before = command("/usr/sbin/sysctl", "-n", "vm.swapusage")
    power = command("/usr/bin/pmset", "-g", "batt").splitlines()[0]
    start = perf_counter()
    engine = Molmo3()
    load_seconds = perf_counter() - start
    metadata = {
        **engine.metadata,
        "session": name,
        "pid": os.getpid(),
        "started_utc": started,
        "warmup": warmup,
        "measured": measured,
        "image": str(IMAGE.relative_to(ROOT)),
        "image_sha256": hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
        "image_size_px": mask.size,
        "prompt": PROMPT,
        "max_tokens": MAX_TOKENS,
        "sampling": "checkpoint defaults",
        "reference_px": REFERENCE_PX,
        "load_seconds": load_seconds,
        "platform": platform.platform(),
        "chip": command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"),
        "ram_bytes": int(command("/usr/sbin/sysctl", "-n", "hw.memsize")),
        "power_source": power,
        "uptime_before": uptime_before,
        "swap_before": swap_before,
        "latency_scope": "mlx_vlm.generate entry to return, including image preprocessing",
        "memory_scope": "before and after infer with model resident and no live request cache",
    }

    with (OUTPUT / f"{name}.jsonl").open("x", buffering=1) as trace:
        for index in range(1, warmup + measured + 1):
            row = {
                "session": name,
                "index": index,
                "phase": "warmup" if index <= warmup else "measured",
                "latency_ms": None,
                "generation_tokens": None,
                "raw_text": None,
                "point_px": None,
                "verdict": None,
                "error": None,
                "rss_before_bytes": rss_bytes(),
                "mlx_active_before_bytes": mx.get_active_memory(),
            }
            mx.reset_peak_memory()
            try:
                result = engine.infer(IMAGE, PROMPT)
                row.update(
                    latency_ms=1000 * result.inference_seconds,
                    generation_tokens=result.generation_tokens,
                    raw_text=result.raw_text,
                    point_px=result.point_px,
                    verdict=evaluate(result.point_px, mask),
                )
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            row.update(
                mlx_peak_bytes=mx.get_peak_memory(),
                mlx_active_after_bytes=mx.get_active_memory(),
                rss_after_bytes=rss_bytes(),
            )
            trace.write(json.dumps(row) + "\n")

    metadata["ended_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["swap_after"] = command("/usr/sbin/sysctl", "-n", "vm.swapusage")
    (OUTPUT / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{name}: recorded {warmup + measured} calls", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--measured", type=int, default=100)
    args = parser.parse_args()
    if args.session == "probe":
        probe_peak_reset()
    elif args.warmup < 0 or args.measured < 1:
        parser.error("warm-up must be nonnegative and measured count must be positive")
    else:
        collect(args.session, args.warmup, args.measured)


if __name__ == "__main__":
    main()
