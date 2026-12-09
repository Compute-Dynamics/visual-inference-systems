"""Run the Spatial Grounding Baseline on the repository's reference scene."""

import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from evaluation import annotate, cube_mask, evaluate
from molmo3 import MAX_TOKENS, infer

PROMPT = "Locate the red cube in the image."


def run_baseline(image_path: Path, annotation_path: Path) -> dict:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    mask = cube_mask(image.size)

    result = infer(image_path, PROMPT)
    verdict = evaluate(result.point_px, mask)
    artifact = None
    if result.point_px is not None and verdict != "outside_image":
        annotate(image, result.point_px, mask).save(annotation_path)
        artifact = str(annotation_path)

    return {
        "experiment": "Spatial Grounding Baseline",
        "image": str(image_path),
        "image_size_px": image.size,
        "prompt": PROMPT,
        "max_tokens": MAX_TOKENS,
        **asdict(result),
        "verdict": verdict,
        "annotation": artifact,
        "inference_scope": (
            "Wall time from entry to return of mlx_vlm.generate. Includes image "
            "preprocessing, prefill and generation. Excludes model loading, chat "
            "formatting, grounding postprocessing and evaluation."
        ),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    image_path = root / "data" / "synthetic" / "scene.png"
    output_dir = root / "outputs"
    output_dir.mkdir(exist_ok=True)
    report = run_baseline(image_path, output_dir / "scene.annotated.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
