"""Run native Molmo3 inference and decode its request-local grounding."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from PIL import Image

MODEL_ID = "VisualInference/Molmo3-4B-MLX-4bit"
MAX_TOKENS = 256
PixelPoint = tuple[float, float]


@dataclass(frozen=True)
class InferenceResult:
    model: str
    model_revision: str
    mlx_vlm_version: str
    mlx_version: str
    raw_text: str
    point_px: PixelPoint | None
    inference_seconds: float
    generation_tokens: int


class Molmo3:
    def __init__(self) -> None:
        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import get_model_path

        snapshot = get_model_path(MODEL_ID)
        self.model, self.processor = load(snapshot)
        self.generate = generate
        self.apply_chat_template = apply_chat_template
        self.metadata = {
            "model": MODEL_ID,
            "model_revision": snapshot.name,
            "mlx_vlm_version": version("mlx-vlm"),
            "mlx_version": version("mlx"),
        }

    def infer(self, image_path: Path, prompt: str) -> InferenceResult:
        with Image.open(image_path) as image:
            size = image.size

        model, processor = self.model, self.processor
        formatted_prompt = self.apply_chat_template(
            processor, model.config, prompt, num_images=1
        )
        cache = model.make_cache()

        start = perf_counter()
        result = self.generate(
            model,
            processor,
            formatted_prompt,
            image=[str(image_path)],
            prompt_cache=cache,
            max_tokens=MAX_TOKENS,
        )
        elapsed = perf_counter() - start

        grounding = model.grounding(cache)
        points = []
        if grounding:
            decoded = processor.decode_text(result.text, grounding[0], images=[size])
            points = [
                (float(coordinate["x"]), float(coordinate["y"]))
                for element in decoded["multi_modal"]
                if element["type"] == "points"
                for coordinate in element["coordinates"]
                if coordinate["mm_ix"] == 0
            ]

        return InferenceResult(
            **self.metadata,
            raw_text=result.text,
            point_px=points[0] if len(points) == 1 else None,
            inference_seconds=elapsed,
            generation_tokens=result.generation_tokens,
        )


def infer(image_path: Path, prompt: str) -> InferenceResult:
    return Molmo3().infer(image_path, prompt)
