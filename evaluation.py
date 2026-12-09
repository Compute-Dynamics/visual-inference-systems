"""Reference geometry and scoring for scene.png."""

from typing import Literal

from PIL import Image, ImageDraw

from molmo3 import PixelPoint

Verdict = Literal["inside_cube", "outside_cube", "outside_image", "not_evaluable"]
SCENE_SIZE = (640, 480)
CUBE_OUTLINE = [(76, 254), (129, 217), (238, 217), (238, 325), (185, 362), (76, 362)]


def cube_mask(size: tuple[int, int]) -> Image.Image:
    if size != SCENE_SIZE:
        raise ValueError(f"Expected the {SCENE_SIZE} reference scene, got {size}")
    mask = Image.new("1", size)
    ImageDraw.Draw(mask).polygon(CUBE_OUTLINE, fill=1)
    return mask


def evaluate(point: PixelPoint | None, mask: Image.Image) -> Verdict:
    if point is None:
        return "not_evaluable"

    x, y = point
    if not (0 <= x < mask.width and 0 <= y < mask.height):
        return "outside_image"
    return "inside_cube" if mask.getpixel((int(x), int(y))) else "outside_cube"


def annotate(image: Image.Image, point: PixelPoint, mask: Image.Image) -> Image.Image:
    annotated = Image.composite(
        Image.blend(image, Image.new("RGB", image.size, "yellow"), 0.2), image, mask
    )
    x, y = point
    draw = ImageDraw.Draw(annotated)
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="white", outline="black", width=2)
    return annotated
