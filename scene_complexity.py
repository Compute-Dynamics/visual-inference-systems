"""Generate and validate the paired MuJoCo scenes for EXP-003."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/exp-003"
OUTPUT = ROOT / "outputs/exp-003"
LEVELS = (1, 2, 4, 8, 16, 32)
SIZE = 512
SCENE_SEED = 3703
ORDER_SEED = 1703
BOOTSTRAP_SEED = 9703
PROMPT = "Locate the red cube."
COLORS = ("0.10 0.41 0.95", "0.12 0.66 0.27", "0.92 0.76 0.13",
          "0.57 0.26 0.82", "0.08 0.70 0.74")
CAMERA = '<camera name="fixed" pos="0 -2.72 7.52" xyaxes="1 0 0 0 .94 .34" fovy="34"/>'


def arrangement(seed: int, family: int) -> list[tuple[float, float]]:
    rng = np.random.default_rng([seed, family])
    cells = [(x, y) for y in range(6) for x in range(6)]
    return [((cells[i][0] - 2.5) * .69, (cells[i][1] - 2.5) * .69)
            for i in rng.permutation(len(cells))[:32]]


def scene_xml(positions: list[tuple[float, float]]) -> str:
    cubes = []
    for index, (x, y) in enumerate(positions):
        color = "0.93 0.055 0.045" if index == 0 else COLORS[(index - 1) % len(COLORS)]
        cubes.append(f'<geom name="cube_{index}" type="box" pos="{x} {y} .19" '
                     f'size=".19 .19 .19" rgba="{color} 1"/>')
    return f"""<mujoco model="exp003">
  <visual><global offwidth="{SIZE}" offheight="{SIZE}"/>
    <headlight diffuse=".5 .5 .5" ambient=".56 .56 .56" specular="0 0 0"/>
  </visual>
  <worldbody>
    {CAMERA}
    <light directional="true" dir="-.2 .3 -1" diffuse=".62 .62 .62" castshadow="false"/>
    <geom name="floor" type="plane" size="5 5 .1" rgba=".66 .69 .73 1"/>
    {''.join(cubes)}
  </worldbody>
</mujoco>
"""


def render(path: Path, positions: list[tuple[float, float]]) -> np.ndarray:
    import mujoco

    xml = scene_xml(positions)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=SIZE, width=SIZE) as renderer:
        renderer.update_scene(data, camera="fixed")
        rgb = renderer.render()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render()
    labels = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for index in range(len(positions)):
        geom = model.geom(f"cube_{index}").id
        label_mask = ((segmentation[:, :, 0] == geom)
                      & (segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM))
        if not label_mask.any() or any((label_mask[0].any(), label_mask[-1].any(),
                                        label_mask[:, 0].any(), label_mask[:, -1].any())):
            raise ValueError(f"{path.name}: cube {index} is hidden or clipped")
        labels[label_mask] = index + 1
    Image.fromarray(rgb).save(path.with_suffix(".png"))
    Image.fromarray(labels).save(path.with_suffix(".mask.png"))
    path.with_suffix(".xml").write_text(xml)
    return labels == 1


def generate(pilot: bool) -> None:
    root = DATA / ("pilot" if pilot else "scenes")
    root.mkdir(parents=True, exist_ok=True)
    seed = SCENE_SEED + 1 if pilot else SCENE_SEED
    levels = (1, 32) if pilot else LEVELS
    manifest = []
    for family in range(1 if pilot else 30):
        positions = arrangement(seed, family)
        reference = None
        for level in levels:
            stem = root / f"family-{family:02d}-objects-{level:02d}"
            mask = render(stem, positions[:level])
            if reference is None:
                reference = mask
            elif not np.array_equal(mask, reference):
                raise ValueError(f"{stem.name}: target mask changed")
            manifest.append({
                "family": family, "objects": level, "image": str(stem.with_suffix(".png").relative_to(ROOT)),
                "mask": str(stem.with_suffix(".mask.png").relative_to(ROOT)),
                "xml": str(stem.with_suffix(".xml").relative_to(ROOT)),
                "target_mask_pixels": int(mask.sum()), "scene_seed": seed,
            })
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Validated {len(manifest)} scenes from {len(manifest) // len(levels)} families.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    generate(parser.parse_args().pilot)
