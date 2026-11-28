"""Image textures of the map's props, generated here (no photo, no downloaded image), kept with the set like materials.json.

    python make_textures.py ../../extended_v5_train      # writes <set>/textures/*.png; then write_materials.py <set>

  concrete_block.png   512 x 256 px = 0.80 x 0.40 m: grey split-face concrete masonry blocks, 0.40 x 0.20 m (16 x 8 in) with
                       1 cm light mortar joints, running bond (two blocks wide, two courses high, the second course shifted
                       half a block), each block a slightly different grey, speckled. Tiles in both directions.
  nosing_strip.png     256 x 256 px = 0.10 x 0.10 m: worn ochre anti-slip strip (as photographed: dusty, not safety
                       yellow) with a raised diamond pattern and grey wear. Tiles.
materials.json points at them per label (`texture`: file and the size in metres one copy covers); see write_materials.py."""
import pathlib
import sys

import numpy as np
from PIL import Image


def concrete_block(rng):
    W, H, bw, bh, j = 512, 256, 256, 128, 6                      # px; 640 px a metre: joint 6 px = 1 cm
    y, x = np.mgrid[0:H, 0:W]
    row = y // bh; xs = (x + (row % 2) * (bw // 2)) % W; col = xs // bw
    tone = rng.uniform(0.57, 0.65, (2, 2))[row, col]             # per-block grey
    img = tone + rng.normal(0, 0.035, (H, W))                    # split-face speckle
    pits = rng.random((H, W)) < 0.02; img[pits] -= rng.uniform(0.05, 0.15, int(pits.sum()))
    u, v = xs % bw, y % bh
    edge = np.minimum(np.minimum(u, bw - 1 - u), np.minimum(v, bh - 1 - v))
    img = np.where(edge < 3 * 2, img - 0.04 * (1 - edge / 6.0), img)   # blocks darken toward the joint
    joint = (u < j // 2) | (u >= bw - j // 2) | (v < j // 2) | (v >= bh - j // 2)
    img[joint] = 0.80 + rng.normal(0, 0.02, int(joint.sum()))    # mortar, lighter
    g = np.clip(img, 0, 1)
    return np.stack([g, g, g * 0.97], -1)


def nosing_strip(rng):
    """Worn, dusty ochre (user, 2026-11-28: "reduce the yellow saturation and make it low toned like the ones in the pic")."""
    N = 256
    y, x = np.mgrid[0:N, 0:N]
    a, b = (x + y) % 64, (x - y) % 64                            # two sets of diagonal ribs: diamonds, 4 across
    rib = np.minimum(np.minimum(a, 64 - a), np.minimum(b, 64 - b))
    shade = np.where(rib < 5, 1.06 - 0.025 * rib, 0.95) + rng.normal(0, 0.035, (N, N))
    img = np.array([0.78, 0.62, 0.25]) * shade[..., None]
    wear = np.clip(0.5 + 0.5 * np.sin(2 * np.pi * (x / N + 0.3 * np.sin(2 * np.pi * y / N))) * np.sin(2 * np.pi * y / N), 0, 1) ** 3 * 0.35   # tileable grey patches
    wear = wear[..., None] + (rng.random((N, N, 1)) < 0.06) * 0.35                                                                  # and grit
    return np.clip(img * (1 - wear) + np.array([0.55, 0.54, 0.50]) * wear, 0, 1)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        out = pathlib.Path(d) / "textures"; out.mkdir(exist_ok=True)
        for name, fn, seed in (("concrete_block", concrete_block, 1), ("nosing_strip", nosing_strip, 2)):
            Image.fromarray((fn(np.random.default_rng(seed)) * 255).astype(np.uint8)).save(out / (name + ".png"), optimize=True)
            print("wrote", out / (name + ".png"))
