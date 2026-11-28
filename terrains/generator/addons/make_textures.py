"""Image textures of the map's props, generated here (no photo, no downloaded image), kept with the set like materials.json.

    python make_textures.py ../../extended_v5_train      # writes <set>/textures/*.png; then write_materials.py <set>

  concrete_block.png   512 x 256 px = 0.80 x 0.40 m: grey split-face concrete masonry blocks, 0.40 x 0.20 m (16 x 8 in) with
                       1 cm light mortar joints, running bond (two blocks wide, two courses high, the second course shifted
                       half a block), each block a slightly different grey, speckled. Tiles in both directions.
  nosing_strip.png     256 x 256 px = 0.10 x 0.10 m: worn ochre anti-slip strip (as photographed: dusty, not safety
                       yellow) with a raised diamond pattern and grey wear. Tiles.
  worn_concrete.png    1024 x 1024 px = 2.0 x 2.0 m: worn poured concrete (user, 2026-11-28: "worn out concrete texture for the
                       garage stair floor"): mid grey, mottled patches, dark dirt / tyre stains, lighter water marks, speckle,
                       small pits, faint broom streaks along image x. Low contrast; tiles.
  oak_planks.png       1024 x 512 px = 1.52 x 0.76 m: pale (limed) oak boards 0.19 m (7.5 in) wide, the grain along image x:
                       streaks, grain lines with a few cathedral arches, small dark pores, thin darker joints. Tiles.
  oak_planks_y.png     the same turned 90 deg (grain along image y), for tread tops whose grain runs across the flight.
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


def periodic_noise(rng, H, W, sx, sy):
    f = np.fft.fft2(rng.normal(0, 1, (H, W)))
    ky, kx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
    g = np.real(np.fft.ifft2(f * np.exp(-2 * np.pi ** 2 * ((kx * sx) ** 2 + (ky * sy) ** 2))))
    return g / np.abs(g).max()


def worn_concrete(rng):
    N = 1024
    P = lambda sx, sy=None: periodic_noise(rng, N, N, sx, sx if sy is None else sy)
    img = 0.57 + 0.045 * P(90) + 0.035 * P(30) + 0.02 * P(8) + rng.normal(0, 0.018, (N, N))     # mottling and speckle
    img += 0.012 * P(70, 0.8)                                                                   # broom finish
    stain = P(55); img -= 0.055 * np.clip((stain - 0.15) / 0.6, 0, 1)                     # dark dirt / tyre patches
    drip = P(40); img -= 0.03 * np.clip((drip - 0.30) / 0.5, 0, 1)
    mark = P(45); img += 0.018 * np.exp(-((mark - 0.25) / 0.06) ** 2)                          # dried water marks: pale rims
    pits = rng.random((N, N)) < 0.0015; pits = pits | np.roll(pits, 1, 0) | np.roll(pits, 1, 1); img[pits] -= 0.13
    g = np.clip(img, 0, 1)
    return np.stack([g, g * 0.995, g * 0.97], -1)


def oak_planks(rng):
    W, H, pw = 1024, 512, 128                                    # px; 4 boards of 0.19 m; 674 px a metre
    y, x = np.mgrid[0:H, 0:W].astype(float)

    def streaks(sx, sy):                                         # periodic noise, long along x (the grain direction)
        f = np.fft.fft2(rng.normal(0, 1, (H, W)))
        ky, kx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")
        g = np.real(np.fft.ifft2(f * np.exp(-2 * np.pi ** 2 * ((kx * sx) ** 2 + (ky * sy) ** 2))))
        return g / np.abs(g).max()

    img = np.zeros((H, W)); joint = np.zeros((H, W), bool)
    for b in range(H // pw):
        rows = slice(b * pw, (b + 1) * pw); v = (y[rows] - b * pw) / pw; xx = x[rows]
        tone = rng.uniform(-0.035, 0.035)
        # grain lines: level curves of the height across the board, bent into arches at one or two places along it
        warp = sum(rng.uniform(0.15, 0.4) * np.exp(-(((xx - c + W / 2) % W - W / 2) / rng.uniform(90, 200)) ** 2) * (1 - (2 * v - 1) ** 2)
                   for c in rng.uniform(0, W, int(rng.integers(1, 3))))
        wav = 0.02 * np.sin(2 * np.pi * (xx / W * int(rng.integers(1, 4)) + rng.uniform()))
        lines = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(9, 14) * (v + wav + warp * np.sign(v - rng.uniform(0.3, 0.7))))
        img[rows] = tone - 0.055 * lines ** 3
        xj = int(rng.integers(0, W)); joint[rows, [xj, (xj + 1) % W]] = True            # one butt joint a board
        joint[b * pw, :] = True; joint[b * pw + 1, :] = True
    img += 0.05 * streaks(60, 1.2) + 0.03 * streaks(200, 6) + 0.015 * streaks(3, 0.6)
    for _ in range(700):                                         # pores: short dark dashes along the grain
        py, px, L = int(rng.integers(0, H)), int(rng.integers(0, W)), int(rng.integers(4, 14))
        img[py, (px + np.arange(L)) % W] -= rng.uniform(0.04, 0.10)
    for _ in range(5):                                           # a few small knots
        cy, cx, r = rng.uniform(0, H), rng.uniform(0, W), rng.uniform(3, 6)
        d2 = (((x - cx + W / 2) % W - W / 2) / (2.2 * r)) ** 2 + (((y - cy + H / 2) % H - H / 2) / r) ** 2
        img -= 0.16 * np.exp(-d2)
    img[joint] -= 0.13
    return np.clip(np.array([0.80, 0.72, 0.60]) * (1 + img[..., None] * np.array([1.0, 1.05, 1.15])), 0, 1)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        out = pathlib.Path(d) / "textures"; out.mkdir(exist_ok=True)
        for name, fn, seed in (("concrete_block", concrete_block, 1), ("nosing_strip", nosing_strip, 2), ("oak_planks", oak_planks, 3), ("worn_concrete", worn_concrete, 4)):
            im = Image.fromarray((fn(np.random.default_rng(seed)) * 255).astype(np.uint8)); im.save(out / (name + ".png"), optimize=True)
            print("wrote", out / (name + ".png"))
            if name == "oak_planks":
                im.transpose(Image.Transpose.ROTATE_90).save(out / "oak_planks_y.png", optimize=True)
