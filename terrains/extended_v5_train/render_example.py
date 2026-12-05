"""Draw one tile of this set in MuJoCo with the colours and the image textures of materials.json (reference for renderers).

    MUJOCO_GL=egl python render_example.py [type] [tile index] [out.png]        # default: garage_stairs 0 tile.png

`add_tile(spec, set_dir, type, index)` adds every box of the tile to an MjSpec as a visual geom (no collision):
  - colour: the first materials.json entry that matches the box label (equal, equal to the part before ':', or a prefix);
  - `box_shape` 1 = a cylinder along the box's own x;
  - an entry with `texture` {file, size_m}: a 2d texture and a material with texuniform and texrepeat = 2 / (size_m x the
    tile's `texture_scale`) - 2, not 1: on a box MuJoCo (3.x, measured) repeats a texuniform image once per 2 / texrepeat
    metres. MuJoCo lays a 2d texture on a box in the box's own x-y plane, so only the two faces across its z
    get the image and the other four are smeared. Therefore, by the entry's `apply` ("top" / "sides" / "all"; without it "top"
    for a flat box - z its thinnest side, e.g. a nosing strip - and "sides" for any other):
      top    the box takes the material itself (image x along the box's own x); with `top: {file, size_m}` that image instead;
      sides  the box is drawn plain and gets a 1 mm plate on each of its four vertical faces, the plate's own x along the face,
             y up, z out of the face - the image is upright and unstretched on all four (block courses and wood grain horizontal);
      all    both (an oak tread: grain across the flight on top from the turned image, along the nosing and the side edges).
Labels in `skip` are not drawn (`ground`: draw your own floor; `stair_zone`: a marker, not geometry)."""
import json
import math
import pathlib
import sys

import numpy as np


def colour(mat, label):
    for e in mat["labels"]:
        if e["label"] == label or e["label"] == label.split(":")[0] or label.startswith(e["label"]):
            return e
    return dict(rgba=mat["default"])


def add_tile(spec, set_dir, ttype, index, skip=("ground", "stair_zone")):
    import mujoco
    set_dir = pathlib.Path(set_dir)
    Z = np.load(set_dir / (ttype + ".npz")); meta = json.load(open(set_dir / (ttype + ".json")))["tiles"][index]
    mat = json.load(open(set_dir / "materials.json")); ts = float(meta.get("texture_scale", 1.0))
    b0, b1 = Z["box_start"][index], Z["box_start"][index + 1]; shape = Z["box_shape"] if "box_shape" in Z else None
    made = {}
    off = dict(contype=0, conaffinity=0)

    def material(e, top=False):                                  # one texture + material per label, face kind and scale
        t = e["texture"].get("top", e["texture"]) if top else e["texture"]
        key = "%s_%s_%.3f" % (e["label"], "top" if top else "side", ts)
        if key not in made:
            sx, sy = t["size_m"][0] * ts, t["size_m"][1] * ts
            spec.add_texture(name="tex_" + key, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str((set_dir / t["file"]).resolve()))
            m = spec.add_material(name="mat_" + key, texuniform=True, texrepeat=[2.0 / sx, 2.0 / sy], specular=0.0, shininess=0.0)   # 2 /: see above
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tex_" + key
            made[key] = "mat_" + key
        return made[key]

    for k in range(b0, b1):
        label = str(Z["labels"][Z["box_label"][k]])
        if label in skip:
            continue
        e = colour(mat, label); rgba = e["rgba"] or mat["default"]
        c, h, q = Z["box_center"][k].astype(float), Z["box_half"][k].astype(float), Z["box_quat"][k].astype(float)
        if shape is not None and shape[k] == 1:                  # cylinder along the box's x: MuJoCo's is along z
            qc = np.zeros(4); mujoco.mju_mulQuat(qc, q, np.array([math.sqrt(0.5), 0, math.sqrt(0.5), 0]))
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[h[1], h[0], 0], pos=c, quat=qc, rgba=rgba, **off)
            continue
        tex = e.get("texture")
        apply = (tex.get("apply") or ("top" if h[2] <= min(h[0], h[1]) else "sides")) if tex else ""
        if apply in ("top", "all"):                              # the image lies on its top (the box's own x-y plane)
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=h, pos=c, quat=q, material=material(e, top=True), rgba=[1, 1, 1, 1], **off)
        else:
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=h, pos=c, quat=q, rgba=rgba, **off)
        if apply in ("sides", "all") and bool(Z["box_upright"][k]):   # plates on the four vertical faces
            R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3); up = np.array([0.0, 0.0, 1.0])
            for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
                n = sign * R[:, axis]; xl = np.cross(up, n)
                qp = np.zeros(4); mujoco.mju_mat2Quat(qp, np.stack([xl, up, n], 1).reshape(-1))
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[h[1 - axis], h[2], 0.0005], pos=c + n * (h[axis] + 0.0005), quat=qp,
                                        material=material(e), rgba=[1, 1, 1, 1], **off)
    return meta


if __name__ == "__main__":
    import mujoco
    from PIL import Image
    ttype = sys.argv[1] if len(sys.argv) > 1 else "garage_stairs"; i = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = sys.argv[3] if len(sys.argv) > 3 else "tile.png"
    spec = mujoco.MjSpec()
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=3072)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], pos=[0, 0, -0.03], rgba=[0.5, 0.5, 0.49, 1])   # under the tile: its own floor skin tops out at z = 0 (a plane there z-fights with it)
    spec.worldbody.add_light(pos=[0, 0, 12], dir=[0.5, 0.35, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.5, 0.5, 0.5], castshadow=False)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    meta = add_tile(spec, pathlib.Path(__file__).parent, ttype, i)
    m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0, 0, meta["top_height_max_m"] / 3]; cam.distance, cam.azimuth, cam.elevation = 9.0, 60, -25
    r = mujoco.Renderer(m, 960, 1280); r.update_scene(d, camera=cam); Image.fromarray(r.render()).save(out); r.close()
    print("tile", meta["tile_id"], "->", out)
