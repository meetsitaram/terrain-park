"""Surface colours of the map's props, kept with the map (user, 2026-11-28: "make sure to have texture for them as part of the map
props itself"). Writes <set>/materials.json: box / mesh label -> material name and colour. Any renderer of the set reads this
file instead of carrying its own colour table, so e.g. the overhanging stair boards (label stair_step, boxes outside the raster)
always show as oak treads on a lighter stair body.

    python write_materials.py ../../extended_v5 [../../extended_v5_train ...]

Matching: the first entry whose `label` equals the box label, or its part before ':' , or is a prefix of it, wins (list order).
`blocks` gives the colour of label `block` per tile type; `default` is for labels not listed; rgba null = the renderer's floor.

Optional image texture per label (user, 2026-11-28: "i want the brick style texture for the walls"): an entry may carry
`texture: {file, size_m}` - `file` relative to the set directory (made by make_textures.py), `size_m` the width and height in
metres that one copy of the image covers on a face (image x along the face horizontally, image y up). A tile whose meta has
`texture_scale` multiplies it into size_m (the robot-scale garage stair: blocks x 0.684). Optional in `texture`: `apply` = "top" (the image on the box's top face, image x along the box's own x), "sides" (on its four
vertical faces, image x along the face, y up) or "all" (both; `top: {file, size_m}` then gives the top its own image, e.g. the
same wood turned 90 deg); without `apply`: "top" for a flat box, "sides" for any other. `rgba` stays the fallback colour:
a consumer that reads only `rgba` keeps working. The key is written only into sets that hold the image file.
<set>/render_example.py (extended_v5_train) shows how to apply it in MuJoCo."""
import json
import pathlib
import sys

LABELS = [
    ("ground", "floor", None),
    # parking-garage stair (make_garage_stairs.py; colours read off the user's photos of 2026-11-28). Before the generic stair entries.
    ("stair_step:garage_nosing_strip", "worn ochre anti-slip nosing strip", [0.74, 0.60, 0.28, 1], dict(file="textures/nosing_strip.png", size_m=[0.10, 0.10])),
    ("floor:garage_concrete", "worn poured concrete floor", [0.55, 0.55, 0.53, 1], dict(file="textures/worn_concrete.png", size_m=[2.0, 2.0], apply="top")),
    ("stair_step:garage", "worn poured concrete tread", [0.60, 0.60, 0.58, 1], dict(file="textures/worn_concrete.png", size_m=[2.0, 2.0], apply="all")),
    ("stair_body:garage", "worn poured concrete", [0.56, 0.56, 0.54, 1], dict(file="textures/worn_concrete.png", size_m=[2.0, 2.0], apply="all")),
    ("stair_side:garage_wall_base", "smooth concrete band under the block courses", [0.66, 0.66, 0.63, 1]),
    ("stair_side:garage_wall", "concrete block wall, split-face blocks 0.40 x 0.20 m in running bond", [0.61, 0.61, 0.60, 1], dict(file="textures/concrete_block.png", size_m=[0.80, 0.40])),
    ("stair_side:garage_panel", "guard collision surface (the picket field; drawn almost clear)", [0.60, 0.74, 0.63, 0.10]),
    ("stair_side:garage_handrail", "sage-green painted steel tube", [0.50, 0.64, 0.54, 1]),
    ("stair_side:garage", "sage-green painted steel", [0.60, 0.74, 0.63, 1]),
    # home stair (make_home_stairs.py; colours read off the user's photos of 2026-11-26). Before the generic stair entries.
    ("floor:home_oak", "pale oak plank floor", [0.78, 0.70, 0.58, 1], dict(file="textures/oak_planks.png", size_m=[1.52, 0.76], apply="top")),
    ("stair_step:home", "pale oak tread slab", [0.80, 0.72, 0.58, 1], dict(file="textures/oak_planks.png", size_m=[1.52, 0.76], apply="all", top=dict(file="textures/oak_planks_y.png", size_m=[0.76, 1.52]))),
    ("stair_body:home_riser", "pale oak riser and skirt", [0.75, 0.67, 0.53, 1], dict(file="textures/oak_planks.png", size_m=[1.52, 0.76], apply="sides")),
    ("stair_body:home", "white painted stair body", [0.90, 0.89, 0.86, 1]),
    ("stair_side:home_wall", "white painted interior wall", [0.92, 0.91, 0.88, 1]),
    ("stair_side:home_panel", "guard collision surface (the bar field; drawn almost clear)", [0.10, 0.10, 0.11, 0.06]),
    ("stair_side:home_bar", "black round steel bar", [0.08, 0.08, 0.09, 1]),
    ("stair_side:home_handrail", "black round steel top rail", [0.08, 0.08, 0.09, 1]),
    ("stair_side:home", "4x4 timber corner post, pale oak colour", [0.78, 0.69, 0.54, 1]),
    ("stair_step", "oak tread", [0.66, 0.53, 0.38, 1]),
    ("stair_body", "painted stair body", [0.80, 0.78, 0.73, 1]),
    ("stair_side:wall", "painted stair wall", [0.80, 0.78, 0.73, 1]),
    ("stair_side:handrail", "brushed steel", [0.60, 0.61, 0.62, 1]),
    ("stair_side:post", "walnut post", [0.40, 0.30, 0.21, 1]),
    ("ring_sector", "concrete", [0.66, 0.65, 0.62, 1]),
    ("wedge", "plywood", [0.76, 0.64, 0.47, 1]),
    ("rail_fence:post", "weathered wood", [0.45, 0.37, 0.28, 1]),
    ("rail_fence:rail", "weathered wood", [0.52, 0.43, 0.32, 1]),
    ("brace_stand:board", "pine", [0.79, 0.67, 0.48, 1]),
    ("brace_stand", "pine, dark", [0.58, 0.47, 0.34, 1]),
    ("beam_support", "dark wood", [0.36, 0.28, 0.21, 1]),
    ("beam", "4x4 lumber / log", [0.55, 0.40, 0.27, 1]),
    ("corridor_side:wall", "painted wall", [0.76, 0.73, 0.66, 1]),
    ("corridor_side", "dark wood", [0.42, 0.33, 0.25, 1]),
    ("chair", "furniture wood", [0.44, 0.31, 0.22, 1]),
    ("table", "furniture wood, light", [0.63, 0.49, 0.34, 1]),
    ("door_leaf", "door wood", [0.58, 0.44, 0.31, 1]),
    ("door_header", "painted trim", [0.86, 0.85, 0.82, 1]),
    ("wall", "painted interior wall", [0.84, 0.82, 0.77, 1]),
    ("pillar", "concrete", [0.62, 0.61, 0.58, 1]),
    ("stone", "concrete", [0.62, 0.61, 0.58, 1]),
    ("deck", "plywood deck", [0.72, 0.62, 0.47, 1]),
    ("crossed_4x4", "4x4 lumber", [0.55, 0.40, 0.27, 1]),
    ("loose:brick", "brick", [0.62, 0.33, 0.25, 1]),
    ("loose:paver", "concrete paver", [0.64, 0.63, 0.60, 1]),
    ("loose:tile", "ceramic tile", [0.78, 0.76, 0.70, 1]),
    ("loose:shard", "ceramic shard", [0.74, 0.72, 0.66, 1]),
    ("loose:pipe", "steel pipe", [0.48, 0.50, 0.52, 1]),
    ("loose:block", "concrete block", [0.60, 0.59, 0.56, 1]),
    ("loose", "lumber offcut", [0.68, 0.55, 0.38, 1]),
    ("paving_slab", "paving stone", [0.66, 0.65, 0.62, 1]),
    ("slab", "concrete slab", [0.66, 0.65, 0.62, 1]),
    ("platform", "plywood platform", [0.72, 0.62, 0.47, 1]),
    ("tread", "oak tread", [0.66, 0.53, 0.38, 1]),
    ("step", "concrete step", [0.70, 0.69, 0.66, 1]),
    ("bench", "bench wood", [0.50, 0.38, 0.27, 1]),
    ("bush", "foliage", [0.25, 0.42, 0.22, 1]),
    ("plant", "foliage", [0.28, 0.46, 0.25, 1]),
    ("lawn", "grass", [0.33, 0.50, 0.27, 1]),
    ("rock", "rock", [0.50, 0.49, 0.47, 1]),
    ("tyre", "rubber", [0.12, 0.12, 0.13, 1]),
    ("car", "car paint", [0.35, 0.40, 0.48, 1]),
    ("post", "weathered wood", [0.45, 0.37, 0.28, 1]),
    ("rail", "weathered wood", [0.52, 0.43, 0.32, 1]),
    ("stair_zone", "marker, not geometry (never drawn)", None),
    ("cylinder", "steel", [0.48, 0.50, 0.52, 1]),
    ("box", "cardboard", [0.63, 0.50, 0.34, 1]),
]
def doc(set_dir):
    labels = []
    for k, m, c, *t in LABELS:
        e = dict(label=k, material=m, rgba=c)
        if t and (pathlib.Path(set_dir) / t[0]["file"]).exists():
            e["texture"] = t[0]
        labels.append(e)
    return dict(
        note="Surface colours of this set's props by box / mesh label (written by terrains/generator/addons/write_materials.py). "
             "First match in list order: label equal, or equal to the part before ':', or a prefix of the label. Optional `texture`: "
             "an image in this directory and the size in metres one copy covers (times the tile's `texture_scale`, if it has one); rgba is the fallback.",
        labels=labels,
        blocks=dict(homes=[0.43, 0.47, 0.54, 1], street_front=[0.60, 0.59, 0.56, 1]),
        block_default=[0.62, 0.61, 0.58, 1],
        default=[0.60, 0.58, 0.54, 1],
    )


if __name__ == "__main__":
    for d in sys.argv[1:]:
        p = pathlib.Path(d) / "materials.json"
        p.write_text(json.dumps(doc(d), indent=1) + "\n")
        print("wrote", p)
