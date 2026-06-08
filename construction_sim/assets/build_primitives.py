import trimesh
import numpy as np
from pathlib import Path

ASSET_DIR = Path("construction_sim/assets")

OBJECTS = {
    "brick": {"type": "box",      "dims": (0.21, 0.10, 0.065)},
    "pipe":  {"type": "cylinder", "length": 0.40, "diameter": 0.04},
}

for obj_type, cfg in OBJECTS.items():
    out_dir = ASSET_DIR / "meshes_primitive" / obj_type
    out_dir.mkdir(parents=True, exist_ok=True)

    if cfg["type"] == "box":
        mesh = trimesh.creation.box(extents=cfg["dims"])
    else:
        mesh = trimesh.creation.cylinder(
            radius=cfg["diameter"] / 2,
            height=cfg["length"],
            sections=32,
        )

    mesh.apply_translation(-mesh.centroid)
    mesh.apply_translation([0, 0, -mesh.bounds[0][2]])
    mesh.export(str(out_dir / f"{obj_type}.obj"))
    ext = mesh.bounding_box.extents
    print(f"  [{obj_type}] {ext[0]*100:.1f}x{ext[1]*100:.1f}x{ext[2]*100:.1f} cm")

print("\nPrimitive meshes built.")
