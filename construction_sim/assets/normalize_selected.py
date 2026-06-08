import json, trimesh
import numpy as np
from pathlib import Path

ASSET_DIR = Path("construction_sim/assets")
TARGET = {"brick": np.array([0.21, 0.10, 0.065]),
          "pipe":  np.array([0.40, 0.04, 0.04])}

selections = json.loads((ASSET_DIR / "selections.json").read_text())

for obj_type, rank in selections.items():
    if rank == 0:
        print(f"  [{obj_type}] primitive selected — skipping")
        continue
    manifest = json.loads(
        (ASSET_DIR / "review" / obj_type / "manifest.json").read_text())
    entry = next((m for m in manifest if m["rank"] == rank), None)
    if not entry:
        print(f"  [{obj_type}] rank {rank} not found — skipping")
        continue

    print(f"  [{obj_type}] loading: {entry['name']}")
    raw = trimesh.load(entry["glb_path"], force="mesh")
    mesh = raw
    if isinstance(raw, trimesh.Scene):
        parts = [g for g in raw.dump() if isinstance(g, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(parts)

    mesh.apply_translation(-mesh.centroid)
    scale = np.median(TARGET[obj_type] / mesh.bounding_box.extents)
    mesh.apply_scale(scale)
    mesh.apply_translation([0, 0, -mesh.bounds[0][2]])

    if not mesh.is_watertight:
        print(f"  [{obj_type}] not watertight — attempting repair...")
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        print(f"  [{obj_type}] watertight after repair: {mesh.is_watertight}")

    out = ASSET_DIR / "meshes" / obj_type
    out.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out / f"{obj_type}.obj"))
    ext = mesh.bounding_box.extents
    print(f"  [{obj_type}] {ext[0]*100:.1f}x{ext[1]*100:.1f}x{ext[2]*100:.1f} cm → saved")

print("\nNormalization done.")
