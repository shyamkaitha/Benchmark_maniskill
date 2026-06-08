import trimesh
import numpy as np
from pathlib import Path

ASSET_DIR = Path("construction_sim/assets")
coll_dir = ASSET_DIR / "collision"
coll_dir.mkdir(parents=True, exist_ok=True)

for obj_type in ["brick", "pipe"]:
    mesh_path = ASSET_DIR / "meshes" / obj_type / f"{obj_type}.obj"
    if not mesh_path.exists():
        print(f"  [{obj_type}] no mesh file — skipping")
        continue
    mesh = trimesh.load(str(mesh_path), force="mesh")
    out = coll_dir / f"{obj_type}_collision.obj"
    try:
        import coacd
        im = coacd.Mesh(mesh.vertices, mesh.faces)
        parts = coacd.run_coacd(im, threshold=0.05, max_convex_hull=8)
        combined = trimesh.util.concatenate([
            trimesh.Trimesh(vertices=np.array(p[0]), faces=np.array(p[1]))
            for p in parts
        ])
        combined.export(str(out))
        print(f"  [{obj_type}] COACD: {len(parts)} convex parts → saved")
    except Exception as e:
        print(f"  [{obj_type}] COACD failed ({e}) — convex hull fallback")
        mesh.convex_hull.export(str(out))
        print(f"  [{obj_type}] convex hull saved")

print("\nCollision geometry done.")
