import objaverse
import trimesh
import numpy as np
import json
from pathlib import Path

ASSET_DIR = Path("construction_sim/assets")

OBJECT_TYPES = {
    "brick": {
        "keywords": [
            "clay brick", "red brick", "building brick", "masonry brick",
            "construction brick", "concrete block", "cinder block",
        ],
        "target_dims_m": (0.21, 0.10, 0.065),
    },
    "pipe": {
        "keywords": [
            "steel pipe", "metal pipe", "construction pipe",
            "scaffold pipe", "plumbing pipe", "industrial pipe", "iron pipe",
        ],
        "target_dims_m": (0.40, 0.04, 0.04),
    },
}

N_CANDIDATES = 12   # download up to 12 per category


def score_mesh(mesh, target_dims):
    nf = len(mesh.faces)
    if nf < 50 or nf > 200_000:
        return -1, f"face count {nf} out of range"
    bb = np.sort(mesh.bounding_box.extents)[::-1]
    td = np.sort(target_dims)[::-1]
    if bb.max() == 0:
        return -1, "zero-size mesh"
    err = np.mean(np.abs(bb / bb.max() - td / td.max()))
    if err > 0.65:
        return -1, f"wrong proportions (err={err:.2f})"
    watertight_bonus = 10 if mesh.is_watertight else 0
    return (1 - err) * 100 - nf / 1000 + watertight_bonus, "ok"


def render_thumbnail(mesh, out_path):
    """Render a thumbnail using trimesh's offscreen renderer (no window needed)."""
    try:
        scene = trimesh.Scene(mesh)
        # centre and scale for a nice view
        scene.set_camera(angles=(np.radians(30), 0, np.radians(45)),
                         distance=max(mesh.bounding_box.extents) * 3)
        png = scene.save_image(resolution=(400, 300), visible=False)
        if png:
            out_path.write_bytes(png)
            return True
    except Exception as e:
        print(f"    thumbnail failed: {e}")
    return False


print("Loading Objaverse annotations (cached after first run)...")
all_ann = objaverse.load_annotations()
print(f"Loaded {len(all_ann):,} annotations.")

for obj_type, cfg in OBJECT_TYPES.items():
    print(f"\n{'='*50}")
    print(f"Searching: {obj_type}")
    review_dir = ASSET_DIR / "review" / obj_type
    review_dir.mkdir(parents=True, exist_ok=True)

    # collect UIDs matching any keyword, stop early once we have enough
    uids = []
    for kw in cfg["keywords"]:
        for uid, ann in all_ann.items():
            name = ann.get("name", "").lower()
            raw_tags = ann.get("tags", [])
            if raw_tags and isinstance(raw_tags[0], dict):
                tags = " ".join(t.get("name", "") for t in raw_tags).lower()
            else:
                tags = " ".join(raw_tags).lower()
            if kw.lower() in name or kw.lower() in tags:
                if uid not in uids:
                    uids.append(uid)
        if len(uids) >= N_CANDIDATES * 4:
            break

    print(f"  Found {len(uids)} UID matches — downloading top {N_CANDIDATES}...")
    objects = objaverse.load_objects(uids=uids[:N_CANDIDATES])
    scored = []

    for uid, glb_path in objects.items():
        try:
            raw = trimesh.load(glb_path, force="mesh")
            mesh = raw
            if isinstance(raw, trimesh.Scene):
                parts = [g for g in raw.dump() if isinstance(g, trimesh.Trimesh)]
                if not parts:
                    continue
                mesh = trimesh.util.concatenate(parts)
            if mesh is None or len(mesh.faces) == 0:
                continue
            score, reason = score_mesh(mesh, cfg["target_dims_m"])
            if score < 0:
                print(f"  skip [{uid[:8]}] {all_ann.get(uid,{}).get('name','?')[:30]} — {reason}")
                continue
            rank = len(scored) + 1
            thumb = review_dir / f"{rank:02d}_{uid[:8]}.png"
            ok = render_thumbnail(mesh, thumb)
            thumb_status = "thumbnail OK" if ok else "no thumbnail"
            scored.append({
                "rank": rank,
                "uid": uid,
                "name": all_ann.get(uid, {}).get("name", "unknown"),
                "score": round(score, 2),
                "n_faces": len(mesh.faces),
                "watertight": mesh.is_watertight,
                "glb_path": str(glb_path),
                "thumbnail": str(thumb) if ok else None,
            })
            print(f"  [{rank:02d}] score={score:.1f} faces={len(mesh.faces):>6}"
                  f" watertight={mesh.is_watertight}"
                  f" | {scored[-1]['name'][:35]}  ({thumb_status})")
        except Exception as e:
            print(f"  error [{uid[:8]}]: {e}")

    scored.sort(key=lambda x: x["score"], reverse=True)
    # re-number after sort
    for i, s in enumerate(scored):
        s["rank"] = i + 1
    (review_dir / "manifest.json").write_text(json.dumps(scored, indent=2, default=str))
    print(f"\n  {len(scored)} candidates saved → {review_dir}/")
    print("  Thumbnail files:")
    for s in scored:
        thumb = s.get("thumbnail")
        print(f"    [{s['rank']:02d}] {s['name'][:40]}"
              f"  score={s['score']}  {'✓ '+Path(thumb).name if thumb else 'no image'}")

print("\nReady for review.")
