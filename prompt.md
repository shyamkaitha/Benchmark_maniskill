# Construction Site Pick & Place — ManiSkill 3 Environment
## Instructions for Claude Code

You are building a complete ManiSkill 3 simulation environment from scratch.
Read every section before executing. Do not skip steps or reorder them.
At each PAUSE point, stop and wait for the user's input before continuing.

There are TWO environment implementations built in parallel:
- Objaverse version — uses real 3D scanned meshes from Objaverse
- Primitive version  — uses code-generated geometry + PBR textures from AmbientCG

Both share the same floor, bin, robot, lighting, cameras, and task logic.
Only the object creation differs. Each has its own test script that opens
directly with no prompts or menus.

---

## Project structure to create

```
construction_sim/
├── venv/
├── assets/
│   ├── review/                  # Objaverse candidate thumbnails for user selection
│   │   ├── brick/
│   │   └── pipe/
│   ├── meshes/                  # Normalised Objaverse meshes (after user picks)
│   │   ├── brick/
│   │   └── pipe/
│   ├── meshes_primitive/        # Code-generated primitive meshes
│   │   ├── brick/
│   │   └── pipe/
│   ├── textures/                # PBR texture maps (shared by both versions)
│   │   ├── concrete/
│   │   ├── brick_surface/
│   │   └── metal/
│   └── collision/               # COACD collision meshes (Objaverse version only)
├── envs/
│   ├── base_construction.py         # shared: floor, bin, lighting, task
│   ├── construction_objaverse.py    # Objaverse object loading
│   └── construction_primitive.py   # primitive geometry + PBR textures
├── test_install.py              # verifies ManiSkill install, opens GUI once
├── test_objaverse.py            # opens Objaverse scene — no prompts
└── test_primitive.py            # opens Primitive scene — no prompts
```

---

## PHASE 0 — Environment setup

### Step 0.1 — Create virtual environment

```bash
python -m venv construction_sim/venv
source construction_sim/venv/bin/activate   # Linux/Mac
# construction_sim\venv\Scripts\activate   # Windows
```

### Step 0.2 — Install all dependencies in one pass

Install everything before running anything. Do not install packages one at a
time as errors occur — install the full list upfront.

```bash
pip install --upgrade pip
pip install mani-skill
pip install objaverse
pip install "trimesh[easy]"
pip install coacd
pip install numpy opencv-python pillow requests
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

If coacd fails to install:
- Try: pip install coacd --no-build-isolation
- If that also fails, note it and use trimesh convex hull fallback throughout.
  Do NOT abort — the fallback is handled explicitly in the collision script.

If the CUDA torch build fails, install the CPU build instead:
```bash
pip install torch torchvision
```
Note this but do not abort.

### Step 0.3 — Verify ManiSkill and open GUI

Write test_install.py:

```python
import gymnasium as gym
import mani_skill.envs
import torch

print(f"ManiSkill imported successfully")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

env = gym.make(
    "PickCube-v1",
    render_mode="human",
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pose",
)

print("\nManiSkill GUI opened — built-in PickCube scene.")
print("Orbit: left-drag  |  Pan: right-drag  |  Zoom: scroll")
print("Close the viewer window, then press Enter here to continue.")

obs, _ = env.reset()
env.render()
input("\nPress Enter after closing the viewer...")
env.close()
print("Install verified. Continuing.")
```

Run:
```bash
python construction_sim/test_install.py
```

PAUSE — wait for the user to confirm the GUI opened correctly before continuing.
Fix any display or driver issues before proceeding.

---

## PHASE 1 — Shared textures (used by both versions)

### Step 1.1 — Download PBR textures from AmbientCG

Write and run assets/download_textures.py:

```python
import requests, zipfile, io
from pathlib import Path

BASE = Path("construction_sim/assets/textures")

TEXTURES = {
    "concrete":      "https://ambientcg.com/get?file=Concrete034_1K-PNG.zip",
    "brick_surface": "https://ambientcg.com/get?file=Bricks059_1K-PNG.zip",
    "metal":         "https://ambientcg.com/get?file=Metal032_1K-PNG.zip",
}

FALLBACK_COLORS = {
    "concrete":      (110, 108, 100),
    "brick_surface": (160,  75,  55),
    "metal":         (140, 140, 148),
}

def download(name, url):
    out = BASE / name
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*Color*")):
        print(f"  [{name}] already present, skipping")
        return True
    try:
        print(f"  [{name}] downloading...")
        r = requests.get(url, timeout=30, stream=True)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(out)
        print(f"  [{name}] OK")
        return True
    except Exception as e:
        print(f"  [{name}] download failed: {e}")
        return False

def make_fallback(name, rgb):
    from PIL import Image
    import numpy as np
    out = BASE / name
    out.mkdir(parents=True, exist_ok=True)
    size = 512
    base = np.array(rgb, dtype=np.uint8)
    noise = np.random.randint(-15, 15, (size, size, 3))
    color = np.clip(base + noise, 0, 255).astype(np.uint8)
    Image.fromarray(color).save(out / f"{name}_Color.png")
    rough = np.full((size, size), 200, dtype=np.uint8)
    Image.fromarray(rough, mode='L').save(out / f"{name}_Roughness.png")
    print(f"  [{name}] procedural fallback generated")

for name, url in TEXTURES.items():
    if not download(name, url):
        make_fallback(name, FALLBACK_COLORS[name])

print("\nAll textures ready.")
```

Run:
```bash
python construction_sim/assets/download_textures.py
```

---

## PHASE 2A — Objaverse pipeline

This feeds construction_objaverse.py only.

### Step 2A.1 — Search and download candidates

Write and run assets/fetch_candidates.py:

```python
import objaverse
import trimesh
import numpy as np
import json
from pathlib import Path

ASSET_DIR = Path("construction_sim/assets")

OBJECT_TYPES = {
    "brick": {
        "keywords": ["brick", "concrete block", "cinder block", "masonry brick"],
        "target_dims_m": (0.21, 0.10, 0.065),
    },
    "pipe": {
        "keywords": ["pipe", "steel pipe", "tube", "scaffold tube", "conduit"],
        "target_dims_m": (0.40, 0.04, 0.04),
    },
}

N_CANDIDATES = 8

def score_mesh(mesh, target_dims):
    if not mesh.is_watertight:
        return -1, "not watertight"
    nf = len(mesh.faces)
    if nf < 100 or nf > 200_000:
        return -1, f"face count {nf} out of range"
    bb = np.sort(mesh.bounding_box.extents)[::-1]
    td = np.sort(target_dims)[::-1]
    err = np.mean(np.abs(bb / bb.max() - td / td.max()))
    if err > 0.55:
        return -1, f"wrong proportions (err={err:.2f})"
    return (1 - err) * 100 - nf / 1000, "ok"

def render_thumbnail(mesh, out_path):
    try:
        scene = trimesh.Scene(mesh)
        png = scene.save_image(resolution=(400, 300), visible=True)
        if png:
            out_path.write_bytes(png)
            return True
    except Exception:
        pass
    return False

all_ann = objaverse.load_annotations()

for obj_type, cfg in OBJECT_TYPES.items():
    print(f"\nSearching: {obj_type}")
    review_dir = ASSET_DIR / "review" / obj_type
    review_dir.mkdir(parents=True, exist_ok=True)

    uids = []
    for kw in cfg["keywords"]:
        for uid, ann in all_ann.items():
            name = ann.get("name", "").lower()
            tags = " ".join(ann.get("tags", [])).lower()
            if kw.lower() in name or kw.lower() in tags:
                if uid not in uids:
                    uids.append(uid)
        if len(uids) >= N_CANDIDATES * 3:
            break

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
                print(f"  skip [{uid[:8]}] — {reason}")
                continue
            rank = len(scored) + 1
            thumb = review_dir / f"{rank:02d}_{uid[:8]}.png"
            render_thumbnail(mesh, thumb)
            scored.append({
                "rank": rank,
                "uid": uid,
                "name": all_ann.get(uid, {}).get("name", "unknown"),
                "score": round(score, 2),
                "n_faces": len(mesh.faces),
                "glb_path": str(glb_path),
                "thumbnail": str(thumb),
            })
            print(f"  [{rank:02d}] score={score:.1f} faces={len(mesh.faces)}"
                  f" name={scored[-1]['name'][:40]}")
        except Exception as e:
            print(f"  error [{uid[:8]}]: {e}")

    scored.sort(key=lambda x: x["score"], reverse=True)
    (review_dir / "manifest.json").write_text(json.dumps(scored, indent=2, default=str))
    print(f"  {len(scored)} candidates saved to {review_dir}/")

print("\nReady for review.")
```

Run:
```bash
python construction_sim/assets/fetch_candidates.py
```

### Step 2A.2 — PAUSE for manual selection

Print the following and wait for input:

```
============================================================
REVIEW REQUIRED
============================================================
Open these folders and look at the PNG images:

  construction_sim/assets/review/brick/
  construction_sim/assets/review/pipe/

Filenames start with rank number (01 = highest auto-score).
Open in any image viewer and pick the one that looks right.

For each object, enter the rank number (1 to N).
Enter 0 to skip Objaverse for that object — a primitive with
a PBR texture will be used instead inside the Objaverse env.
============================================================
```

```python
import json
from pathlib import Path

ASSET_DIR = Path("construction_sim/assets")
selections = {}

for obj_type in ["brick", "pipe"]:
    manifest_path = ASSET_DIR / "review" / obj_type / "manifest.json"
    if not manifest_path.exists():
        print(f"  No candidates for {obj_type} — defaulting to primitive (0)")
        selections[obj_type] = 0
        continue
    manifest = json.loads(manifest_path.read_text())
    n = len(manifest)
    while True:
        val = input(f"Select {obj_type} (1-{n}, or 0 for primitive): ").strip()
        if val.isdigit() and 0 <= int(val) <= n:
            selections[obj_type] = int(val)
            break
        print(f"  Please enter a number between 0 and {n}.")

(ASSET_DIR / "selections.json").write_text(json.dumps(selections, indent=2))
print("Selections saved.")
```

### Step 2A.3 — Normalise selected meshes

Write and run assets/normalize_selected.py:

```python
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

    raw = trimesh.load(entry["glb_path"], force="mesh")
    mesh = raw
    if isinstance(raw, trimesh.Scene):
        parts = [g for g in raw.dump() if isinstance(g, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(parts)

    mesh.apply_translation(-mesh.centroid)
    scale = np.median(TARGET[obj_type] / mesh.bounding_box.extents)
    mesh.apply_scale(scale)
    mesh.apply_translation([0, 0, -mesh.bounds[0][2]])

    assert mesh.is_watertight, f"{obj_type} not watertight after normalise"

    out = ASSET_DIR / "meshes" / obj_type
    out.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out / f"{obj_type}.obj"))
    ext = mesh.bounding_box.extents
    print(f"  [{obj_type}] {ext[0]*100:.1f}x{ext[1]*100:.1f}x{ext[2]*100:.1f} cm → saved")
```

### Step 2A.4 — Generate collision geometry

Write and run assets/generate_collision.py:

```python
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
        print(f"  [{obj_type}] COACD: {len(parts)} convex parts")
    except Exception as e:
        print(f"  [{obj_type}] COACD failed ({e}) — convex hull fallback")
        mesh.convex_hull.export(str(out))
        print(f"  [{obj_type}] convex hull saved")

print("\nCollision geometry done.")
```

### Step 2A.5 — Validate Objaverse assets

```python
import json, sys
from pathlib import Path

ASSET_DIR = Path("construction_sim/assets")
selections = json.loads((ASSET_DIR / "selections.json").read_text())
errors = []

for obj_type, rank in selections.items():
    if rank == 0:
        continue
    for p in [
        ASSET_DIR / "meshes" / obj_type / f"{obj_type}.obj",
        ASSET_DIR / "collision" / f"{obj_type}_collision.obj",
    ]:
        if not p.exists():
            errors.append(f"MISSING: {p}")

if errors:
    for e in errors:
        print(f"  ERROR: {e}")
    sys.exit(1)

print("Objaverse assets validated.")
```

Do not proceed if any error appears.

---

## PHASE 2B — Primitive pipeline (automatic, no user input)

Write and run assets/build_primitives.py:

```python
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
```

Run:
```bash
python construction_sim/assets/build_primitives.py
```

No validation step needed — primitive creation cannot fail.

---

## PHASE 3 — Environment classes

### Step 3.1 — Shared base class

Write construction_sim/envs/base_construction.py:

```python
from __future__ import annotations
import numpy as np
from pathlib import Path
import sapien
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.agents.robots import Panda

ASSET_DIR = Path(__file__).parent.parent / "assets"

class BaseConstructionEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda

    SOURCE_ZONE_CENTER = np.array([0.40,  0.00, 0.0])
    SOURCE_ZONE_RADIUS = 0.10
    BIN_CENTER         = np.array([0.40, -0.35, 0.0])
    BIN_INTERIOR       = np.array([0.25,  0.20, 0.15])

    def __init__(self, *args, obj_type: str = "brick", **kwargs):
        assert obj_type in ["brick", "pipe"]
        self.obj_type = obj_type
        self._success_steps = 0
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        self._load_floor()
        self._load_bin()
        self._load_objects()
        self._setup_lighting()

    def _load_floor(self):
        tex_dir = ASSET_DIR / "textures" / "concrete"
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        rough_file  = next(tex_dir.glob("*Roughness*"), None)
        if color_file:
            mat.set_base_color_texture(
                sapien.render.RenderTexture2D(str(color_file)))
        if rough_file:
            mat.set_roughness_texture(
                sapien.render.RenderTexture2D(str(rough_file)))
        mat.roughness = 0.92
        mat.metallic  = 0.0
        builder = self.scene.create_actor_builder()
        builder.add_plane_visual(
            pose=sapien.Pose(p=[0,0,0], q=[0.7071,0,-0.7071,0]),
            scale=[10,10], material=mat)
        builder.add_plane_collision(
            pose=sapien.Pose(p=[0,0,0], q=[0.7071,0,-0.7071,0]))
        self._floor = builder.build_static(name="floor")

    def _load_bin(self):
        bx, by, bz = self.BIN_INTERIOR
        t = 0.005
        tex_dir = ASSET_DIR / "textures" / "metal"
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        if color_file:
            mat.set_base_color_texture(
                sapien.render.RenderTexture2D(str(color_file)))
        else:
            mat.set_base_color(np.array([0.55,0.55,0.55,1.0]))
        mat.metallic = 0.85
        mat.roughness = 0.35
        panels = [
            ([bx/2, by/2, t/2], [0,0,-bz/2]),
            ([t/2, by/2, bz/2], [ bx/2,0,0]),
            ([t/2, by/2, bz/2], [-bx/2,0,0]),
            ([bx/2, t/2, bz/2], [0, by/2,0]),
            ([bx/2, t/2, bz/2], [0,-by/2,0]),
        ]
        builder = self.scene.create_actor_builder()
        for half_ext, offset in panels:
            pose = sapien.Pose(p=offset)
            builder.add_box_visual(pose=pose, half_size=half_ext, material=mat)
            builder.add_box_collision(pose=pose, half_size=half_ext)
        self._bin = builder.build_static(name="target_bin")
        self._bin.set_pose(sapien.Pose(p=self.BIN_CENTER))

    def _load_objects(self):
        raise NotImplementedError

    def _setup_lighting(self):
        self.scene.set_ambient_light([0.25, 0.25, 0.25])
        self.scene.add_directional_light(
            direction=[-0.5,-0.5,-1.0], color=[1.0,0.95,0.85], shadow=True)
        self.scene.add_directional_light(
            direction=[0.5,0.5,-0.5],   color=[0.15,0.18,0.25], shadow=False)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        self._success_steps = 0
        rng = np.random.default_rng(options.get("seed"))
        xy = rng.uniform(-self.SOURCE_ZONE_RADIUS, self.SOURCE_ZONE_RADIUS, 2)
        yaw = rng.uniform(0, np.pi * 2)
        pos = self.SOURCE_ZONE_CENTER.copy()
        pos[:2] += xy
        pos[2] = 0.05
        q = sapien.Pose.from_rpy([0,0,yaw]).q
        self._target_object.set_pose(sapien.Pose(p=pos, q=q))

    def evaluate(self):
        obj_pos = self._target_object.get_pose().p
        low  = self.BIN_CENTER - self.BIN_INTERIOR / 2
        high = self.BIN_CENTER + self.BIN_INTERIOR / 2
        in_bin = bool(np.all(obj_pos >= low) and np.all(obj_pos <= high))
        gripper_open = float(self.agent.robot.get_qpos()[-1]) > 0.035
        if in_bin and gripper_open:
            self._success_steps += 1
        else:
            self._success_steps = 0
        return {
            "success": self._success_steps >= 5,
            "object_in_bin": in_bin,
            "gripper_open": gripper_open,
        }

    def get_language_instruction(self):
        return f"Pick up the {self.obj_type} and place it in the bin."
```

### Step 3.2 — Objaverse environment class

Write construction_sim/envs/construction_objaverse.py:

```python
import json, sapien
import numpy as np
from pathlib import Path
from mani_skill.utils.registration import register_env
from .base_construction import BaseConstructionEnv, ASSET_DIR

@register_env("ConstructionPickPlace-Objaverse-v1", max_episode_steps=200)
class ConstructionObjaverseEnv(BaseConstructionEnv):

    def _load_objects(self):
        selections = {}
        sel_file = ASSET_DIR / "selections.json"
        if sel_file.exists():
            selections = json.loads(sel_file.read_text())
        rank = selections.get(self.obj_type, 0)

        tex_dir = ASSET_DIR / "textures" / (
            "brick_surface" if self.obj_type == "brick" else "metal")
        mat = sapien.render.RenderMaterial()
        color_file = next(tex_dir.glob("*Color*"), None)
        if color_file:
            mat.set_base_color_texture(
                sapien.render.RenderTexture2D(str(color_file)))
        else:
            c = [0.72,0.35,0.22,1] if self.obj_type=="brick" else [0.6,0.6,0.65,1]
            mat.set_base_color(np.array(c))

        mesh_path = ASSET_DIR / "meshes" / self.obj_type / f"{self.obj_type}.obj"
        coll_path = ASSET_DIR / "collision" / f"{self.obj_type}_collision.obj"
        builder = self.scene.create_actor_builder()

        if rank > 0 and mesh_path.exists() and coll_path.exists():
            builder.add_visual_from_file(str(mesh_path), material=mat)
            builder.add_collision_from_file(str(coll_path))
        else:
            # Primitive fallback for objects where user chose 0
            if self.obj_type == "brick":
                builder.add_box_visual(half_size=[0.105,0.05,0.0325], material=mat)
                builder.add_box_collision(half_size=[0.105,0.05,0.0325])
            else:
                builder.add_capsule_visual(radius=0.02, half_length=0.18, material=mat)
                builder.add_capsule_collision(radius=0.02, half_length=0.18)

        self._target_object = builder.build(name=f"obj_{self.obj_type}")
```

### Step 3.3 — Primitive environment class

Write construction_sim/envs/construction_primitive.py:

```python
import sapien
import numpy as np
from pathlib import Path
from mani_skill.utils.registration import register_env
from .base_construction import BaseConstructionEnv, ASSET_DIR

@register_env("ConstructionPickPlace-Primitive-v1", max_episode_steps=200)
class ConstructionPrimitiveEnv(BaseConstructionEnv):

    DIMS = {
        "brick": {"type": "box",      "half": [0.105, 0.05, 0.0325]},
        "pipe":  {"type": "cylinder", "radius": 0.02, "half_length": 0.18},
    }

    def _load_objects(self):
        cfg = self.DIMS[self.obj_type]
        tex_dir = ASSET_DIR / "textures" / (
            "brick_surface" if self.obj_type == "brick" else "metal")
        mat = sapien.render.RenderMaterial()
        color_file  = next(tex_dir.glob("*Color*"),     None)
        rough_file  = next(tex_dir.glob("*Roughness*"), None)
        normal_file = next(tex_dir.glob("*Normal*"),    None)
        if color_file:
            mat.set_base_color_texture(
                sapien.render.RenderTexture2D(str(color_file)))
        else:
            c = [0.72,0.35,0.22,1] if self.obj_type=="brick" else [0.6,0.6,0.65,1]
            mat.set_base_color(np.array(c))
        if rough_file:
            mat.set_roughness_texture(
                sapien.render.RenderTexture2D(str(rough_file)))
        if normal_file:
            mat.set_normal_texture(
                sapien.render.RenderTexture2D(str(normal_file)))
        mat.roughness = 0.88 if self.obj_type == "brick" else 0.30
        mat.metallic  = 0.0  if self.obj_type == "brick" else 0.90

        builder = self.scene.create_actor_builder()
        if cfg["type"] == "box":
            builder.add_box_visual(half_size=cfg["half"], material=mat)
            builder.add_box_collision(half_size=cfg["half"])
        else:
            builder.add_capsule_visual(
                radius=cfg["radius"], half_length=cfg["half_length"], material=mat)
            builder.add_capsule_collision(
                radius=cfg["radius"], half_length=cfg["half_length"])

        self._target_object = builder.build(name=f"obj_{self.obj_type}")
```

---

## PHASE 4 — Two test scripts (no prompts, no menus)

### Step 4.1 — test_objaverse.py

```python
"""
Opens the Objaverse construction scene. No prompts.

Usage:
    python construction_sim/test_objaverse.py           # defaults to brick
    python construction_sim/test_objaverse.py pipe
"""
import sys
sys.path.insert(0, "construction_sim")
import envs.construction_objaverse
import gymnasium as gym

obj_type = sys.argv[1] if len(sys.argv) > 1 else "brick"

print(f"\nObjaverse scene — object: {obj_type}")
print("left-drag: orbit  |  right-drag: pan  |  scroll: zoom")
print("Close the viewer window when done.\n")

env = gym.make(
    "ConstructionPickPlace-Objaverse-v1",
    render_mode="human",
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pose",
    obj_type=obj_type,
)
obs, _ = env.reset(seed=42)
env.render()
input("Press Enter after closing the viewer.")
env.close()
print("Done.")
```

### Step 4.2 — test_primitive.py

```python
"""
Opens the Primitive construction scene. No prompts.

Usage:
    python construction_sim/test_primitive.py           # defaults to brick
    python construction_sim/test_primitive.py pipe
"""
import sys
sys.path.insert(0, "construction_sim")
import envs.construction_primitive
import gymnasium as gym

obj_type = sys.argv[1] if len(sys.argv) > 1 else "brick"

print(f"\nPrimitive scene — object: {obj_type}")
print("left-drag: orbit  |  right-drag: pan  |  scroll: zoom")
print("Close the viewer window when done.\n")

env = gym.make(
    "ConstructionPickPlace-Primitive-v1",
    render_mode="human",
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pose",
    obj_type=obj_type,
)
obs, _ = env.reset(seed=42)
env.render()
input("Press Enter after closing the viewer.")
env.close()
print("Done.")
```

To switch object type, pass it as an argument — no menus:
```bash
python construction_sim/test_objaverse.py brick
python construction_sim/test_objaverse.py pipe
python construction_sim/test_primitive.py brick
python construction_sim/test_primitive.py pipe
```

---

## PHASE 5 — Headless validation before opening any viewer

Run this after Phase 3, before running either test script.
Catches all physics and import errors without needing a display.

```python
import sys
sys.path.insert(0, "construction_sim")
import envs.construction_objaverse
import envs.construction_primitive
import gymnasium as gym

COMBOS = [
    ("ConstructionPickPlace-Objaverse-v1", "brick"),
    ("ConstructionPickPlace-Objaverse-v1", "pipe"),
    ("ConstructionPickPlace-Primitive-v1", "brick"),
    ("ConstructionPickPlace-Primitive-v1", "pipe"),
]

errors = []
for env_id, obj in COMBOS:
    label = f"{env_id.split('-')[2]} / {obj}"
    try:
        env = gym.make(
            env_id,
            render_mode="rgb_array",
            obs_mode="rgbd",
            control_mode="pd_ee_delta_pose",
            obj_type=obj,
        )
        obs, _ = env.reset(seed=0)
        for _ in range(5):
            env.step(env.action_space.sample() * 0)
        env.close()
        print(f"  [OK]   {label}")
    except Exception as e:
        errors.append(f"{label}: {e}")
        print(f"  [FAIL] {label}: {e}")

if errors:
    print(f"\n{len(errors)} error(s). Fix before opening viewer.")
    sys.exit(1)

print("\nAll 4 combinations validated. Ready.")
print("Run:  python construction_sim/test_primitive.py")
print("Run:  python construction_sim/test_objaverse.py")
```

Do not run the test scripts if any combination fails.

---

## Error reference

| Error | Cause | Fix |
|---|---|---|
| ModuleNotFoundError: mani_skill | Not in venv | source venv/bin/activate |
| Viewer does not open | No display or GPU driver | Check $DISPLAY; verify GPU drivers installed |
| coacd install fails | Missing C++ compiler | Convex hull fallback handles this automatically |
| Objaverse download hangs | Network / AWS S3 rate limit | Re-run fetch_candidates.py — it is safe to re-run |
| Mesh not watertight after normalise | Bad source mesh | Choose a different rank or enter 0 for that object |
| Object falls through floor | Collision geometry wrong | Check collision mesh extents match visual mesh |
| Both scenes look identical | User chose 0 for all objects | Expected — primitive fallback activates in Objaverse env |

