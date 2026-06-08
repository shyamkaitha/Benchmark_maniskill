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
