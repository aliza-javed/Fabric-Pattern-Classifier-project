"""
Create simple computer-drawn fabric images to TEST the pipeline.

These are not real photos, so a model trained on them will not work well on
real fabric. Use them only to check that training and prediction run, then
replace them with your own photos.

    python make_demo_data.py --out demo_data --per-class 40
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 256


def random_color(rng):
    return tuple(rng.randint(20, 235) for _ in range(3))


def contrasting(color, rng):
    return tuple((c + rng.randint(90, 160)) % 256 for c in color)


def add_texture(img, rng):
    """Light noise and blur so images look a bit like woven cloth."""
    arr = np.asarray(img).astype(np.int16)
    arr += np.random.default_rng(rng.randint(0, 10**6)).integers(-12, 13, arr.shape, dtype=np.int16)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.0)))


def plain(rng):
    return Image.new("RGB", (SIZE, SIZE), random_color(rng))


def striped(rng):
    base, line = random_color(rng), None
    line = contrasting(base, rng)
    img = Image.new("RGB", (SIZE * 2, SIZE * 2), base)
    draw = ImageDraw.Draw(img)
    gap, width = rng.randint(14, 40), rng.randint(3, 12)
    for x in range(0, SIZE * 2, gap):
        draw.rectangle([x, 0, x + width, SIZE * 2], fill=line)
    img = img.rotate(rng.choice([0, 90, rng.uniform(-30, 30)]), fillcolor=base)
    return img.crop((SIZE // 2, SIZE // 2, SIZE * 3 // 2, SIZE * 3 // 2))


def checked(rng):
    a = random_color(rng)
    b = contrasting(a, rng)
    img = Image.new("RGB", (SIZE, SIZE), a)
    draw = ImageDraw.Draw(img)
    cell = rng.randint(16, 48)
    for y in range(0, SIZE, cell):
        for x in range(0, SIZE, cell):
            if (x // cell + y // cell) % 2:
                draw.rectangle([x, y, x + cell, y + cell], fill=b)
    return img


def floral(rng):
    base = random_color(rng)
    img = Image.new("RGB", (SIZE, SIZE), base)
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(6, 14)):
        cx, cy, r = rng.randint(0, SIZE), rng.randint(0, SIZE), rng.randint(10, 26)
        petal = contrasting(base, rng)
        for k in range(rng.randint(5, 7)):
            angle = 2 * np.pi * k / 6
            px, py = cx + r * np.cos(angle), cy + r * np.sin(angle)
            draw.ellipse([px - r * 0.6, py - r * 0.6, px + r * 0.6, py + r * 0.6], fill=petal)
        draw.ellipse([cx - r * 0.4, cy - r * 0.4, cx + r * 0.4, cy + r * 0.4], fill=random_color(rng))
    return img


def embroidered(rng):
    """Plain base with dense small thread-like stitches in a motif."""
    base = random_color(rng)
    img = Image.new("RGB", (SIZE, SIZE), base)
    draw = ImageDraw.Draw(img)
    thread = rng.choice([(220, 190, 90), (240, 240, 240), contrasting(base, rng)])
    cx, cy = rng.randint(60, 196), rng.randint(60, 196)
    for _ in range(rng.randint(300, 600)):
        angle, dist = rng.uniform(0, 2 * np.pi), rng.uniform(0, 90) * rng.random() ** 0.5
        x, y = cx + dist * np.cos(angle), cy + dist * np.sin(angle) * rng.uniform(0.6, 1.0)
        dx, dy = rng.uniform(-4, 4), rng.uniform(-4, 4)
        draw.line([x, y, x + dx, y + dy], fill=thread, width=1)
    return img


PATTERNS = {"plain": plain, "striped": striped, "checked": checked,
            "floral": floral, "embroidered": embroidered}


def main():
    parser = argparse.ArgumentParser(description="Make computer-drawn test images.")
    parser.add_argument("--out", default="demo_data")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    for name, draw_fn in PATTERNS.items():
        folder = Path(args.out) / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            add_texture(draw_fn(rng), rng).save(folder / f"{name}_{i:03d}.jpg", quality=90)
    print(f"Made {args.per_class} images for each of {len(PATTERNS)} classes in {args.out}/")


if __name__ == "__main__":
    main()
