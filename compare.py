"""Draw the two matched rows of ultrasound images in the course report."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

from report import BUDGETS, HERE, SUBJECTS


def region(data, width=540, height=255):
    """Map a 36 mm x 17 mm field to a canvas with 15 pixels per millimetre."""
    dx, dy = data["spacing_mm"]
    cy = np.median(np.where(data["roi"])[0])
    cx = (data["roi"].shape[1] - 1) / 2
    y = np.rint(cy + ((np.arange(height)+.5)/height-.5) * 17/dy).astype(int)
    x = np.rint(cx + ((np.arange(width)+.5)/width-.5) * 36/dx).astype(int)
    h, w = data["roi"].shape
    if y.min() < 0 or y.max() >= h or x.min() < 0 or x.max() >= w:
        raise ValueError("Display region would extend outside the scan")
    return np.ix_(y, x)


def compare(folder, subject, budget):
    font_path = font_manager.findfont(font_manager.FontProperties(
        family=["Times New Roman", "Liberation Serif", "DejaVu Serif"]))
    font = ImageFont.truetype(font_path, 48)
    w, h, gap, left, top = 540, 255, 12, 324, 72
    canvas = Image.new("L", (left+4*w+3*gap, top+2*h+gap), 255)
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(["Measured", "ImplicitVol", "Gaussian", "Copied frame"]):
        draw.text((left+j*(w+gap)+w/2, 32), title, 0, font=font, anchor="mm")
    for i, split in enumerate(["within", "cross"]):
        y = top+i*(h+gap)
        draw.text((0, y+h/2), ["Same sweep", "New sweep"][i], 0, font=font, anchor="lm")
        with np.load(folder / f"{subject}_{split}_{budget}_example.npz") as data:
            crop = region(data)
            for j, method in enumerate(["measured", "fixed", "gaussian", "copy"]):
                z = data[method][crop]
                ok = data["support"][crop] if j else np.ones(z.shape, bool)
                pixels = np.rint(np.where(ok, np.clip(z, 0, 255), 227)).astype("uint8")
                canvas.paste(Image.fromarray(pixels), (left+j*(w+gap), y))
    output = folder / f"{subject}_{budget}_comparison.png"
    canvas.save(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", choices=SUBJECTS, default="URS26")
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=96000)
    parser.add_argument("--input", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    print(compare(args.input, args.subject, args.budget))
