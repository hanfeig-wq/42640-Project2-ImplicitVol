"""Sample the fitted field on a 1 mm grid and a held-out scan plane.

At index (i,j,k), p = origin_mm + (i,j,k) mm and intensity = 255 f(p).
Only voxels within 2 mm of an occupied training voxel are retained. The
slice is a direct query of f at calibrated pixel coordinates, not a MIP.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import gaussian_grid
from prepare_data import CACHE, CASES, PIXEL_STEP, SAMPLE_SHAPE, coords_for, load_data
from train_implicitvol import load_model, predict_world

ROOT = Path(__file__).resolve().parent


def preview(path, data, volume, origin, plane, image):
    """Use one orthographic camera for both the measured planes and the MIP."""
    from matplotlib.figure import Figure
    from matplotlib.transforms import Affine2D

    # Columns u and rows v lie in the image plane. Tilt the camera by 45°.
    u, v = plane[:3, :2].T
    camera = np.stack([(u + np.cross(u, v)) / np.sqrt(2), v])
    pitch = PIXEL_STEP * data["spacing"]
    height, width = image.shape
    corners = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1], [0, 0]])

    def project(transform):
        matrix = camera @ (transform[:3, :2] * pitch)
        offset = camera @ (transform[:3, 3] - origin)
        return Affine2D.from_values(*matrix.T.ravel(), *offset)

    # Maximise intensity along each viewing ray, binning in 1 mm screen pixels.
    valid = np.isfinite(volume)
    xy = np.rint(np.argwhere(valid) @ camera.T).astype(int)
    lo, hi = xy.min(0), xy.max(0)
    mip = np.full(tuple((hi-lo+1)[::-1]), np.nan, np.float32)
    np.fmax.at(mip, tuple((xy-lo).T[::-1]), volume[valid])
    aspect = (hi[0] - lo[0] + 4) / (hi[1] - lo[1] + 4)
    slice_aspect = width * pitch[0] / (height * pitch[1])
    widths = [aspect, aspect, slice_aspect]
    fig = Figure(figsize=(11, 11 / sum(widths) + .4), layout="constrained")
    left, mid, right = fig.subplots(1, 3, width_ratios=widths)
    grey = dict(cmap="gray", vmin=0, vmax=200, origin="upper", interpolation="nearest")
    for i in np.linspace(0, len(data["train_images"])-1, 9, dtype=int):
        transform = project(data["train_transforms"][i])
        left.imshow(data["train_images"][i], transform=transform + left.transData, **grey)
        left.plot(*transform.transform(corners).T, color="silver", lw=.5)
    mid.imshow(mip, extent=(lo[0]-.5, hi[0]+.5, hi[1]+.5, lo[1]-.5), **grey)
    for ax in (left, mid):
        ax.plot(*project(plane).transform(corners).T, color="#27dbbe", lw=1.6)
        ax.set(xlim=(lo[0]-2, hi[0]+2), ylim=(hi[1]+2, lo[1]-2))
    right.imshow(image, aspect=pitch[1]/pitch[0], **grey)
    for ax, title in zip((left, mid, right), ("Tracked training planes", "Maximum intensity projection",
                                              "Predicted slice")):
        ax.set(title=title, xticks=[], yticks=[], facecolor="#111820", anchor="N")
        for edge in ax.spines.values():
            edge.set_visible(False)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", choices=CASES, default="URS08")
    parser.add_argument("--budget", type=int, default=96000)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--preview", action="store_true", help="Also save a three-panel PNG")
    args = parser.parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    alias = CASES[args.subject][0]
    data = load_data(alias, cache_dir=args.cache_dir)
    ckpt = args.checkpoint or args.runs_dir / str(args.budget) / alias / "fixed" / "best.pt"
    model, meta = load_model(ckpt, device)
    if meta["config"]["scan"] != alias or meta["config"]["steps"] != args.budget:
        raise ValueError("Checkpoint does not match the requested sweep and budget")
    np.testing.assert_allclose(meta["center_mm"], data["center_mm"])
    np.testing.assert_allclose(meta["scale_mm"], data["scale_mm"])

    def query(xyz):
        return 255 * predict_world(model, xyz, data["center_mm"], data["scale_mm"],
                                   device, batch_size=8192)

    grid, origin = gaussian_grid(data["train_images"], data["train_transforms"], data["spacing"])
    support = np.isfinite(grid)
    volume = np.full(grid.shape, np.nan, dtype=np.float32)
    volume[support] = query(np.argwhere(support) + origin)

    # Use the middle held-out plane in temporal order. No test intensities enter the fit.
    i = len(data["test_frame_ids"]) // 2
    plane = data["test_transforms"][i]
    xyz = coords_for(plane[None], data["spacing"])[0]
    index = np.floor(xyz - origin + .5).astype(int)
    keep = np.all((index >= 0) & (index < grid.shape), axis=1)
    keep[keep] = support[tuple(index[keep].T)]
    image = np.where(keep, query(xyz), np.nan).reshape(SAMPLE_SHAPE)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    base = args.output_dir / f"{args.subject}_{args.budget}_volume"
    np.savez_compressed(base.with_suffix(".npz"), intensity_xyz=volume, support_xyz=support,
                        origin_mm=origin, spacing_xyz_mm=np.ones(3), slice_yx=image,
                        slice_to_world=plane, slice_pitch_xy_mm=PIXEL_STEP * data["spacing"],
                        frame_id=data["test_frame_ids"][i], selected_step=meta["step"])
    print(f"{base}.npz: {volume.shape} voxels, {support.sum()} supported, step {meta['step']}")
    if args.preview:
        preview(base.with_suffix(".png"), data, volume, origin, plane, image)


if __name__ == "__main__":
    main()
