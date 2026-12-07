"""Compare the fitted field, Gaussian averaging and frame copying on both sweeps."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, convolve, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from prepare_data import CACHE, CASES, PIXEL_STEP, SAMPLE_SHAPE, coords_for, load_data
from report import BUDGETS, FIELDS, HERE

# Fixed frame IDs used for the course examples, in (within, cross) order.
EXAMPLES = {"URS08": (1438, 2235), "URS16": (1665, 584), "URS26": (1730, 1394)}


def corners(poses, spacing):
    """Four ordered corners per plane, flattened to (N,12) in millimetres."""
    h, w = SAMPLE_SHAPE
    q = np.array([[0, 0, 0, 1], [w-1, 0, 0, 1], [0, h-1, 0, 1], [w-1, h-1, 0, 1]], float)
    q[:, :2] *= PIXEL_STEP * np.asarray(spacing)
    return (poses @ q.T)[:, :3].transpose(0, 2, 1).reshape(len(poses), 12)


def gaussian_grid(train_images, train_transforms, spacing):
    """Return G = (g * A)/(g * C) on a 1 mm XYZ grid, plus its origin in mm.

    A and C are intensity sums and counts in nearest-centre bins. The Gaussian
    has sigma 1 mm. Exclude centres >2 mm from every occupied voxel.
    """
    if train_images.shape != (len(train_transforms), *SAMPLE_SHAPE):
        raise ValueError("Expected one sampled image per training pose")
    points = corners(train_transforms, spacing).reshape(-1, 3)
    origin = np.floor(points.min(axis=0))
    shape = tuple(np.floor(points.max(axis=0) - origin + 0.5).astype(int) + 1)
    if np.prod(shape) > 12_000_000:
        raise ValueError("Unexpected grid size. Check calibration and pose units.")
    total = np.zeros(shape, np.uint32)
    count = np.zeros(shape, np.uint32)
    v, u = np.indices(SAMPLE_SHAPE)
    u, v = u.ravel() * PIXEL_STEP * spacing[0], v.ravel() * PIXEL_STEP * spacing[1]
    for image, pose in zip(train_images, train_transforms):
        xyz = u[:, None]*pose[:3, 0] + v[:, None]*pose[:3, 1] + pose[:3, 3]
        index = tuple(np.floor(xyz - origin + 0.5).astype(int).T)
        np.add.at(total, index, image.ravel())
        np.add.at(count, index, 1)
    occupied = count > 0
    # The original experiment stored per-voxel means in float32 before filtering.
    mean = np.zeros(shape, np.float32)
    np.divide(total, count, out=mean, where=occupied)
    denominator = gaussian_filter(count.astype(float), 1., mode="constant")
    numerator = gaussian_filter(mean.astype(float)*count, 1., mode="constant")
    keep = (distance_transform_edt(~occupied) <= 2.) & (denominator > 1e-12)
    grid = np.full(shape, np.nan, np.float32)
    np.divide(numerator, denominator, out=grid, where=keep)
    return grid, origin


def query_grid(grid, origin, xyz):
    j = np.floor(xyz - origin + 0.5).astype(int)
    inside = np.all((j >= 0) & (j < grid.shape), axis=1)
    result = np.full(len(j), np.nan, np.float32)
    result[inside] = grid[tuple(j[inside].T)]
    return result.reshape(SAMPLE_SHAPE)


def nearest_frames(source, target, same_sweep):
    """Within a sweep use frame order. Otherwise minimise distance in R^12."""
    ids = source["train_frame_ids"]
    if same_sweep:
        return [np.argmin(abs(ids - fid)) for fid in target["test_frame_ids"]]
    train = corners(source["train_transforms"], source["spacing"])
    query = corners(target["test_transforms"], target["spacing"])
    tree = cKDTree(train)
    distances, indices = tree.query(query, k=2)
    nearest = indices[:, 0].copy()
    for i in np.flatnonzero(distances[:, 0] == distances[:, 1]):
        tied = tree.query_ball_point(query[i], np.nextafter(distances[i, 0], np.inf))
        nearest[i] = min(tied, key=lambda j: (np.linalg.norm(train[j] - query[i]), ids[j]))
    return nearest


def window_sums(measured, predictions, mask):
    """Sum each method's SSIM over the same complete 5 x 5 windows in one image."""
    valid = binary_erosion(mask, structure=np.ones((5, 5), bool))
    n = int(valid.sum())
    if not n:
        return 0, [0.] * len(predictions)
    y, x = np.nonzero(mask)
    crop = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    g = np.exp(-0.5 * (np.arange(-2, 3) / 1.5)**2)
    kernel = np.outer(g, g) / g.sum()**2

    def average(image):
        return convolve(image, kernel, mode="constant")

    a = measured[crop].astype(float) / 255.
    ma = average(a)
    va = np.maximum(0., average(a*a) - ma*ma)
    scores = []
    for pred in predictions:
        if not np.isfinite(pred[mask]).all():
            raise ValueError("Non-finite prediction inside the scoring region")
        b = np.nan_to_num(pred[crop].astype(float)) / 255.
        mb = average(b)
        vb = np.maximum(0., average(b*b) - mb*mb)
        cov = average(a*b) - ma*mb
        ssim = ((2*ma*mb + .01**2) * (2*cov + .03**2)
                / ((ma*ma + mb*mb + .01**2) * (va + vb + .03**2)))
        scores.append(float(ssim[valid[crop]].sum()))
    return n, scores


def score(subject, args):
    from train_implicitvol import load_model, predict_world
    alias, _, repeat, _ = CASES[subject]
    src = load_data(alias, cache_dir=args.cache_dir)
    grid, origin = gaussian_grid(src["train_images"], src["train_transforms"], src["spacing"])
    models = {}
    for budget in args.budgets:
        path = args.runs_dir / str(budget) / alias / "fixed" / "best.pt"
        model, meta = load_model(path, args.device)
        if meta["config"]["scan"] != alias or meta["config"]["steps"] != budget:
            raise ValueError(f"Wrong checkpoint for {subject}, budget {budget}")
        for name in ("center_mm", "scale_mm"):
            np.testing.assert_allclose(np.asarray(meta[name]), src[name])
        models[budget] = model, int(meta["step"])

    for split, example_id in zip(("within", "cross"), EXAMPLES[subject]):
        target = src if split == "within" else load_data(repeat, cache_dir=args.cache_dir)
        neighbors = nearest_frames(src, target, split == "within")
        rows = []
        for i, fid in enumerate(target["test_frame_ids"]):
            xyz = coords_for(target["test_transforms"][i:i+1], target["spacing"])[0]
            measured = target["test_images"][i]
            gaussian = query_grid(grid, origin, xyz)
            copy = src["train_images"][neighbors[i]]
            support = np.isfinite(gaussian)
            roi = target["test_roi"][i]
            mask = support & roi
            # For the displayed example predict the entire slice, otherwise just scored pixels.
            selected = np.ones_like(mask) if fid == example_id else mask
            for budget, (model, step) in models.items():
                pred = np.zeros_like(gaussian)
                if selected.any():
                    pred[selected] = 255 * predict_world(
                        model, xyz[selected.ravel()], src["center_mm"], src["scale_mm"],
                        args.device, batch_size=8192)
                n, sums = window_sums(measured, [pred, gaussian, copy], mask)
                rows.append([subject, split, budget, step, int(fid),
                             int(src["train_frame_ids"][neighbors[i]]), int(mask.sum()), n, *sums])
                if fid == example_id:
                    np.savez_compressed(args.output_dir / f"{subject}_{split}_{budget}_example.npz",
                                        measured=measured, fixed=pred, gaussian=gaussian, copy=copy,
                                        roi=roi, support=support, spacing_mm=PIXEL_STEP*target["spacing"])
        for budget in models:
            dest = args.output_dir / f"{subject}_{split}_{budget}_windows.csv"
            with dest.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                writer.writerows(row for row in rows if row[2] == budget)
            print(f"Wrote {dest}", flush=True)


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subjects", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=BUDGETS)
    p.add_argument("--cache-dir", type=Path, default=CACHE)
    p.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    p.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for subject in args.subjects:
        score(subject, args)


if __name__ == "__main__":
    main()
