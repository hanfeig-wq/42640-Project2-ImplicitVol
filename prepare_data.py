"""Build the six offline data caches used by the tracked lumbar ImplicitVol trial."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import io
from pathlib import Path, PurePosixPath
import re
import tempfile
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation
import yaml

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CACHE = HERE / "cache"
SCHEMA_VERSION = 1
CROP = (slice(150, 930), slice(550, 940))
FULL_SHAPE = (1080, 1920)
PIXEL_STEP = 4
SAMPLE_SHAPE = (195, 98)

# Source cache name, original scan, repeat scan, camera-to-robot calibration.
CASES = {
    "URS08": ("H1_sparse_holdout", "H1", "R2", "T_R_C_URS7-10.npy"),
    "URS16": ("URS16_H3_wake_fixed", "URS16_H3", "URS16_R1", "T_R_C_URS16.npy"),
    "URS26": ("URS26_R1_sparse_holdout", "URS26_R1", "URS26_H3", "T_R_C_URS26-29.npy"),
}
SOURCES = {source: alias for alias, source, _, _ in CASES.values()}
TARGETS = {target: filename for _, _, target, filename in CASES.values()}
SCAN_NAMES = tuple(name for _, source, target, _ in CASES.values() for name in (source, target))
HANDHELD = {"H1", "URS16_H3", "URS26_H3"}


def annotation_index(archive):
    manifest, = [n for n in archive.namelist() if n.endswith("/data_list.txt")]
    label_dir = str(PurePosixPath(manifest).parent / "Labels")
    index = {}
    for line in archive.read(manifest).decode("utf-8-sig").splitlines():
        if not line or line.startswith("#"):
            continue
        image, mask, _, original = line.split("\t")
        frame_id = int(PurePosixPath(original).stem)
        if frame_id in index:
            raise ValueError("Repeated annotation frame")
        index[frame_id] = (f"{label_dir}/{image}", f"{label_dir}/{mask}")
    if not index:
        raise ValueError("No annotations")
    return index


def read_annotator_image(archive, name):
    header = dict(line.strip().split(" = ", 1) for line in
                  archive.read(name).decode().splitlines() if " = " in line)
    if (header.get("NDims") != "2" or header["ElementType"] != "MET_UCHAR"
            or header.get("ElementNumberOfChannels", "1") != "1"
            or header.get("BinaryData", "True") != "True"):
        raise ValueError(f"Unexpected MetaImage format: {name}")
    size = tuple(map(int, header["DimSize"].split()))[::-1]
    if size != FULL_SHAPE:
        raise ValueError(f"Unexpected image shape: {size}")
    raw_file = PurePosixPath(name).parent / header["ElementDataFile"]
    pixels = archive.read(str(raw_file))
    if header.get("CompressedData") == "True":
        pixels = zlib.decompress(pixels)
    # Verified by comparing annotation images with the mapped original PNGs.
    return np.frombuffer(pixels, dtype=np.uint8).reshape(size)[::-1]


def pose_matrices(pose_log, handheld):
    records = [row.split() for row in pose_log.decode("utf-8-sig").splitlines() if row.strip()]
    columns = 15 if handheld else 7
    if not records or any(len(row) != columns for row in records):
        raise ValueError(f"Expected exactly {columns} fields per pose row")
    timestamps = np.array([int(row[-1]) for row in records], dtype=np.int64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Pose timestamps are not strictly increasing")
    poses = np.array([row[:-1] for row in records], dtype=np.float64)
    pose = np.repeat(np.eye(4)[None], len(poses), axis=0)
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite probe pose")
    if handheld:
        quaternions = poses[:, 3:7]
        if np.max(np.abs(np.linalg.norm(quaternions, axis=1) - 1)) > 1e-3:
            raise ValueError("Unexpected quaternion norm")
        pose[:, :3, :3] = Rotation.from_quat(quaternions).as_matrix()
        pose[:, :3, 3] = poses[:, :3]
    else:
        # Robotic positions are in metres and the angles are in radians.
        pose[:, :3, :3] = Rotation.from_euler("xyz", poses[:, 3:6]).as_matrix()
        pose[:, :3, 3] = 1000.0 * poses[:, :3]
    return pose, timestamps, columns


def get_calibration(handheld, data_dir=DATA):
    with ZipFile(data_dir / "calibration.zip") as archive:
        member, = [name for name in archive.namelist() if name.endswith("US_calibration.yaml")]
        calibration = yaml.safe_load(archive.read(member))
    section = calibration["handheld" if handheld else "robotic"]
    transform = np.asarray(section["T_SI"], dtype=float)
    if transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError("Unexpected spatial calibration matrix")
    axes = transform[:3, :3]
    # The released calibration uses an orthonormal image basis with determinant -1.
    # Keep its in-plane axes: every input lies on z=0. Pose rotations remain proper.
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
        raise ValueError("Calibration axes are not orthonormal")
    return transform, np.array([section["S_x"], section["S_y"]])


def scan_members(archive, scan):
    """Find and validate the frame numbering from the archive directory."""
    modality = "HUS" if scan in HANDHELD else "RUS"
    frame_pattern = re.compile(rf"(?:^|/){modality}/(\d+)\.png$", re.IGNORECASE)
    frames = {}
    for name in archive.namelist():
        match = frame_pattern.search(name)
        if match:
            frame = int(match[1])
            if frame in frames:
                raise ValueError(f"Repeated frame number {frame}")
            frames[frame] = name
    pose, = [name for name in archive.namelist() if name.endswith(f"{modality}_pose.txt")]
    if not frames:
        raise ValueError("No scan frames found")
    return frames, pose


def coords_for(transforms, spacing, center_mm=None, scale_mm=None):
    """Return (frames,19110,3) float32 pixel coordinates, mm by default.

    q(u,v)=[s_x*u,s_y*v,0,1]^T, p=Tq, where u=0,4,...,388 and
    v=0,4,...,776. With center and scale, return x=(p-center)/scale.
    The optional normalization is shared and isotropic, never per frame.
    """
    t = np.asarray(transforms, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    if t.ndim != 3 or t.shape[1:] != (4, 4) or spacing.shape != (2,):
        raise ValueError("Expected transforms (frames,4,4), spacing (2,)")
    row, col = np.mgrid[0:780:PIXEL_STEP, 0:390:PIXEL_STEP]
    u, v = col.ravel(), row.ravel()
    p = (t[:, None, :3, 0] * (u * spacing[0])[None, :, None]
         + t[:, None, :3, 1] * (v * spacing[1])[None, :, None]
         + t[:, None, :3, 3])
    if (center_mm is None) != (scale_mm is None):
        raise ValueError("Provide both center_mm and scale_mm, or neither")
    if center_mm is not None:
        p = (p - np.asarray(center_mm)) / float(scale_mm)
    return p.astype(np.float32)


def training_normalization(transforms, spacing):
    """Bounding-box center and maximum Euclidean radius from train corners.

    corners has shape (K,4,3). c=(min(corners)+max(corners))/2.
    scale=max_i ||corners_i-c||_2. The input corners then have norm <= 1.
    """
    t = np.asarray(transforms, dtype=np.float64)
    u = np.array([0., 388., 0., 388.])
    v = np.array([0., 0., 776., 776.])
    corners = (t[:, None, :3, 0] * (u * spacing[0])[None, :, None]
               + t[:, None, :3, 1] * (v * spacing[1])[None, :, None]
               + t[:, None, :3, 3])
    low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    center = (low + high) / 2
    scale = float(np.linalg.norm(corners - center, axis=2).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training extent")
    return center, scale, low, high


def _read_png(archive, member):
    with Image.open(io.BytesIO(archive.read(member))) as image:
        if image.size != FULL_SHAPE[::-1]:
            raise ValueError(f"Unexpected original frame size {image.size}")
        return np.asarray(image.convert("L"))[CROP][::4, ::4].copy()


def build_split(total, annotated):
    """Use every eligible raw frame after guarding the two held-out sets."""
    ids = np.asarray(sorted(annotated), dtype=np.int64)
    test, val = ids[2::20], ids[10::20]
    excluded = np.unique(np.r_[test, val][:, None] + [-1, 0, 1])
    train = np.setdiff1d(np.arange(total, dtype=np.int64), excluded)
    if not all(map(len, (train, val, test))):
        raise ValueError("At least one split is empty")
    return {"train": train, "val": val, "test": test}, excluded


def reference_ids(total, annotated):
    """Recreate the earlier training subset used for coordinate scaling only."""
    a = np.asarray(sorted(annotated), dtype=np.int64)
    guarded = np.r_[a[2::5], a[0::5]][:, None] + [-1, 0, 1]
    pool = np.setdiff1d(np.arange(total), guarded.ravel())
    locations = np.floor((np.arange(len(a)) + 0.5) * len(pool) / len(a)).astype(int)
    return pool[locations]


def _raw_inputs(scan, folder, stack):
    path = folder / f"{scan}_scan.zip"
    if scan in TARGETS and not path.is_file():
        # For repeat sweeps, the labels archive contains all required images.
        pose = folder / f"{scan}_source_members" / "pose.txt"
        if not pose.is_file():
            raise FileNotFoundError(f"Provide {path} or {pose}")
        return None, {}, pose.read_bytes()
    raw = stack.enter_context(ZipFile(path))
    frames, pose_name = scan_members(raw, scan)
    if sorted(frames) != list(range(len(frames))):
        raise ValueError(f"{scan}: expected consecutive PNG numbers starting at zero")
    return raw, frames, raw.read(pose_name)


def _cross_transform(scan, folder):
    """Map coordinates from the target sweep into the source coordinate system."""
    with ZipFile(folder / "calibration.zip") as calibration:
        member = "US_calibration/frame_transforms/" + TARGETS[scan]
        matrix = np.load(io.BytesIO(calibration.read(member)), allow_pickle=False)
    if matrix.shape != (4, 4) or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3],
                                                  np.eye(3), atol=1e-5):
        raise ValueError(f"Invalid frame transform for {scan}")
    return matrix if scan in HANDHELD else np.linalg.inv(matrix)


def _labelled_image(labels, pair, spacing):
    ref, mask = pair
    image = read_annotator_image(labels, ref)[CROP][::4, ::4]
    bone = read_annotator_image(labels, mask)[CROP] == 2
    region = distance_transform_edt(~bone, sampling=spacing[::-1]) <= 5 if bone.any() else bone
    return image, region[::4, ::4]


def build_arrays(scan, data_dir=DATA):
    """Decode one scan. All transforms are expressed in its source sweep frame."""
    folder = Path(data_dir)
    if scan not in SCAN_NAMES:
        raise ValueError(f"Unknown scan {scan}")
    handheld = scan in HANDHELD
    cal, spacing = get_calibration(handheld, folder)
    with ExitStack() as stack:
        raw, frames, pose_log = _raw_inputs(scan, folder, stack)
        poses, times, _ = pose_matrices(pose_log, handheld)
        if raw is not None and len(frames) - len(poses) != int(scan == "R2"):
            raise ValueError(f"{scan}: unexpected difference in frame and pose counts")
        if scan == "R2":
            if len(poses) != 3382:
                raise ValueError("The published R2 scan has 3,382 pose rows")
            print("R2: matching images and poses by row, omitting the unmatched last image.")
        labels = stack.enter_context(ZipFile(folder / f"{scan}_labels.zip"))
        annotated = annotation_index(labels)
        if min(annotated) < 0 or max(annotated) >= len(poses):
            raise ValueError(f"{scan}: labelled frame has no corresponding pose")
        arrays = dict(spacing=spacing, schema_version=np.asarray(SCHEMA_VERSION))
        if scan in TARGETS:
            transforms = _cross_transform(scan, folder) @ poses @ cal
            groups = {"test": np.asarray(sorted(annotated), dtype=np.int64)}
        else:
            transforms = poses @ cal
            groups, excluded = build_split(len(poses), annotated)
            train = groups["train"]
            center, scale, low, high = training_normalization(transforms[train], spacing)
            if scan in ("H1", "URS26_R1"):
                ref = reference_ids(len(poses), annotated)
                if not np.isin(ref, train).all():
                    raise ValueError("Scaling subset overlaps the holdout guard")
                center, scale, _, _ = training_normalization(transforms[ref], spacing)
            arrays.update(center_mm=center, scale_mm=np.asarray(scale),
                          train_bounds_min_mm=low, train_bounds_max_mm=high,
                          candidate_frame_ids=train, excluded_frame_ids=excluded)
        for split, ids in groups.items():
            images = np.empty((len(ids), *SAMPLE_SHAPE), dtype=np.uint8)
            if split != "train":
                roi = np.empty_like(images, dtype=bool)
                arrays[f"{split}_roi"] = roi
            for i, fid in enumerate(ids):
                if split == "train":
                    images[i] = _read_png(raw, frames[fid])
                else:
                    images[i], roi[i] = _labelled_image(labels, annotated[fid], spacing)
                    if raw is not None and i in (0, len(ids) // 2, len(ids) - 1):
                        np.testing.assert_array_equal(images[i], _read_png(raw, frames[fid]))
            arrays[f"{split}_images"] = images
            arrays[f"{split}_transforms"] = transforms[ids]
            arrays[f"{split}_frame_ids"] = ids
            arrays[f"{split}_times_s"] = (times[ids] - times[0]) / 1e9
    return arrays


def _cache_name(scan):
    if scan in SCAN_NAMES:
        return SOURCES.get(scan, scan)
    if scan in SOURCES.values():
        return scan
    raise ValueError(f"Unknown scan or cache name: {scan}")


def prepare(scan, data_dir=DATA, cache_dir=CACHE):
    """Build one cache, then atomically replace only that generated file."""
    alias = _cache_name(scan)
    scan = next((key for key, value in SOURCES.items() if value == alias), scan)
    output = Path(cache_dir) / (alias + ".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {scan} ...", flush=True)
    arrays = build_arrays(scan, data_dir)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as fp:
        temp = Path(fp.name)
    try:
        np.savez_compressed(temp, **arrays)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    counts = {k: len(v) for k, v in arrays.items() if k.endswith("_images")}
    print(output.name, counts, flush=True)
    return output


def load_data(scan, prepare_if_missing=False, cache_dir=CACHE, data_dir=DATA):
    """Load a scan by its raw name or its training cache alias."""
    path = Path(cache_dir) / (_cache_name(scan) + ".npz")
    if not path.exists():
        if not prepare_if_missing:
            raise FileNotFoundError(f"Missing {path}. Run prepare_data.py first.")
        prepare(scan, data_dir, cache_dir)
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    if int(arrays["schema_version"]) != SCHEMA_VERSION:
        raise ValueError("Cache version mismatch")
    return arrays


def self_test():
    transform = np.eye(4)[None]
    spacing = np.ones(2)
    points = coords_for(transform, spacing)
    assert points.shape == (1, 19110, 3)
    np.testing.assert_array_equal(points[0, [0, 97, -1]], [[0, 0, 0], [388, 0, 0], [388, 776, 0]])
    center, scale, _, _ = training_normalization(transform, spacing)
    assert np.linalg.norm(coords_for(transform, spacing, center, scale), axis=-1).max() <= 1.000001
    splits, excluded = build_split(1000, np.arange(0, 1000, 4))
    assert not np.intersect1d(splits["train"], excluded).size
    assert not np.intersect1d(splits["val"], splits["test"]).size
    assert np.isin(reference_ids(1000, np.arange(0, 1000, 4)), splits["train"]).all()
    print("Data preparation checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scans", nargs="+", default=SCAN_NAMES, choices=SCAN_NAMES)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        for scan in args.scans:
            prepare(scan, args.data_dir, args.cache_dir)
