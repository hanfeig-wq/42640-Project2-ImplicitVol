"""Train a separate, fixed-pose ultrasound intensity field for each sweep.

The model follows Yeung et al., Medical Image Analysis 94 (2024), 103147.
Reference implementation: https://github.com/pakheiyeung/ImplicitVol
at 996f6ea5a4c818b150333890c2db9feb6346e2f6. This implementation keeps
the parameter names used by the original model for checkpoint compatibility.

For a world position p in mm, x = (p - c) / s uses a centre c (3,) and
radius s from training-frame corners. A patch batch has shape (8,24,24,3)
before encoding and (8,24,24,63) afterwards. The network predicts one
grey level for each point. The training target is the measured intensity
divided by 255. Probe poses stay fixed. CT and labels do not enter the loss.
"""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
SCANS = ("H1_sparse_holdout", "URS16_H3_wake_fixed", "URS26_R1_sparse_holdout")
HEIGHT, WIDTH = 195, 98
PATCH, BATCH = 24, 8
VALIDATE_EVERY = 1000
SEED = 10


def encode(x):
    """γ(x) = [x, sin(2^k x), cos(2^k x) for k = 0,...,9], no factor of π."""
    channels = [x]
    for k in range(10):
        phase = x * (1 << k)
        channels.extend((phase.sin(), phase.cos()))
    return torch.cat(channels, dim=-1)


class SineLayer(nn.Module):
    """h(a) = sin(ω(Wa + b)). The first layer uses ω = 30, all others 1."""

    def __init__(self, inputs, outputs=128, first=False):
        super().__init__()
        self.layer = nn.Linear(inputs, outputs)
        self.omega = 30.0 if first else 1.0
        bound = 1.0 / inputs if first else math.sqrt(6.0 / inputs)
        for parameter in self.layer.parameters():
            nn.init.uniform_(parameter, -bound, bound)

    def forward(self, x):
        return (self.omega * self.layer(x)).sin()


class IntensityField(nn.Module):
    """Two groups of four sine layers, a skip connection and a scalar head."""

    def __init__(self):
        super().__init__()
        self.layers0 = self.block(63, first=True)
        self.layers1 = self.block(128 + 63, first=False)
        self.fc_feature = nn.Linear(128, 128)
        self.img_layers = SineLayer(128, 64)
        self.fc_img = nn.Linear(64, 1)

    @staticmethod
    def block(inputs, first):
        return nn.Sequential(SineLayer(inputs, first=first), *(SineLayer(128) for _ in range(3)))

    def forward(self, encoded):
        first = self.layers0(encoded)
        second = self.layers1(torch.cat((first, encoded), dim=-1))
        return self.fc_img(self.img_layers(self.fc_feature(second)))


class PatchSSIM(nn.Module):
    """Mean local SSIM of two (B,1,H,W) arrays in unit intensity scale.

    G is a normalised 5 × 5 Gaussian with σ = 1.5 pixels and zero padding.
    μx = G*x, σxy = G*(xy) - μx μy. The two SSIM factors compare local
    means and covariances. Evaluation near bone uses its own validity mask.
    """

    def __init__(self):
        super().__init__()
        g = torch.tensor([math.exp(-d*d / 4.5) for d in range(-2, 3)], dtype=torch.float32)
        g = (g / g.sum()).view(5, 1)
        self.register_buffer("kernel", (g @ g.T).reshape(1, 1, 5, 5))

    def smooth(self, x):
        return F.conv2d(x, self.kernel, padding=2)

    def forward(self, x, y):
        mx, my = self.smooth(x), self.smooth(y)
        mx2, my2, product = mx.square(), my.square(), mx * my
        vx = self.smooth(x * x) - mx2
        vy = self.smooth(y * y) - my2
        cov = self.smooth(x * y) - product
        c1, c2 = 0.01**2, 0.03**2
        numerator = (2 * product + c1) * (2 * cov + c2)
        denominator = (mx2 + my2 + c1) * (vx + vy + c2)
        return (numerator / denominator).mean()


def load_model(checkpoint, device="cpu", *, trusted_legacy=False):
    """Load local weights. Only opt into pickle for trusted original project runs."""
    legacy = trusted_legacy or os.environ.get("IMPLICITVOL_TRUST_LEGACY") == "1"
    saved = torch.load(checkpoint, map_location=device, weights_only=not legacy)
    model = IntensityField().to(device)
    model.load_state_dict(saved["model_state"])
    return model.eval(), saved


@torch.no_grad()
def predict_world(model, points_mm, center_mm, scale_mm, device, batch_size=32768):
    """Query N points in mm and return a flat, unclipped array of N predictions."""
    model.eval()
    points = np.asarray(points_mm, dtype=np.float32).reshape(-1, 3)
    values = np.empty(len(points), dtype=np.float32)
    if batch_size < 1 or scale_mm <= 0:
        raise ValueError("batch_size and scale_mm must be positive")
    for start in range(0, len(points), batch_size):
        part = slice(start, start + batch_size)
        x = (points[part] - np.asarray(center_mm)) / float(scale_mm)
        tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
        values[part] = model(encode(tensor)).flatten().cpu().numpy()
    return values


@torch.no_grad()
def validation(model, positions, images, metric, device):
    """Compute one full-image SSIM per validation frame, then average over frames."""
    model.eval()
    scores = []
    for xyz, raw in zip(positions, images, strict=True):
        x = torch.as_tensor(xyz, device=device, dtype=torch.float32)
        pred = model(encode(x)).reshape(1, 1, HEIGHT, WIDTH)
        target = torch.as_tensor(raw, device=device)[None, None] / 255.0
        scores.append(float(metric(pred, target)))
    return float(np.mean(scores))


def sample_patches(positions, images):
    """Choose one frame and a valid top-left pixel for each of eight patches."""
    device = images.device
    frame = torch.randint(len(images), (BATCH,), device=device)[:, None, None]
    row = torch.randint(HEIGHT - PATCH + 1, (BATCH, 1, 1), device=device)
    col = torch.randint(WIDTH - PATCH + 1, (BATCH, 1, 1), device=device)
    offset = torch.arange(PATCH, device=device)
    index = (frame, row + offset[None, :, None], col + offset[None, None, :])
    return positions[index], images[index][:, None]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(scan, steps, output_root, device, overwrite=False, cache_dir=ROOT / "cache"):
    """One independent fit. The two budgets use different cosine schedules."""
    from prepare_data import coords_for, load_data

    out = output_root / str(steps) / scan / "fixed"
    if (out / "completed.json").is_file() and (out / "best.pt").is_file() and not overwrite:
        print(f"Skipping completed run for {scan}, {steps} updates")
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "completed.json").unlink(missing_ok=True)
    started = time.perf_counter()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = load_data(scan, cache_dir=cache_dir)
    center, scale = data["center_mm"], float(data["scale_mm"])

    def positions(split):
        world = coords_for(data[split + "_transforms"], data["spacing"])
        return ((world - center) / scale).astype(np.float32)

    images = torch.as_tensor(data["train_images"], dtype=torch.float32, device=device) / 255.0
    xyz = torch.as_tensor(positions("train"), device=device).reshape(-1, HEIGHT, WIDTH, 3)
    val_xyz = positions("val")
    if not len(val_xyz) or images.shape != xyz.shape[:-1] or not len(images):
        raise ValueError(f"Invalid training or validation arrays for {scan}")

    model = IntensityField().to(device)
    # The first prediction is the training mean at every position.
    initial_mean = float(images.mean())
    nn.init.zeros_(model.fc_img.weight)
    nn.init.constant_(model.fc_img.bias, initial_mean)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    metric = PatchSSIM().to(device)
    config = {
        "scan": scan, "mode": "fixed", "seed": SEED, "steps": steps,
        "train_frames": len(images), "validation_frames": len(val_xyz),
        "image_shape": [HEIGHT, WIDTH], "batch_patches": BATCH, "patch_shape": [PATCH, PATCH],
        "center_mm": center.tolist(), "scale_mm": scale, "learning_rate": 0.001,
        "lr_schedule": "cosine to 0.0001", "loss": "1 - SSIM, 5x5, sigma 1.5",
        "initialization": "training-mean", "initial_output_mean_0_1": initial_mean,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "device": device, "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    }
    save_json(out / "config.json", config)
    print(f"Training {scan} on {device} for {steps} updates", flush=True)
    history, best = [], None
    loss_total, count = 0.0, 0
    for step in range(1, steps + 1):
        model.train()
        patch_xyz, target = sample_patches(xyz, images)
        prediction = model(encode(patch_xyz)).movedim(-1, 1)
        loss = 1.0 - metric(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        # Set the learning rate for the next update.
        optimizer.param_groups[0]["lr"] = 1e-4 + (0.001 - 1e-4) * (1 + np.cos(np.pi * step / steps)) / 2
        loss_total += float(loss.detach())
        count += 1
        if step % VALIDATE_EVERY and step != steps:
            continue
        score = validation(model, val_xyz, data["val_images"], metric, device)
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite validation SSIM at step {step}")
        record = {"step": step, "mean_full_ssim": score, "training_patch_loss": loss_total / count,
                  "elapsed_s": time.perf_counter() - started}
        history.append(record)
        saved = {"model_state": model.state_dict(), "config": config, "step": step,
                 "center_mm": center.tolist(), "scale_mm": scale, "validation": record,
                 "train_frame_ids": data["train_frame_ids"].tolist()}
        if best is None or score > best["mean_full_ssim"]:
            best = record
            torch.save(saved, out / "best.pt")
        torch.save(saved, out / "last.pt")
        save_json(out / "history.json", history)
        print(f"{scan} {step}/{steps}  validation SSIM {score:.6f}  best step {best['step']}", flush=True)
        loss_total, count = 0.0, 0

    save_json(out / "completed.json", {**config, "best_step": best["step"],
              "best_validation": best, "elapsed_s": time.perf_counter() - started})


def self_test():
    """CPU-only checks with synthetic coordinates and targets."""
    torch.manual_seed(SEED)
    model = IntensityField()
    assert sum(p.numel() for p in model.parameters()) == 156673
    x = torch.rand(2, HEIGHT, WIDTH, 3)
    points, target = sample_patches(x, x[..., 0])
    assert points.shape == (8, 24, 24, 3) and torch.equal(points[..., 0], target[:, 0])
    encoded = encode(points)
    assert encoded.shape == (8, 24, 24, 63)
    assert torch.allclose(encoded[..., 3:6], points.sin())
    metric = PatchSSIM()
    assert abs(float(metric(target, target)) - 1.0) < 1e-6
    loss = 1.0 - metric(model(encoded).movedim(-1, 1), target)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print("Passed model, patch sampling, positional encoding, SSIM and gradient checks.")


def main():
    parser = argparse.ArgumentParser(description="Train fixed-pose lumbar ImplicitVol models.")
    parser.add_argument("--scans", nargs="+", choices=SCANS, default=SCANS)
    parser.add_argument("--steps", type=int, default=16000, help="Report budgets are 16000 and 96000.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--overwrite", action="store_true", help="Repeat already completed fits.")
    parser.add_argument("--self-test", action="store_true", help="Run CPU checks without data.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(4)
    if args.self_test:
        self_test()
        return
    for scan in args.scans:
        train(scan, args.steps, args.output_root, args.device, args.overwrite, args.cache_dir)


if __name__ == "__main__":
    main()
