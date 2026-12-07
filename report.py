"""Rebuild the six rows of Table 2 from frame-level measurements, using just Python."""
import argparse
import csv
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "results"
SUBJECTS = ("URS08", "URS16", "URS26")
BUDGETS = (16000, 96000)
SPLITS = ("within", "cross")
FIELDS = ("subject", "split", "budget", "selected_step", "frame", "copy_frame",
          "pixels", "windows", "implicit_ssim_sum", "gaussian_ssim_sum", "copy_ssim_sum")


def read_rows(folder):
    """Read each precomputed fold once. Values are sums over windows, not per-frame means."""
    groups = defaultdict(dict)
    for path in sorted(folder.glob("*_windows.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = (row["subject"], row["split"], int(row["budget"]))
                frame = int(row["frame"])
                if frame in groups[key]:
                    raise ValueError(f"Duplicate frame: {key}, frame {frame}")
                step = int(row["selected_step"])
                n, w = int(row["pixels"]), int(row["windows"])
                if not (0 < step <= key[2] and 0 <= w <= n):
                    raise ValueError(f"Invalid counts or step in {path.name}, frame {frame}")
                for method in ("implicit", "gaussian", "copy"):
                    if not abs(float(row[method + "_ssim_sum"])) <= w + 1e-6:
                        raise ValueError(f"Invalid SSIM sum for {method}, frame {frame}")
                groups[key][frame] = row
    return groups


def build_table(folder, subjects=SUBJECTS):
    data = read_rows(folder)
    selected = {}
    rows = []
    for split in SPLITS:
        for subject in subjects:
            by_budget = {}
            for budget in BUDGETS:
                key = (subject, split, budget)
                if key not in data:
                    raise ValueError(f"Missing {key} in {folder}. Run both budgets for each subject.")
                group = data[key]
                steps = {int(r["selected_step"]) for r in group.values()}
                if len(steps) != 1:
                    raise ValueError(f"Different checkpoints across frames for {key}")
                step = steps.pop()
                if selected.setdefault((subject, budget), step) != step:
                    raise ValueError(f"Different checkpoints across frames or sweeps for {key}")
                by_budget[budget] = group
            low, high = by_budget.values()
            if low.keys() != high.keys():
                raise ValueError("The two runs evaluated different frames")
            for frame, a in low.items():
                b = high[frame]
                for name in ("windows", "pixels", "copy_frame", "copy_ssim_sum", "gaussian_ssim_sum"):
                    if not isclose(float(a[name]), float(b[name]), rel_tol=1e-10, abs_tol=1e-9):
                        raise ValueError(f"Baseline or support mismatch at {subject}/{split}/{frame}: {name}")
            windows = sum(int(r["windows"]) for r in high.values())
            if not windows:
                raise ValueError(f"No valid windows in {subject}/{split}")

            def mean(group, method):
                total = fsum(float(r[method + "_ssim_sum"]) for r in group.values())
                return f"{total / windows:.3f}"

            rows.append(dict(sweep="Same" if split == "within" else "Second", subject=subject,
                             frames=sum(int(r["windows"]) > 0 for r in high.values()),
                             copy=mean(high, "copy"), gaussian=mean(high, "gaussian"),
                             implicit_16000=mean(low, "implicit"), implicit_96000=mean(high, "implicit")))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=REFERENCE)
    p.add_argument("--subject", choices=SUBJECTS, help="Build only one participant's two rows")
    p.add_argument("--output", type=Path, help="Save as CSV")
    args = p.parse_args()
    rows = build_table(args.input, [args.subject] if args.subject else SUBJECTS)
    print("Sweep    Subject  Frames    Copy  Gaussian  ImplicitVol-16k  ImplicitVol-96k")
    for row in rows:
        print("{sweep:<8} {subject:<8} {frames:>6} {copy:>7} {gaussian:>9} "
              "{implicit_16000:>16} {implicit_96000:>16}".format(**row))
    if args.input.resolve() == REFERENCE.resolve():
        with (REFERENCE / "table2.csv").open(encoding="utf-8", newline="") as f:
            expected = [r for r in csv.DictReader(f) if not args.subject or r["subject"] == args.subject]
        if [{k: str(v) for k, v in r.items()} for r in rows] != expected:
            raise ValueError("Computed scores do not match the report")
        print("All displayed entries match Table 2.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
