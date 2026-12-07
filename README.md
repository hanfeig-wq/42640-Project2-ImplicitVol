# ImplicitVol for tracked lumbar ultrasound

**Hanfei Guo · 42-640 Image-Based Computational Modeling and Analysis · Project 2**

Can a volume fitted to one lumbar ultrasound sweep predict a second sweep of the same volunteer? We tested this with three paired handheld and robotic acquisitions. We adapted [ImplicitVol](https://github.com/pakheiyeung/ImplicitVol/tree/996f6ea5a4c818b150333890c2db9feb6346e2f6) by keeping the measured probe poses fixed. We trained one intensity field per volunteer and compared it with Gaussian averaging and copying a nearby training frame.

## Check the results without training

From this folder, run the following command with Python 3.10 or newer. It uses only the standard library.

```bash
python report.py
```

This recalculates Table 2 from the [per-frame scores](results/frame_windows.csv) and checks every entry against [the report table](results/table2.csv). It takes no ultrasound images or model weights as input. To rerun the image reconstruction, follow the steps below.

## Reconstruction and evaluation

Use a fresh Python environment. For GPU training, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. The original runs used an NVIDIA RTX 5060 Ti. CPU execution is also supported.

```bash
python -m pip install -r requirements.txt
python prepare_data.py --self-test
python train_implicitvol.py --self-test
python -m unittest -v
```

Download the scans, annotations and calibration files listed in [DATA.md](DATA.md) into `data/`. Keep the archives compressed. The following commands prepare all six sweeps, train both budgets, evaluate both tests and save a new results table.

```bash
python prepare_data.py
python train_implicitvol.py --steps 16000
python train_implicitvol.py --steps 96000
python evaluate.py
python report.py --input outputs --output outputs/table2.csv
```

For a smaller run, start with URS08. This example trains one model and evaluates it on the two sweeps. The table command above needs both training budgets.

```bash
python prepare_data.py --scans H1 R2
python train_implicitvol.py --steps 16000 --scans H1_sparse_holdout
python evaluate.py --subjects URS08 --budgets 16000
python compare.py --subject URS08 --budget 16000
python volume.py --subject URS08 --budget 16000 --preview
```

### Visualise the longer runs

```bash
python compare.py --subject URS26 --budget 96000
python volume.py --subject URS08 --budget 96000 --preview
```

- `compare.py` saves two rows of matched 36 × 17 mm image regions, using the example frames from the report. Each row shows the measured image, ImplicitVol prediction, Gaussian estimate and copied frame.
- `volume.py` samples the selected network on a 1 mm grid. Its compressed NumPy file contains the intensity array in $(x,y,z)$ order, the origin in millimetres, voxel spacing, a support mask and a predicted slice with its transform. The optional PNG shows tracked planes, a maximum intensity projection and a reslice. This is a static view of the fitted field.
- Prepared arrays go in `cache/`, checkpoints in `runs/<budget>/<scan>/fixed/`, and newly computed results in `outputs/`. The original table stays in `results/`. Completed training runs are skipped unless `--overwrite` is passed.

## How we measured reconstruction quality

For a tracked pixel at position $p=(x,y,z)$, we fit $f_\theta(p)$ to its measured grey level divided by 255. The normalised coordinates and sine and cosine terms at ten frequencies give $3+2\times3\times10=63$ inputs per point. The network has two blocks of four fully connected layers with 128 units and sine activations. The second block also receives the original encoding. The final layers predict one grey level.

Each update uses eight $24 \times 24$ patches, or 4,608 pixels, from frames of size $195 \times 98$. We use Adam to minimise $1-\mathrm{SSIM}$, where SSIM is the structural similarity index. We evaluate validation frames every 1,000 updates. The checkpoint with the highest mean full-frame validation SSIM is used on both test sets. The two budgets have separate learning rate schedules. On the original GPU, 16,000 updates took about 3 minutes per volunteer and 96,000 took 18–22 minutes.

| Volunteer | Training sweep | Second sweep | Selected step, 16k | Selected step, 96k |
| --- | --- | --- | ---: | ---: |
| URS08 | Handheld 1 | Robotic 2 | 16,000 | 92,000 |
| URS16 | Handheld 3 | Robotic 1 | 9,000 | 72,000 |
| URS26 | Robotic 1 | Handheld 3 | 16,000 | 87,000 |

For Gaussian averaging we divide the smoothed voxel intensity sums by the smoothed counts, using a Gaussian with $\sigma=1$ mm. Frame copying uses the nearest training frame by sequence number on the original sweep. Across sweeps it minimises the Euclidean distance between the four corresponding image corners in 3D.

We score the same pixels for all methods. A pixel must be within 5 mm of a bone label, and its nearest grid centre must be within 2 mm of an occupied training voxel. Only complete $5 \times 5$ windows inside this mask contribute to SSIM. If frame $i$ has $w_i$ valid windows and their SSIM values sum to $S_i$, the reported score is

$$
\mathrm{SSIM}_{\mathrm{pooled}} = \frac{\sum_i S_i}{\sum_i w_i}.
$$

The frame count includes only frames with $w_i>0$. The table measures agreement with acquired ultrasound images. It does not measure surface distance to CT.

## Results

| Sweep | Volunteer | Frames | Frame copy | Gaussian | ImplicitVol 16k | ImplicitVol 96k |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Same | URS08 | 16 | 0.744 | 0.525 | 0.540 | 0.601 |
| Same | URS16 | 15 | 0.589 | 0.517 | 0.514 | 0.510 |
| Same | URS26 | 18 | 0.583 | 0.369 | 0.374 | 0.441 |
| Second | URS08 | 300 | 0.490 | 0.365 | 0.321 | 0.258 |
| Second | URS16 | 326 | 0.348 | 0.411 | 0.444 | 0.410 |
| Second | URS26 | 297 | 0.250 | 0.329 | 0.329 | 0.322 |

Copying a nearby frame gave the highest SSIM on the original sweep for all three volunteers. With the larger budget, ImplicitVol scored higher than Gaussian averaging on two original sweeps. Gaussian averaging scored higher on all three repeat sweeps. The two scores were close for URS16 and URS26. For URS08, the repeat sweep had one extra image. We paired images and poses by row and omitted the final image. The mismatch location is unknown.

## References

- [Yeung et al. (2024). Sensorless volumetric reconstruction of fetal brain freehand ultrasound scans with deep implicit representation. Medical Image Analysis 94, 103147.](https://doi.org/10.1016/j.media.2024.103147)
- [Cavalcanti et al. (2025). A large, paired dataset of robotic and handheld lumbar spine ultrasound with ground-truth CT benchmarking. Scientific Data 12, 1766.](https://doi.org/10.1038/s41597-025-06047-9)
- [Lumbar spine ultrasound dataset, KU Leuven Research Data Repository.](https://doi.org/10.48804/3XPCAE)
