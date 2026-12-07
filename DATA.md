# Data for the six lumbar sweeps

We used three pairs of scans from [Cavalcanti et al., KU Leuven RDR](https://doi.org/10.48804/3XPCAE). Each volunteer has one handheld scan (H) and one robotic scan (R). Only the source scan goes into training. The repeat scan is a separate recording of the same volunteer.

## Local files

Save the [calibration archive](https://rdr.kuleuven.be/api/access/datafile/358659) as `data/calibration.zip`. In each row below, save the two linked archives as `data/<scan>_scan.zip` and `data/<scan>_labels.zip`, using the exact scan key in the table. For example, the first pair becomes `data/H1_scan.zip` and `data/H1_labels.zip`. Leave the archives compressed. The links use the file identifiers of the release used in this project.

| Volunteer | Scan key | Role | Scan archive | Annotation archive |
| --- | --- | --- | --- | --- |
| URS08 | H1 | Source | [227237](https://rdr.kuleuven.be/api/access/datafile/227237) | [226877](https://rdr.kuleuven.be/api/access/datafile/226877) |
| URS08 | R2 | Repeat | [226817](https://rdr.kuleuven.be/api/access/datafile/226817) | [226871](https://rdr.kuleuven.be/api/access/datafile/226871) |
| URS16 | URS16_H3 | Source | [226995](https://rdr.kuleuven.be/api/access/datafile/226995) | [227333](https://rdr.kuleuven.be/api/access/datafile/227333) |
| URS16 | URS16_R1 | Repeat | [227259](https://rdr.kuleuven.be/api/access/datafile/227259) | [227210](https://rdr.kuleuven.be/api/access/datafile/227210) |
| URS26 | URS26_R1 | Source | [226850](https://rdr.kuleuven.be/api/access/datafile/226850) | [226873](https://rdr.kuleuven.be/api/access/datafile/226873) |
| URS26 | URS26_H3 | Repeat | [227176](https://rdr.kuleuven.be/api/access/datafile/227176) | [226883](https://rdr.kuleuven.be/api/access/datafile/226883) |

For a repeat scan, the annotation archive already contains the grey-level images needed for testing. If you have extracted the pose log, you can use `data/<scan>_source_members/pose.txt` in place of the full repeat scan archive. Use the original `HUS_pose.txt` for a handheld sweep or `RUS_pose.txt` for a robotic sweep. The scan archive takes priority when both are present.

The script works offline. From the repository root, prepare a single pair or all six scans.

```bash
python prepare_data.py --scans H1 R2
python prepare_data.py --data-dir data --cache-dir cache
```

## Frame selection and coordinates

Let `a` be the sorted list of annotated frame numbers, starting at index zero. The same-sweep test frames are `a[2::20]`, and the validation frames are `a[10::20]`. For each held-out frame `k`, we excluded raw frames `k − 1`, `k` and `k + 1` from training. Every remaining raw frame was used for training. The repeat test includes all annotated frames with poses.

| Volunteer | Training | Validation | Same-sweep test | Repeat test |
| --- | ---: | ---: | ---: | ---: |
| URS08 | 1,891 | 15 | 16 | 354 |
| URS16 | 2,597 | 16 | 17 | 356 |
| URS26 | 2,883 | 19 | 19 | 321 |

These counts precede the restriction to valid windows near the bone. URS08 R2 has 3,383 images and 3,382 poses. We matched frame number to pose row and omitted the last image. The location of the mismatch is unknown.

Each input image has 1,080 rows and 1,920 columns. We reverse the rows of the annotation images and masks to match the original PNG orientation. We crop rows `150:930` and columns `550:940`, then sample every fourth pixel. For a split with $N$ frames, the image array has shape $(N,195,98)$, and the transform array has shape $(N,4,4)$. The Boolean mask for each validation or test image includes pixels within 5 mm of label 2. We compute that distance before subsampling.

For column $j$ and row $i$ in the sampled image, the position in millimetres is

$$
p = T [4j s_x, 4i s_y, 0, 1]^\top .
$$

Here $s_x$ and $s_y$ are the original pixel spacings, and $T$ is the tracked pose times the image calibration. For the repeat sweep we also left-multiply by the supplied transform from the target coordinate system to the source system. The calibration maps camera to robot coordinates, so we invert it for a robotic repeat scan. Handheld poses use quaternions and millimetres. Robotic poses use extrinsic xyz angles in radians, with translations converted from metres to millimetres.

The network input is $(p_{xyz}-c)/r$, where $c$ is the centre of the bounding box of the selected training-plane corners and $r$ is the largest distance of those corners from $c$. We used all training planes for URS16. For URS08 and URS26 we retained the scaling from an earlier, sparser training subset. The function `reference_ids` reconstructs that subset from the frame numbers. All of its frames are also in the final training split.
