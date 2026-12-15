# Holding a Live Photo Still

Parthiv Nair · Harvard CS 283 · [Report](report/report.pdf) · [Results](#results) · [Fixed-view video](results/livephoto/fixed.mp4)

I register every frame of a handheld clip to its middle frame. The images below
show what happens when I average all 46 frames of a night Live Photo. The
buildings and lights smear with camera shake in the raw average. Registering the
frames first brings the background back into focus.

| Middle frame | Raw average | Registered average |
|:---:|:---:|:---:|
| ![Middle frame](report/figures/lp_frame.jpg) | ![Raw average](report/figures/lp_raw_mean.jpg) | ![Registered average](report/figures/lp_fixed_mean.jpg) |

## Run the Live Photo demo

From the project root, using Python 3.12 on macOS or Linux, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments.py livephoto
```

The demo writes the two full-resolution averages, the fixed-view video and
the frame-to-reference matrices to [results/livephoto/](results/livephoto/).
On this clip, 30 tracks persist across all 46 frames. That falls below the
50-track threshold, so the ORB fallback runs and selects a similarity.

- Run `python figures.py livephoto` to regenerate the three cropped images in Figure 1.
- Run `python experiments.py livephoto path/to/clip.MOV` to try another clip. This replaces the demo outputs.
- Run `python figures.py charts` to rebuild the plots from the saved TUM results.

The repository includes the original video stream as
`data/live_photo/IMG_2699_video.MOV`. Removing the audio and phone metadata
leaves all 46 decoded frames and their timing unchanged. Both scripts also
accept the original recording at `data/live_photo/IMG_2699.MOV` if present.

## Results

The error for each window is the 95th percentile of background registration
error in pixels. The table reports medians over 32-frame TUM RGB-D windows.
The oracle fits a homography to the depth-based correspondences in each frame.
An oracle error below 1 px defines low parallax.

| Parallax | Windows | Oracle H | Global | Gated mesh | Always-on mesh | SIFT + MAGSAC | ORB + MAGSAC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Low | 16 | 0.53 | 0.63 | 0.63 | 0.90 | 0.78 | 0.81 |
| Strong | 14 | 3.60 | 5.07 | 1.78 | 1.33 | 3.81 | 3.74 |

At low parallax, the global method beat SIFT on 7 windows and tied on 9
with a 10% margin. SuperPoint + LightGlue reached 0.79 px on the same
16 windows. Median time per clip on one CPU thread was 0.45 s for the
global method and 33.93 s for LightGlue.

At strong parallax the global fit was worse than SIFT. On the seven
held-out strong-parallax windows the gate enabled the mesh five times,
cutting the median from 7.82 to 1.79 px. It stayed off on all 16 low-parallax
windows. The [per-window results](results/tum_windows.csv) include the cases
where the gate missed a useful correction.

With synthetic shake, the method selected the correct model on all 18
windows with enough persistent tracks, with errors of 0.06–0.24 px. The two
`pedestrians` windows used ORB. On the projective one it chose a similarity,
leaving 1.47 px of error compared with 0.42 px for SIFT.

## Data for the full experiments

A standard Git clone includes the prepared inputs for all 30 TUM windows and
20 synthetic windows. The full checkout is about 800 MB, plus Git history.
The scripts read the following directories by default.

- **[TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)**.
  The seven sequences in [splits.json](splits.json) come from the TUM RGB-D
  benchmark by Jürgen Sturm et al. (2012), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Each `data/tum/rgbd_dataset_<sequence>/` includes the original `rgb.txt`,
  `depth.txt` and `groundtruth.txt` and the subset of RGB and depth images
  used in the paper. [Full sequences](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
  work in the same directory layout.
- **[LASIESTA](https://www.gti.ssr.upm.es/data/lasiesta_database)**.
  Each `data/synthetic/lasiesta/<clip>/` contains `original.mkv` with the middle
  32 frames and `labels/0000.png` through `0031.png`. The six clips are
  `I_BS_01`, `I_CA_01`, `I_OC_02`, `O_CL_02`, `O_RA_02` and `O_SU_01`.
- **[CDnet 2014](https://changedetection.net/dataset2014)**.
  Each `data/synthetic/cdnet/<clip>/` contains `source.mkv`, `labels/0000.png`
  through `0299.png` and `known_geometry.npz` for `highway`, `office`,
  `pedestrians` and `PETS2006`. These prepared videos already have a known
  camera motion. The code composes it with the new shake. Exact reproduction
  uses the included videos, masks and transforms.

[The split](splits.json) assigns whole sequences to development (21 windows)
or test (9 windows). The global method was fixed on synthetic data before
scoring TUM. Only the mesh gate was tuned on the development sequences.
The held-out test rows measure the effect of the gate.

## Reproduce the report

After the Python setup above, run these commands in a fresh clone.
The experiments replace [tum.json](results/tum.json), [tum_windows.csv](results/tum_windows.csv)
and [synthetic.json](results/synthetic.json). The optional
LightGlue comparison downloads [the pretrained model](https://huggingface.co/ETH-CVG/lightglue_superpoint)
on first use. A local model directory can also follow `--lightglue`.

```bash
python -m pip install -r requirements-lightglue.txt
python experiments.py synthetic
python experiments.py tum --lightglue
python figures.py
(cd report && latexmk -pdf report.tex)
```

For a shorter run, `python experiments.py tum --only freiburg2_rpy_1629`
updates just that window. Omitting `--lightglue` drops the LightGlue scores
for any windows rerun. The final command requires a LaTeX installation with
`latexmk` and BibTeX. It can also build the PDF directly from the saved figures.

## Code

- [homography.py](homography.py) tracks Lucas–Kanade points, filters persistent tracks, selects a similarity or homography and handles the ORB fallback.
- [mesh.py](mesh.py) fits a local warp to dense flow and checks the correction on held-out rigid tracks.
- [baselines.py](baselines.py) fits homographies with ORB, SIFT or SuperPoint + LightGlue matches.
- [evaluation.py](evaluation.py) constructs TUM and synthetic ground truth and scores registration error.
- [experiments.py](experiments.py) runs the comparisons and saves the per-window results. [figures.py](figures.py) generates the report figures.
