# Pretrained cube segmentation trial

Run from the repository root with the Sort frame cache from the occlusion and M3T experiments. Use the official MobileSAM checkout at `runs/cube-detection/MobileSAM`, revision `f706ad9c4eb7f219c00d9050e46328518ffb65d2`, with its `weights/mobile_sam.pt`. The trial uses timm 1.0.32 installed into `runs/cube-detection/deps`.

```sh
.venv/bin/python -m scripts.cube_detection.compare
```

Open `runs/cube-detection/index.html`. The same original frame is given to both algorithms. A 16 × 16 grid of points prompts MobileSAM without using the previous pose or the baseline mask. MobileSAM predicts the object boundaries. A separate green appearance score selects one proposal because the pretrained model does not assign cube identities. The score uses color and predicted mask quality and can select a green subregion instead of the full object.

The 14 images are selected examples from the overhead camera and left wrist, including clipped cubes and cases without an expected green cube. Counts in metrics.json are mask areas rather than reference accuracy. The screenshots are useful for comparing failure modes. A fixed, independently labeled set with all three views is needed to measure recall, false positives and mask quality. The experiment is separate from simulator replay.

## Semi-automated annotation

Run the studio from the repository root and open http://127.0.0.1:8765.

```sh
.venv/bin/python -m scripts.cube_detection.annotate --port 8765
```

Choose the cube, click inside it or draw a box, then refine the mask with exclusion points or the paint and erase tools. Save visible pixels only. Record fully hidden, out-of-view, and unsure cases using the separate buttons. The first prompt loads MobileSAM and encodes the image. Subsequent clicks reuse that image's embedding while it stays current. Reloading keeps saved labels and restores the current session filters and frame in the same tab.

The existing manifest contains 3,568 archived frames with up to six per episode and camera. It prioritizes start, end, recorded jaw events, and weak color evidence and skips flagged repeats and identical cached images within each episode and camera. Development, validation and evaluation use the existing episode split. To generate a fresh manifest on another checkout with the frame cache available, run `.venv/bin/python -m scripts.cube_detection.sample`. The sampler preserves an existing manifest.

Saved annotations are under `runs/cube-annotations/labels`. Export a CSV and native 640 × 480 binary PNG masks by split using `.venv/bin/python -m scripts.cube_detection.annotate --export`. Empty or uncertain states are separate from visible masks. The CSV's source column refers to the cached original recording image in the repository.

For small cube fragments, scroll with the pointer over the fragment to zoom up to 16×. Hold Space and drag, or use Pan, to reposition the image. Fit frame restores the full image. Brush diameter is in original image pixels and can be set to 1 px. Zoom and pan affect the view only. Saved masks and SAM prompts remain in original 640 × 480 coordinates.

## Train the first supervised segmentation pilot

```sh
.venv/bin/python -m scripts.cube_detection.pilot --epochs 25
```

This small RGB U-Net uses saved development annotations. It trains two models and alternates whole episodes between training and testing. An unreviewed cube or an unsure label does not contribute to the loss or score. Explicit fully hidden and out-of-view labels contribute negative examples. Prediction thresholds are the same in both folds. A visible cube is counted as found when mask IoU is at least 0.50. An absent cube with at least 40 predicted native pixels counts as a false positive.

Open `runs/cube-annotations/pilot/index.html` for the annotation, color-filter mask and prediction on the same recorded frame. `metrics.json` contains aggregated counts and `observations.json` contains per-label scores and fold assignment. The folds use labels from development episodes, so this is a pilot and does not replace a separately annotated validation or evaluation set.

## Priority Sort annotation batch

Run `.venv/bin/python -m scripts.cube_detection.priority` before starting the server to install or restore the hand-reviewed queue, then open http://127.0.0.1:8765/?queue=priority. It contains 24 development frames and eight validation frames from previously unlabeled Sort episodes. Green is selected first when it still needs a label. Label both cubes based on what you see, including explicit hidden or out-of-view states. Per-frame notes describe why a frame was selected and are not annotations.

## Retrain and compare on reserved episodes

```sh
.venv/bin/python -m scripts.cube_detection.retrain --output runs/cube-annotations/priority-retrain
```

The command trains the pilot architecture from scratch on all labeled development frames using the pilot training recipe. It scores the new checkpoint, each saved pilot fold, and the color filter on the same labeled validation frames. It uses the pilot's 0.50 mask IoU and 40-pixel false-positive criteria. Use a fresh output directory for each run. The directory contains the new checkpoint, aggregate metrics, per-label scores, and an HTML gallery of the four predictions beside each annotation.

## Straight-edge refinement

```sh
.venv/bin/python -m scripts.cube_detection.evaluate_geometry --output runs/cube-annotations/geometry-review
```

The review compares the color filter, raw retrained mask, polygon fit, and polygon fit with image alignment. The fit works on each visible fragment separately at native resolution. It retains existing holes and falls back when the candidate changes the mask substantially or joins fragments. Boundary F1 matches predicted and annotated boundary pixels within two native pixels.
