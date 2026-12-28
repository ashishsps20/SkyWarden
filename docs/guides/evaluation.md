# Evaluate SkyWarden on new photographs

[Set up a clean checkout](../../README.md#quick-start) · [Box annotation format](dataset.md#class-ids-and-full-frames) · [Saved validation results](../../README.md#validation-results)

Use a held-out test split for all three measurements. The [detector](../../src/evaluation/detection.py) and [mask evaluator](../../src/evaluation/masks.py) require a new output directory outside the dataset. Use a different output path for each run.

| Question | Required annotations | Report |
| --- | --- | --- |
| Does YOLO detect and label aircraft correctly? | Class and box for each aircraft | Precision, recall, mAP |
| How well does SAM follow an accurate prompt? | Human-labeled boxes and binary reference masks | Mask IoU and Dice with labeled prompts |
| What outline does the app produce on its own? | The same boxes and masks for comparison | Mask IoU and Dice with YOLO prompts |

## What the walkthrough measures

The [recorded examples](walkthrough.md#recorded-results) check the interface and exported pixel counts. They lack human reference labels. For example, the U2 prediction on the paired sheet scores 97.8%, yet its mask has visible gaps. The score describes the detection. Measuring those missing pixels requires an independent mask.

The detector has 77 output classes. Each test report counts how many types actually appear in the labels. The app assigns Friend and Enemy through a [fixed lookup](dataset.md#friend-and-enemy-categories). The [data tests](../../src/tests/test_data.py) check those assignments. They carry no information about an aircraft’s operator or intent.

## Prepare an independent test set

Use photographs excluded from training, tuning and model selection. Keep related frames together and review near duplicates, including any crops or composite sheets derived from a source photo. The original detector's training manifest is unavailable, so a fresh split of its source dataset cannot establish independence.

From the repository root, put the test photos and [matching CSV files](dataset.md#class-ids-and-full-frames) in one flat folder. A header-only CSV denotes a reviewed photo with no aircraft. Use that convention only with `--test-only`. Bake any EXIF rotation into the image before drawing boxes and masks.

```text
datasets/
├── independent/
│   ├── flight.jpg
│   ├── flight.csv
│   ├── sky.png
│   └── sky.csv
└── reference_masks/
    ├── flight.png
    └── sky.png
```

```bash
python -m src.data.frames datasets/independent datasets/held_out --test-only
```

This creates `dataset.yaml`, `manifest.csv`, `test/images/` and `test/labels/`. It reserves every image for evaluation and leaves the training and validation paths empty. SkyWarden refuses to train on this configuration. If you already have a [converted dataset](dataset.md) with a suitable test split, use its YAML directly instead.

## Detector evaluation

```bash
python -m src.evaluation.detection --data datasets/held_out/dataset.yaml --output runs/detector
```

The [evaluator](../../src/evaluation/detection.py) reads [models/best.pt](../../models/best.pt) by default. To test a custom app detector, pass its path explicitly with `--weights`. Use `--batch 1` to reduce memory use. The command still evaluates all test photos.

| Field in `runs/detector/metrics.json` | What to check |
|---|---|
| `weights_sha256`, `image_size` | Which detector and image size produced the measurements |
| `test.images`, `test.instances`, `test.classes` | Test photos, annotated boxes and represented types |
| `test.sha256` | Fingerprint of the test filenames, image bytes and labels |
| `metrics` | Precision, recall, mAP50 and mAP50–95 |

The evaluator checks image and annotation counts against the loader and rechecks the checkpoint and test data before writing the report. Compare runs with matching test fingerprints and image sizes. Keep the test set out of checkpoint selection.

## Reference masks

For a [combined publication](dataset.md#publish-a-selected-detector), `--masks` runs both reference-box and detector-box evaluation with SAM ViT-B. The public report includes aggregate scores. Without masks, the new report leaves mask quality unmeasured. Standalone commands below write only to the requested output directory.

Use one independently annotated, single-channel PNG per test photo. Match the original width, height and filename stem. Mark all aircraft with white (255 or 1) and the background with black (0). An empty scene requires an all-black mask. Keep the reference folder separate from app exports. Scoring SAM against its own output would give a misleading result.

The [mask evaluator](../../src/evaluation/masks.py) applies the app's image preparation and resizes the reference with nearest-neighbor sampling. It scores the combined aircraft silhouette in that coordinate system. It checks foreground coverage across all aircraft regardless of class. A type error belongs in the detector report.

## SAM with labeled boxes

```bash
python -m src.evaluation.masks --data datasets/held_out/dataset.yaml --masks datasets/reference_masks --prompts labels --output runs/sam
```

This supplies the reference boxes directly to SAM. It isolates segmentation from YOLO's ability to find an aircraft. The command verifies the default ViT-B checkpoint and fetches it if absent. For offline use, [prepare the checkpoint](../operations/deployment.md#checkpoints) first.

## Full pipeline

```bash
python -m src.evaluation.masks --data datasets/held_out/dataset.yaml --masks datasets/reference_masks --prompts detector --output runs/pipeline
```

This uses the same detector, 25% cutoff and box prompts as the app's default view. Missed aircraft contribute false-negative pixels. Extra detections can contribute false-positive pixels. Use `--weights` to change the detector or `--variant` and `--checkpoint` to change SAM. The command defaults to CPU for SAM. Use `--device cuda` only with a CUDA-capable PyTorch installation.

## Interpret the reports

A [published run](dataset.md#publish-a-selected-detector) keeps validation, last-epoch and test metrics separate in `docs/results/current/metrics.json`. When `unknown_prior_split` is true, the starting model may already have seen some test images. Describe that uncertainty alongside the scores.

Each command expects a fresh output directory. Keep the run command, source manifest, checkpoint hashes, package versions and Git commit (`git rev-parse HEAD`) together. Each mask report includes per-image results, pixel totals and the mean across images with a nonempty union.

| Field | Meaning |
| --- | --- |
| `tp`, `fp`, `fn` | Correctly selected, extra and missed foreground pixels |
| `iou` | Intersection divided by union, or TP / (TP + FP + FN) |
| `dice` | Twice the intersection divided by the two areas combined, or 2TP / (2TP + FP + FN) |
| `pixel_totals` | Scores calculated after adding pixel counts over all images |
| `image_mean` | Each image with a nonempty union contributes equally |

If prediction and reference are both empty, that image has undefined overlap. The report uses `null` and excludes it from the image mean. A missed aircraft with a nonempty reference scores zero. Neither the app's frame coverage nor SAM's internal quality estimate is a measured overlap score.
