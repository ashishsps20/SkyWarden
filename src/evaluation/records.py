"""Record detector provenance without publishing private paths or individual image IDs."""

import csv
import json
from importlib.metadata import version
from pathlib import Path

from src.data.common import file_sha256

METRICS = {
    "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall",
    "metrics/mAP50(B)": "mAP at IoU 0.50",
    "metrics/mAP50-95(B)": "mAP at IoU 0.50–0.95",
}


def scores(values):
    try:
        result = {key: float(values[key]) for key in METRICS}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Incomplete detector metrics.") from error
    if any(not 0 <= value <= 1 for value in result.values()):
        raise ValueError("Invalid detector score. Expected finite values between zero and one.")
    return result


def save_record(path, record):
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def history(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    if not rows or any(row.get("epoch") != str(i) for i, row in enumerate(rows, 1)):
        raise ValueError("Incomplete epoch history in results.csv.")
    return len(rows), scores(rows[-1])


def training_record(weights):
    """Only a matching, completed SkyWarden run can supply training statistics."""
    weights = weights.resolve(strict=True)
    run = weights.parent.parent
    if weights != run / "weights/best.pt":
        raise ValueError("Use the selected weights/best.pt from a SkyWarden training run.")
    record = json.loads((run / "training.json").read_text(encoding="utf-8"))
    if record["weights_sha256"] != file_sha256(weights):
        raise ValueError("The checkpoint differs from the recorded training run.")
    return record


def lineage(weights, dataset):
    seen = dataset.images["train"] | dataset.images["val"]
    unknown = False
    if weights:
        path = weights.resolve(strict=True)
        if (
            path.name == "best.pt"
            and path.parent.name == "weights"
            and (path.parent.parent / "training.json").is_file()
        ):
            parent = training_record(path)
            seen.update(parent["selection_images"])
            unknown = parent["unknown_prior_split"]
        else:
            unknown = True
    if seen & dataset.images["test"]:
        raise ValueError("The test split overlaps training or validation in this model's lineage.")
    return sorted(seen), unknown


def record_training(model, output, dataset, args, freeze, parent_sha, ancestry):
    best = output / "weights/best.pt"
    trainer = model.trainer
    if Path(trainer.best).resolve(strict=True) != best:
        raise ValueError("Ultralytics saved a different run. Check the output path.")
    if len(trainer.train_loader.dataset) != dataset.splits["train"]["images"]:
        raise ValueError("The training loader skipped images.")
    verify_coverage(trainer.validator, dataset.splits["val"])
    csv_path = output / "results.csv"
    epochs, last = history(csv_path)
    selected = getattr(trainer, "skywarden_best_epoch", None)
    if selected is None or not 1 <= selected <= epochs:
        raise ValueError("Cannot identify the validation-selected epoch.")
    record = {
        "weights_sha256": file_sha256(best),
        "parent_sha256": parent_sha,
        "unknown_prior_split": ancestry[1],
        "selection_images": ancestry[0],
        "ultralytics": version("ultralytics"),
        "stage": args.stage,
        "epochs": epochs,
        "selected_epoch": selected,
        "frozen_layers": freeze,
        "image_size": int(trainer.args.imgsz),
        "batch": args.batch,
        "seed": args.seed,
        "parameters": sum(p.numel() for p in model.model.parameters()),
        "history_sha256": file_sha256(csv_path),
        "train": dataset.splits["train"],
        "val": dataset.splits["val"],
        "validation": scores(trainer.validator.metrics.results_dict),
        "last_epoch": last,
    }
    save_record(output / "training.json", record)
    return best


def verify_coverage(validator, split):
    """YOLO can silently skip an invalid photo or discard a duplicate label."""
    if (
        validator.seen != split["images"]
        or int(validator.metrics.nt_per_class.sum()) != split["instances"]
    ):
        raise ValueError("Ultralytics did not score every expected image and annotation.")
