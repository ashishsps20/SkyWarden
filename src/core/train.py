"""Train a full-frame detector or fine-tune it on full frames or crops."""

import argparse
import os
from pathlib import Path

import yaml

from src.data.common import file_sha256
from src.data.dataset import inspect_dataset
from src.evaluation.records import lineage, record_training

from .weights import detector_from

# Default epochs and number of frozen layers.
STAGES = {"full": (20, 0), "frozen": (10, 20), "crops": (10, 20)}


def run_paths(args, *, evaluation=False):
    if min(args.batch, args.imgsz) < 1 or args.workers < 0:
        raise ValueError("Use positive batch and image sizes and nonnegative workers.")
    data = inspect_dataset(args.data, evaluation=evaluation)
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(data.path.parent):
        raise ValueError("Choose a new output directory outside the dataset.")
    return data, output


def train(args):
    defaults, freeze = STAGES[args.stage]
    epochs = args.epochs if args.epochs is not None else defaults
    if epochs < 1:
        raise ValueError("Epochs must be positive.")
    if freeze and not args.weights:
        raise ValueError("Fine-tuning requires --weights from a previous detection stage.")
    if args.test_data and not args.publish:
        raise ValueError("--test-data requires --publish.")
    if args.publish and args.stage == "crops" and not args.test_data:
        raise ValueError("Publishing a crop stage requires --test-data with full-frame boxes.")
    data, output = run_paths(args)
    ancestry = lineage(args.weights, data)
    test = inspect_dataset(args.test_data, evaluation=True) if args.test_data else data
    if args.publish:
        from src.evaluation.detection import check_test

        check_test(test, ancestry[0], output, args.masks)
    parent_sha = file_sha256(args.weights) if args.weights else None
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if args.weights:
        model = detector_from(args.weights)
    else:
        from ultralytics import YOLO

        model = YOLO("yolov8m.yaml")

    def track_selection(trainer):
        # The pinned trainer rewrites best.pt on a tie as well as an improvement.
        if trainer.best_fitness == trainer.fitness:
            trainer.skywarden_best_epoch = trainer.epoch + 1

    model.add_callback("on_model_save", track_selection)
    result = model.train(
        data=str(data.path),
        epochs=epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        freeze=freeze,
        seed=args.seed,
        project=str(output.parent),
        name=output.name,
        save=True,
        plots=True,
        val=True,
        save_period=5,
        pretrained=bool(args.weights),
        exist_ok=False,
    )
    if inspect_dataset(data.path).splits != data.splits:
        raise ValueError("Data changed during training. No checkpoint can be published.")
    if args.weights and file_sha256(args.weights) != parent_sha:
        raise ValueError("The starting checkpoint changed during training.")
    best = record_training(model, output, data, args, freeze, parent_sha, ancestry)
    print(f"Selected checkpoint: {best}")
    if args.publish:
        from src.evaluation.detection import evaluate

        del model
        options = argparse.Namespace(**vars(args))
        options.data, options.output, options.weights = test.path, output / "held-out", best
        evaluate(options, expected=test.splits["test"])
    return result


def add_run_options(parser):
    parser.add_argument("--data", required=True, type=Path, help="Generated dataset.yaml")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Score the selected detector and update the local app and report",
    )
    parser.add_argument(
        "--masks", type=Path, help="Reference PNGs for both SAM tests with --publish"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    add_run_options(parser)
    parser.add_argument(
        "--weights", type=Path, help="Compatible detector checkpoint for fine-tuning"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--test-data", type=Path, help="Separate full-frame test YAML for --publish"
    )
    args = parser.parse_args()
    if args.masks and not args.publish:
        parser.error("--masks requires --publish.")
    try:
        train(args)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
