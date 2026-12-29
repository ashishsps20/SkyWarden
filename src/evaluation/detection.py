"""Evaluate a selected checkpoint on a separately documented test split."""

import argparse
from pathlib import Path

import yaml

from src.core import CHECKPOINT
from src.core.train import add_run_options, run_paths
from src.core.weights import detector_from
from src.data.common import file_sha256
from src.data.dataset import inspect_dataset

from .records import save_record, scores, training_record, verify_coverage


def check_test(dataset, selection, output, masks):
    if not dataset.splits["test"]["localized"]:
        raise ValueError("Use full-frame test images with labeled aircraft boxes for publication.")
    if len(dataset.images["test"]) != dataset.splits["test"]["images"]:
        raise ValueError("Remove identical photos from the test split before publication.")
    if dataset.images["test"].intersection(selection):
        raise ValueError("Test photos overlap the training or validation data.")
    if output.is_relative_to(dataset.path.parent):
        raise ValueError("Choose an output directory outside the test dataset.")
    if masks:
        folder = masks.resolve(strict=True)
        photos = (dataset.path.parent / "test/images").iterdir()
        if output.is_relative_to(folder) or {p.name for p in folder.glob("*.png")} != {
            p.stem + ".png" for p in photos
        }:
            raise ValueError("Use a separate folder with a matching reference PNG per test photo.")


def mask_reports(args, output):
    from .masks import evaluate as measure

    reports = {}
    for prompts in ("labels", "detector"):
        options = argparse.Namespace(
            data=args.data,
            masks=args.masks,
            prompts=prompts,
            variant="vit_b",
            checkpoint=None,
            weights=args.weights if prompts == "detector" else None,
            device="cpu",
            output=output / f"masks-{prompts}",
        )
        reports[prompts] = measure(options)
    return reports


def evaluate(args, *, expected=None):
    data, output = run_paths(args, evaluation=True)
    test = data.splits["test"]
    if expected and test != expected:
        raise ValueError("The test split changed during training.")
    if args.masks and not args.publish:
        raise ValueError("--masks requires --publish.")
    digest = file_sha256(args.weights)
    if args.publish:
        training = training_record(args.weights)
        check_test(data, training["selection_images"], output, args.masks)
        args.imgsz = training["image_size"]
    model = detector_from(args.weights)
    coverage = []

    def confirm(validator):
        verify_coverage(validator, test)
        coverage.append(validator.seen)

    model.add_callback("on_val_end", confirm)
    report = model.val(
        data=str(data.path),
        split="test",
        fraction=1.0,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(output.parent),
        name=output.name,
        plots=True,
        exist_ok=False,
    )
    if coverage != [test["images"]] or Path(report.save_dir).resolve() != output:
        raise ValueError("Unable to verify the complete test run and its output directory.")
    record = {
        "split": "test",
        "weights_sha256": digest,
        "test": test,
        "image_size": args.imgsz,
        "metrics": scores(report.results_dict),
    }
    del model, report
    masks = mask_reports(args, output) if args.masks else {}
    if (
        file_sha256(args.weights) != digest
        or inspect_dataset(data.path, evaluation=True).splits["test"] != test
    ):
        raise ValueError("The checkpoint or test set changed during evaluation.")
    destination = output / "metrics.json"
    save_record(destination, record)
    print(f"Test metrics written to {destination}")
    if args.publish:
        from .release import publish

        publish(args.weights.resolve(), output, training, record, masks)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--weights", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
