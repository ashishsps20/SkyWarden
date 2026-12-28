"""Publish only measured results for a selected SkyWarden training run."""

import shutil

from PIL.Image import open as open_image

from src.core import ROOT
from src.core.publication import RESULTS, install
from src.data.common import file_sha256

from .records import METRICS, history, save_record, scores

BEGIN = "<!-- skywarden:results -->"
END = "<!-- /skywarden:results -->"
PLOTS = {
    "BoxPR_curve.png": "Precision–recall",
    "BoxF1_curve.png": "F1",
    "BoxP_curve.png": "Precision",
    "BoxR_curve.png": "Recall",
    "confusion_matrix.png": "Confusion matrix",
    "confusion_matrix_normalized.png": "Normalized matrix",
}


def _mask_summary(reports, digest, count):
    if not reports:
        return {}
    if set(reports) != {"labels", "detector"}:
        raise ValueError("Both SAM prompt modes must complete.")
    if reports["detector"]["detector_sha256"] != digest:
        raise ValueError("Mask evaluation used a different detector.")
    reference = reports["labels"]
    summary = {}
    for name, report in reports.items():
        if (
            report["image_count"] != count
            or report["prompts"] != name
            or report["sam_sha256"] != reference["sam_sha256"]
            or [(r["image_sha256"], r["reference_sha256"]) for r in report["images"]]
            != [(r["image_sha256"], r["reference_sha256"]) for r in reference["images"]]
        ):
            raise ValueError("SAM evaluations must cover the same images, references and model.")
        summary[name] = {
            key: report[key]
            for key in (
                "variant",
                "sam_sha256",
                "image_count",
                "images_with_union",
                "pixel_totals",
                "image_mean",
            )
        }
    summary["detector"]["minimum_score"] = reports["detector"]["minimum_score"]
    return summary


def _section(record):
    base = RESULTS.as_posix()
    lines = [
        (
            f"**{record['stage'].capitalize()} stage** · selected epoch "
            f"{record['selected_epoch']} of {record['epochs']} · "
            f"{record['parameters']:,} parameters · {record['image_size']} px · "
            f"batch {record['batch']} · {record['frozen_layers']} frozen layers"
        ),
        "",
        "| Split | Images | Labeled aircraft | Types represented |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (("train", "Training"), ("val", "Validation"), ("test", "Full-frame test")):
        data = record[key]
        lines.append(
            f"| {label} | {data['images']:,} | {data['instances']:,} | {data['classes']} |"
        )
    lines += [
        "",
        "YOLO selects the checkpoint on validation data. The test column scores that checkpoint on the full test split.",
        "",
        "| Detector metric | Final epoch · validation | Selected · validation | Selected · test |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in METRICS.items():
        lines.append(
            f"| {label} | {record['last_epoch'][key]:.3%} | "
            f"{record['validation'][key]:.3%} | **{record['metrics'][key]:.3%}** |"
        )
    if record["unknown_prior_split"]:
        lines += [
            "",
            "The starting model has incomplete split records. Its prior exposure to these photos is unknown.",
        ]
    if record["masks"]:
        lines += ["", "| SAM ViT-B prompts | Pixel IoU | Pixel Dice |", "| --- | ---: | ---: |"]
        for key, label in (("labels", "Reference boxes"), ("detector", "YOLO boxes")):
            totals = record["masks"][key]["pixel_totals"]
            lines.append(f"| {label} | {totals['iou']:.3%} | {totals['dice']:.3%} |")
    else:
        lines += ["", "SAM mask IoU and Dice were not measured in this run."]
    lines += [
        "",
        (
            f"[Metrics and checkpoint digest]({base}/metrics.json) · "
            f"[Epoch history]({base}/results.csv) · [Evaluation guide](docs/guides/evaluation.md)"
        ),
        "",
        f"![Training and validation curves]({base}/results.png)",
        "",
    ]
    for split in ("validation", "test"):
        links = [
            f"[{label}]({base}/{split}-{name})"
            for name, label in PLOTS.items()
            if f"{split}-{name}" in record["artifacts"]
        ]
        if links:
            lines += [f"**{split.capitalize()} plots** · " + " · ".join(links), ""]
    return "\n".join(lines)


def updated_readme(text, record):
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) > text.index(END):
        raise ValueError("Check the managed results markers in README.md.")
    before, after = text.split(BEGIN)[0], text.split(END)[1]
    note = "> The video, screenshots and example exports show the recorded detector. See [current results](#validation-results) for the active checkpoint."
    if note not in before:
        before = before.replace("## Demo video\n", "## Demo video\n\n" + note + "\n", 1)
    return before + BEGIN + "\n\n" + _section(record) + "\n" + END + after


def _copy_plot(source, destination):
    with open_image(source, formats=("PNG",)) as picture:
        picture.verify()
    shutil.copyfile(source, destination)


def publish(weights, output, training, evaluation, masks):
    run = weights.parent.parent
    digest = training["weights_sha256"]
    if (
        digest != evaluation["weights_sha256"]
        or evaluation["split"] != "test"
        or evaluation["image_size"] != training["image_size"]
    ):
        raise ValueError("Training and test records do not match.")
    summary = _mask_summary(masks, digest, evaluation["test"]["images"])
    record = {**training, **evaluation, "masks": summary}
    del record["selection_images"]
    for field in ("validation", "metrics", "last_epoch"):
        record[field] = scores(record[field])

    def prepare(stage):
        shutil.copyfile(weights, stage / "best.pt")
        current = stage / RESULTS.name
        current.mkdir()
        csv_path = current / "results.csv"
        shutil.copyfile(run / "results.csv", csv_path)
        if (
            file_sha256(stage / "best.pt") != digest
            or file_sha256(csv_path) != training["history_sha256"]
            or history(csv_path) != (training["epochs"], training["last_epoch"])
        ):
            raise ValueError("Checkpoint or training history changed before publication.")
        # The repository checks out CSVs with LF, including on Windows.
        csv_path.write_bytes(csv_path.read_bytes().replace(b"\r\n", b"\n"))
        record["history_sha256"] = file_sha256(csv_path)
        _copy_plot(run / "results.png", current / "results.png")
        for split, folder in (("validation", run), ("test", output)):
            for name in PLOTS:
                if (folder / name).is_file():
                    _copy_plot(folder / name, current / f"{split}-{name}")
        record["artifacts"] = {p.name: file_sha256(p) for p in sorted(current.iterdir())}
        save_record(current / "metrics.json", record)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        (stage / "README.md").write_text(
            updated_readme(readme, record), encoding="utf-8", newline="\n"
        )

    install(ROOT, prepare)
    print(f"Published models/best.pt, README.md and {RESULTS.as_posix()} ({digest[:12]}).")
