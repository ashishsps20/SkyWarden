"""Shared label order, file checks and safe publication of derived datasets."""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL.Image import DecompressionBombError
from PIL.Image import open as open_image

# Keep checkpoint order. Each key's position is its detector class ID.
# The values are display categories for the demo. FA18 is an alias for F18.
ALLEGIANCE_MAP = {
    "A10": "Friend",
    "A400M": "Enemy",
    "AG600": "Friend",
    "AH64": "Enemy",
    "AV8B": "Friend",
    "An124": "Friend",
    "An22": "Friend",
    "An225": "Friend",
    "An72": "Friend",
    "B1": "Friend",
    "B2": "Friend",
    "B21": "Friend",
    "B52": "Friend",
    "Be200": "Friend",
    "C130": "Friend",
    "C17": "Friend",
    "C2": "Friend",
    "C390": "Friend",
    "C5": "Friend",
    "CH47": "Enemy",
    "CL415": "Enemy",
    "E2": "Enemy",
    "E7": "Friend",
    "EF2000": "Friend",
    "F117": "Friend",
    "F14": "Friend",
    "F15": "Friend",
    "F16": "Friend",
    "F18": "Friend",
    "F22": "Friend",
    "F35": "Friend",
    "F4": "Friend",
    "H6": "Enemy",
    "J10": "Enemy",
    "J20": "Enemy",
    "J35": "Enemy",
    "JAS39": "Enemy",
    "JF17": "Enemy",
    "JH7": "Enemy",
    "KAAN": "Enemy",
    "KC135": "Enemy",
    "KF21": "Enemy",
    "KJ600": "Enemy",
    "Ka27": "Enemy",
    "Ka52": "Enemy",
    "MQ9": "Enemy",
    "Mi24": "Enemy",
    "Mi26": "Enemy",
    "Mi28": "Friend",
    "Mi8": "Friend",
    "Mig29": "Enemy",
    "Mig31": "Enemy",
    "Mirage2000": "Enemy",
    "P3": "Enemy",
    "RQ4": "Enemy",
    "Rafale": "Enemy",
    "SR71": "Enemy",
    "Su24": "Enemy",
    "Su25": "Enemy",
    "Su34": "Enemy",
    "Su57": "Enemy",
    "TB001": "Friend",
    "TB2": "Friend",
    "Tornado": "Friend",
    "Tu160": "Friend",
    "Tu22M": "Friend",
    "Tu95": "Friend",
    "U2": "Enemy",
    "UH60": "Friend",
    "US2": "Friend",
    "V22": "Enemy",
    "Vulcan": "Friend",
    "WZ7": "Friend",
    "XB70": "Enemy",
    "Y20": "Friend",
    "YF23": "Friend",
    "Z19": "Friend",
}
CLASS_NAMES = list(ALLEGIANCE_MAP)
CLASS_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}
FRIEND_CLASSES = tuple(name for name, label in ALLEGIANCE_MAP.items() if label == "Friend")
ENEMY_CLASSES = tuple(name for name, label in ALLEGIANCE_MAP.items() if label == "Enemy")

SPLITS = ("train", "val", "test")
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def normalize_class_name(name):
    name = name.strip()
    if name == "FA18":
        return "F18"
    return name


def class_id(name):
    name = normalize_class_name(name)
    if name not in CLASS_MAP:
        raise ValueError(f"Unknown aircraft type {name!r}")
    return CLASS_MAP[name]


def allegiance(name):
    """Classify a detected aircraft type as 'Friend', 'Enemy' or 'Unknown'."""
    if not isinstance(name, str):
        return "Unknown"
    return ALLEGIANCE_MAP.get(normalize_class_name(name), "Unknown")


def file_sha256(path):
    """Hash the file bytes without loading a whole checkpoint into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def dataset_image(path):
    """Use the same pixel coordinates for annotations, proposals and evaluation."""
    try:
        with open_image(path, formats=("JPEG", "PNG")) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"Bake orientation into the photo and its labels first: {path}")
            yield image
    except (OSError, SyntaxError, ImportError, DecompressionBombError) as error:
        raise ValueError(f"Cannot decode dataset image: {path}") from error


def image_size(path):
    with dataset_image(path) as image:
        image.load()
        return image.size


@contextmanager
def new_output(source, destination):
    """Reject overlapping paths. Only publish complete output, never overwrite a run."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Use separate, non-overlapping input and output directories.")
    if destination.exists():
        raise FileExistsError(f"Output already exists. Choose a new directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        yield stage
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


def prepare_folders(output, splits=SPLITS):
    for split in splits:
        for folder in ("images", "labels"):
            (output / split / folder).mkdir(parents=True)
    # Ultralytics requires train and val keys even for a standalone test set.
    config = {split: f"{split}/images" if split in splits else None for split in SPLITS}
    config["names"] = CLASS_NAMES
    (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
