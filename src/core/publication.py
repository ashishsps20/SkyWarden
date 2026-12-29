"""Install a matching detector, report and README with recoverable local backups."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from src.data.common import file_sha256

from . import ROOT

RESULTS = Path("docs/results/current")
TARGETS = (RESULTS, Path("README.md"), Path("models/best.pt"))
PENDING = Path("models/.publishing")


def _lock(root):
    return FileLock(root / "models/.publish.lock", timeout=60)


def _rollback(root, discard):
    pending = root / PENDING
    if (
        not (pending / "transaction.json").is_file()
        or pending.resolve() != pending
        or any(not p.is_dir() or p.resolve() != p for p in (pending / "next", pending / "previous"))
    ):
        raise ValueError(
            "Unrecognized publication directory. Check models/.publishing before recovery."
        )
    original = json.loads((pending / "transaction.json").read_text(encoding="utf-8"))
    for target in TARGETS:
        if (
            target.name in original
            and not (pending / "previous" / target.name).exists()
            and not (pending / "next" / target.name).exists()
        ):
            raise ValueError(f"Missing recovery files for {target}.")
    for target in reversed(TARGETS):
        live = root / target
        previous = pending / "previous" / target.name
        staged = pending / "next" / target.name
        if not staged.exists() and live.exists():
            live.rename(staged)
        if previous.exists():
            previous.rename(live)
    pending.rename(discard)


def recover(root=ROOT):
    """An interrupted swap leaves both versions available until recovery completes."""
    if (root / PENDING).exists():
        with _lock(root), TemporaryDirectory(dir=root / "models") as folder:
            if (root / PENDING).exists():
                _rollback(root, Path(folder) / "discard")


def _check_targets(root):
    for target in TARGETS:
        path = root / target
        if path.resolve() != path:
            raise ValueError(f"Refusing to publish through a linked path: {path}")
        if path.exists() and (path.is_dir() if target != RESULTS else not path.is_dir()):
            raise ValueError(f"Unexpected publication target: {path}")
    current = root / RESULTS
    if current.exists():
        record = json.loads((current / "metrics.json").read_text(encoding="utf-8"))
        files = record["artifacts"]
        if {p.name for p in current.iterdir()} != {*files, "metrics.json"} or any(
            p.is_symlink()
            or not p.is_file()
            or (p.name != "metrics.json" and file_sha256(p) != files[p.name])
            for p in current.iterdir()
        ):
            raise ValueError(
                "The managed results contain other files or edits. Back them up first."
            )


def install(root, prepare):
    """Build everything off to the side. Install the app checkpoint last."""
    root = root.resolve()
    (root / "models").mkdir(exist_ok=True)
    recover(root)
    with _lock(root), TemporaryDirectory(dir=root / "models") as folder:
        work = Path(folder) / "work"
        stage = work / "next"
        stage.mkdir(parents=True)
        (work / "previous").mkdir()
        prepare(stage)
        _check_targets(root)
        (root / RESULTS).parent.mkdir(parents=True, exist_ok=True)
        original = [target.name for target in TARGETS if (root / target).exists()]
        (work / "transaction.json").write_text(json.dumps(original), encoding="utf-8")
        pending = root / PENDING
        work.rename(pending)
        try:
            for target in TARGETS:
                live = root / target
                if live.exists():
                    live.rename(pending / "previous" / target.name)
                (pending / "next" / target.name).rename(live)
            pending.rename(Path(folder) / "done")
        except BaseException:
            _rollback(root, Path(folder) / "discard")
            raise
