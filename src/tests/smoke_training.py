"""Exercise each CLI with one synthetic CPU epoch. No real images or shipped weights."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main():
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        for sub in ("settings", "mpl", "inputs"):
            (tmp / sub).mkdir()
        env = dict(
            os.environ,
            YOLO_CONFIG_DIR=str(tmp / "settings"),
            YOLO_AUTOINSTALL="false",
            YOLO_OFFLINE="true",
            MPLCONFIGDIR=str(tmp / "mpl"),
            MPLBACKEND="Agg",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            PYTHONUTF8="1",
        )

        env["PYTHONPATH"] = str(ROOT)

        def run(module, *args):
            subprocess.run(
                [sys.executable, "-B", "-m", module, *map(str, args)],
                cwd=tmp,
                env=env,
                check=True,
                timeout=300,
            )

        for i in range(6):
            image = Image.new("RGB", (64, 64), (i * 25, 110, 180))
            image.save(tmp / "inputs" / f"i{i}.png")
            (tmp / "inputs" / f"i{i}.csv").write_text(
                f"filename,width,height,class,xmin,ymin,xmax,ymax\ni{i}.png,64,64,F16,10,10,50,50\n"
            )
        run("src.data.frames", tmp / "inputs", tmp / "full")
        # Preserve the frame converter's actual split for each derived crop.
        for split in ("train", "val", "test"):
            folder = tmp / "crops" / split / "F16"
            folder.mkdir(parents=True, exist_ok=True)
            for frame in (tmp / "full" / split / "images").glob("*.png"):
                with Image.open(frame) as image:
                    image.crop((10, 10, 50, 50)).save(folder / frame.name)

        run("src.data.crops", tmp / "crops", tmp / "cropped")
        weights = []
        for stage, data in [("full", "full"), ("frozen", "full"), ("crops", "cropped")]:
            run(
                "src.core.train",
                stage,
                "--data",
                tmp / data / "dataset.yaml",
                "--output",
                tmp / "runs" / stage,
                "--batch",
                2,
                "--imgsz",
                64,
                "--epochs",
                1,
                "--device",
                "cpu",
                *weights,
            )
            checkpoint = tmp / "runs" / stage / "weights" / "best.pt"
            if (
                not checkpoint.is_file()
                or not (checkpoint.parent.parent / "training.json").is_file()
            ):
                raise RuntimeError(f"{stage} did not save a checkpoint and training record")
            weights = ["--weights", checkpoint]
            print(f"{stage} checkpoint verified", flush=True)


if __name__ == "__main__":
    main()
