"""Simulate training and publication in a disposable checkout without model inference."""

import json
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.core import ROOT, publication, train
from src.core.segmentation import Segment
from src.data.common import file_sha256
from src.data.dataset import inspect_dataset
from src.data.frames import convert
from src.evaluation import detection, release
from src.evaluation.records import METRICS, scores
from src.interface import session


class PublicationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.active = self.root / "models/best.pt"
        self.active.parent.mkdir()
        self.active.write_bytes(b"original")
        self.readme = self.root / "README.md"
        self.readme.write_bytes((ROOT / "README.md").read_bytes())
        self.report = self.root / publication.RESULTS / "metrics.json"
        self.raw = self.root / "photos"
        self.raw.mkdir()
        for i in range(20):
            Image.new("RGB", (32, 32), (i, 0, 0)).save(self.raw / f"{i}.png")
            (self.raw / f"{i}.csv").write_text(
                "width,height,class,xmin,ymin,xmax,ymax\n32,32,F16,2,2,30,30\n", encoding="utf-8"
            )
        self.data = self.root / "data/dataset.yaml"
        convert(self.raw, self.data.parent)
        self.candidate = b"version1"
        self.test_score = 0.25
        self.seen = 2
        self.trainer = MagicMock()
        self.trainer.train.side_effect = self.fake_train
        self.evaluator = MagicMock()
        self.evaluator.val.side_effect = self.fake_val
        stack.enter_context(patch.object(release, "ROOT", self.root))
        stack.enter_context(patch.object(train, "detector_from", return_value=self.trainer))
        stack.enter_context(patch.object(detection, "detector_from", return_value=self.evaluator))
        stack.enter_context(patch.object(session, "ROOT", self.root))
        stack.enter_context(patch.object(session, "CHECKPOINT", self.active))
        stack.enter_context(patch.dict(os.environ, YOLO_MODEL_PATH=str(self.active)))

    def fake_train(self, **opts):
        self.assertEqual(opts["data"], str(self.data))
        folder = Path(opts["project"]) / opts["name"]
        (folder / "weights").mkdir(parents=True)
        best = folder / "weights/best.pt"
        best.write_bytes(self.candidate)
        (folder / "weights/last.pt").write_bytes(b"last")
        (folder / "results.csv").write_text(
            "epoch," + ",".join(METRICS) + "\n1,0.1,0.2,0.3,0.4\n", encoding="utf-8", newline="\r\n"
        )
        Image.new("RGB", (8, 8)).save(folder / "results.png")
        stats = SimpleNamespace(
            nt_per_class=np.array([4]), results_dict=dict.fromkeys(METRICS, 0.5)
        )
        self.trainer.trainer = SimpleNamespace(
            best=best,
            epoch=0,
            best_fitness=0.4,
            fitness=0.4,
            args=SimpleNamespace(imgsz=320),
            train_loader=SimpleNamespace(dataset=range(14)),
            validator=SimpleNamespace(seen=4, metrics=stats),
        )
        event, callback = self.trainer.add_callback.call_args.args
        self.assertEqual(event, "on_model_save")
        callback(self.trainer.trainer)
        self.trainer.model.parameters.return_value = [SimpleNamespace(numel=lambda: 1234)]

    def fake_val(self, **opts):
        self.assertEqual((opts["split"], opts["fraction"], opts["imgsz"]), ("test", 1.0, 320))
        output = Path(opts["project"]) / opts["name"]
        output.mkdir()
        Image.new("RGB", (8, 8)).save(output / "BoxPR_curve.png")
        result = SimpleNamespace(
            nt_per_class=np.array([2]),
            save_dir=output,
            results_dict=dict.fromkeys(METRICS, self.test_score),
        )
        event, confirm = self.evaluator.add_callback.call_args.args
        self.assertEqual(event, "on_val_end")
        confirm(SimpleNamespace(seen=self.seen, metrics=result))
        return result

    def stage(self, name="run", *flags):
        argv = [
            "train",
            "frozen",
            "--data",
            str(self.data),
            "--output",
            str(self.root / name),
            "--weights",
            str(self.active),
            "--epochs",
            "1",
            "--imgsz",
            "320",
            *flags,
        ]
        with patch.object(sys, "argv", argv):
            train.main()

    def test_staged_run_then_publish_without_training_again(self):
        self.stage()
        self.assertFalse(self.report.exists())
        self.assertEqual(self.active.read_bytes(), b"original")
        self.evaluator.val.assert_not_called()
        candidate = self.root / "run/weights/best.pt"
        argv = [
            "test",
            "--publish",
            "--weights",
            str(candidate),
            "--data",
            str(self.data),
            "--output",
            str(self.root / "test"),
        ]
        with patch.object(sys, "argv", argv):
            detection.main()
        self.trainer.train.assert_called_once()
        self.assertEqual(self.active.read_bytes(), self.candidate)
        report = session.active_report()
        self.assertEqual(report["weights_sha256"], file_sha256(self.active))
        self.assertEqual(report["parameters"], 1234)
        self.assertEqual(report["selected_epoch"], 1)
        self.assertEqual([report[s]["images"] for s in ("train", "val", "test")], [14, 4, 2])
        self.assertNotIn("selection_images", report)
        self.assertNotIn(str(self.root), self.report.read_text(encoding="utf-8"))
        readme = self.readme.read_text(encoding="utf-8")
        self.assertIn("10.000% | 50.000% | **25.000%**", readme)
        self.assertIn("test-BoxPR_curve.png", readme)
        self.assertNotIn("81.434%", readme)
        self.assertNotIn("val_batch1", readme)
        csv_path = self.report.parent / "results.csv"
        self.assertNotIn(b"\r", csv_path.read_bytes())
        self.assertEqual(report["history_sha256"], file_sha256(csv_path))
        with patch.dict(os.environ, YOLO_MODEL_PATH=str(candidate)):
            self.assertIsNone(session.active_report())
        self.active.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "differ"):
            session.active_report()

    def test_second_publication_refreshes_uploaded_photo_and_report(self):
        self.stage("a", "--publish")
        stat = self.active.stat()
        with patch("src.core.detector.predict", return_value=[]) as predict:
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            app.file_uploader[0].set_value(
                ("a.png", (self.raw / "0.png").read_bytes(), "image/png")
            ).run()
            self.assertFalse(app.exception)
            self.assertIn("25.0%", app.caption[0].value)
            self.candidate, self.test_score = b"version2", 0.65
            self.stage("b", "--publish")
            os.utime(self.active, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("65.0%", app.caption[0].value)
            self.assertEqual(predict.call_count, 2)
            self.assertNotEqual(*(call.args[-1] for call in predict.call_args_list))
        text = self.readme.read_text(encoding="utf-8")
        self.assertEqual(text.count(release.BEGIN), 1)
        self.assertNotIn("25.000%", text)
        self.assertEqual(self.active.read_bytes(), self.candidate)

    def test_incomplete_or_invalid_scores_cannot_publish(self):
        self.seen = 1
        before = self.readme.read_bytes()
        with self.assertRaises(SystemExit):
            self.stage("missing", "--publish")
        self.assertEqual(self.active.read_bytes(), b"original")
        self.assertEqual(self.readme.read_bytes(), before)
        self.assertFalse(self.report.exists())
        for invalid in (float("nan"), float("inf"), 1.01, -0.1):
            with self.assertRaises(ValueError):
                scores(dict.fromkeys(METRICS, invalid))

    def test_changed_checkpoints_and_overlap_are_refused(self):
        self.stage()
        weights = self.root / "run/weights/best.pt"
        weights.write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "differs"):
            detection.training_record(weights)
        data = inspect_dataset(self.data)
        with self.assertRaisesRegex(ValueError, "overlap"):
            detection.check_test(data, data.images["test"], self.root / "run", None)

    def test_publication_rolls_back_if_checkpoint_is_locked(self):
        self.stage("a", "--publish")
        before = [p.read_bytes() for p in (self.active, self.readme, self.report)]
        rename = Path.rename

        def interrupt(path, target):
            if path == self.root / publication.PENDING / "next/best.pt":
                raise PermissionError("locked checkpoint")
            return rename(path, target)

        self.test_score, self.candidate = 0.71, b"version2"
        with patch.object(Path, "rename", interrupt), self.assertRaises(SystemExit):
            self.stage("b", "--publish")
        self.assertEqual(before, [p.read_bytes() for p in (self.active, self.readme, self.report)])
        self.assertFalse((self.root / publication.PENDING).exists())

    def test_unfinished_swap_recovers_on_app_read(self):
        self.stage("a", "--publish")
        pending = self.root / publication.PENDING
        (pending / "next").mkdir(parents=True)
        (pending / "previous").mkdir()
        (pending / "transaction.json").write_text(
            json.dumps([target.name for target in publication.TARGETS]), encoding="utf-8"
        )
        for path in (self.active, self.readme, self.report.parent):
            path.rename(pending / "previous" / path.name)
        self.active.write_bytes(b"interrupted")
        self.assertEqual(session.active_report()["weights_sha256"], file_sha256(self.active))
        self.assertEqual(self.active.read_bytes(), self.candidate)
        self.assertFalse(pending.exists())

    def test_mask_results_require_same_detector(self):
        self.stage("a", "--publish")
        record = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(record["masks"], {})
        masks = {"labels": {}, "detector": {"detector_sha256": "other"}}
        with self.assertRaisesRegex(ValueError, "different detector"):
            release._mask_summary(masks, record["weights_sha256"], 2)

    def test_fresh_stage_and_both_mask_modes_use_matching_inputs(self):
        masks = self.root / "references"
        masks.mkdir()
        mask = Image.new("1", (32, 32))
        mask.paste(255, (2, 2, 30, 30))
        for image in (self.data.parent / "test/images").iterdir():
            mask.save(masks / image.name)
        sam = self.root / "sam.pth"
        sam.write_bytes(b"fake sam")
        argv = [
            "train",
            "full",
            "--data",
            str(self.data),
            "--output",
            str(self.root / "fresh"),
            "--epochs",
            "1",
            "--publish",
            "--masks",
            str(masks),
        ]
        yolo = MagicMock(return_value=self.trainer)
        with (
            patch.object(sys, "argv", argv),
            patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=yolo)}),
            patch("src.evaluation.masks.fetch_base", return_value=sam),
            patch("src.evaluation.masks.load_sam"),
            patch("src.evaluation.masks.predict", return_value=[]) as predict,
            patch("src.evaluation.masks.segment_boxes", return_value=[Segment(mask, 1, 784)]),
        ):
            train.main()
        yolo.assert_called_once_with("yolov8m.yaml")
        self.assertFalse(self.trainer.train.call_args.kwargs["pretrained"])
        self.assertEqual(predict.call_args.args[1], self.root / "fresh/weights/best.pt")
        report = session.active_report()
        self.assertFalse(report["unknown_prior_split"])
        self.assertEqual(report["masks"]["labels"]["pixel_totals"]["iou"], 1)
        self.assertEqual(report["masks"]["detector"]["pixel_totals"]["dice"], 0)
        self.assertNotIn("images", report["masks"]["labels"])
        self.stage("without-masks", "--publish")
        self.assertFalse(session.active_report()["masks"])
        self.assertNotIn("Pixel Dice", self.readme.read_text(encoding="utf-8"))

    def test_reject_crop_publication_without_full_frame_test_data(self):
        argv = [
            "train",
            "crops",
            "--data",
            str(self.data),
            "--output",
            str(self.root / "crop"),
            "--weights",
            str(self.active),
            "--publish",
        ]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            train.main()
        self.trainer.train.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_preserve_user_files_inside_managed_folder(self):
        self.stage("a", "--publish")
        extra = self.report.parent / "notes.txt"
        extra.write_text("keep", encoding="utf-8")
        self.candidate = b"version2"
        with self.assertRaises(SystemExit):
            self.stage("b", "--publish")
        self.assertEqual(extra.read_text(encoding="utf-8"), "keep")
        self.assertEqual(self.active.read_bytes(), b"version1")
