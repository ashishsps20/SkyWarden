"""Keep published example measurements consistent with the current export contract."""

import csv
import re
import unittest
from pathlib import Path

from PIL import Image

from src.core.render import export_csv
from src.data.common import allegiance

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "docs" / "assets" / "exports"


class DemoTests(unittest.TestCase):
    def test_offline_player_references_resolve(self):
        player = ROOT / "docs" / "assets" / "demo" / "index.html"
        html = player.read_text(encoding="utf-8")
        links = re.findall(r'(?:href|src|poster)="([^"]+)"', html)
        self.assertIn("SkyWarden-demo.mp4", links)
        for link in links:
            if link.startswith(("https://", "#")):
                continue
            with self.subTest(link=link):
                target = (player.parent / link.partition("#")[0]).resolve()
                self.assertTrue(target.is_relative_to(ROOT))
                self.assertTrue(target.is_file())

    def test_product_tour_panels_match(self):
        screenshots = ROOT / "docs" / "assets" / "screenshots"
        with (
            Image.open(screenshots / "explorer.png") as friend,
            Image.open(screenshots / "enemy.png") as enemy,
        ):
            self.assertEqual(friend.size, enemy.size)
            friend.verify()
            enemy.verify()

    def test_examples_use_current_fields_and_class_mapping(self):
        header = export_csv([], (1, 1), [])
        fields = next(csv.reader(header.splitlines()))
        for folder in (EXPORTS, EXPORTS / "enemy", EXPORTS / "paired"):
            with self.subTest(folder=folder.name):
                with (folder / "skywarden.csv").open(encoding="utf-8", newline="") as stream:
                    self.assertEqual(stream.readline(), header)
                    rows = list(csv.DictReader(stream, fieldnames=fields))
                self.assertTrue(rows)
                for index, row in enumerate(rows, 1):
                    self.assertEqual(int(row["id"]), index)
                    self.assertEqual(row["allegiance"], allegiance(row["type"]))

    def test_sample_masks_match_downloaded_counts(self):
        # The two boxes in paired.png are disjoint. Overlapping masks need a union.
        samples = {
            "be200.jpg": EXPORTS,
            "us2.jpg": EXPORTS / "enemy",
            "paired.png": EXPORTS / "paired",
        }
        for name, folder in samples.items():
            with self.subTest(sample=name):
                with (folder / "skywarden.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                with (
                    Image.open(ROOT / "samples" / name) as photo,
                    Image.open(folder / "skywarden.png") as overlay,
                    Image.open(folder / "skywarden-mask.png") as mask,
                ):
                    self.assertEqual(overlay.size, photo.size)
                    self.assertEqual(mask.size, photo.size)
                    for row in rows:
                        self.assertEqual((int(row["width_px"]), int(row["height_px"])), mask.size)
                    counts = mask.histogram()
                    self.assertEqual(counts[0] + counts[255], mask.width * mask.height)
                    self.assertEqual(counts[255], sum(int(row["mask_pixels"]) for row in rows))
