from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.descriptive import combine_exploration_family_figures as combine


class CombineExplorationFamilyFiguresTests(unittest.TestCase):
    @staticmethod
    def _write_image(path: Path, color: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (120, 40), color).save(path)

    def test_multiple_variants_are_stacked_and_sources_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for variant, color in (("free", "red"), ("fixed", "blue")):
                self._write_image(root / "family" / variant / "figs" / "metric.png", color)

            outputs = combine.consolidate_family(
                root,
                "family",
                ("free", "fixed"),
            )

            self.assertEqual(outputs, (root / "family" / "metric.png",))
            with Image.open(outputs[0]) as image:
                self.assertEqual(image.height, 80)
                self.assertGreater(image.width, 120)
            self.assertFalse((root / "family" / "free" / "figs").exists())
            self.assertFalse((root / "family" / "fixed" / "figs").exists())

    def test_single_variant_figures_are_moved_to_family(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "family" / "free" / "figs" / "metric.png"
            self._write_image(source, "red")

            outputs = combine.consolidate_family(root, "family", ("free",))

            self.assertEqual(outputs, (root / "family" / "metric.png",))
            self.assertTrue(outputs[0].is_file())
            self.assertFalse(source.parent.exists())

    def test_mismatched_variant_figure_sets_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._write_image(root / "family" / "free" / "figs" / "a.png", "red")
            self._write_image(root / "family" / "fixed" / "figs" / "b.png", "blue")

            with self.assertRaisesRegex(ValueError, "must match exactly"):
                combine.consolidate_family(root, "family", ("free", "fixed"))

    def test_obsolete_compensation_figure_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            family_dir = root / "family"
            stale = family_dir / "exploration_beta_u_sigma_contrast_compensation.png"
            self._write_image(stale, "black")
            self._write_image(
                family_dir / "free" / "figs" / "exploration_policy_scale_compensation.png",
                "red",
            )

            combine.consolidate_family(root, "family", ("free",))

            self.assertFalse(stale.exists())
            self.assertTrue(
                (family_dir / "exploration_policy_scale_compensation.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
