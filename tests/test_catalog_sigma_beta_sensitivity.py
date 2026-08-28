from __future__ import annotations

import unittest

from scripts.descriptive.maintenance import catalog_sigma_beta_sensitivity as script


class CatalogSigmaBetaSensitivityTests(unittest.TestCase):
    def test_registry_covers_all_completed_sensitivity_fits(self) -> None:
        groups = script.group_specs()
        self.assertEqual(len(groups), 4)
        self.assertEqual(
            sum(sum(group.total_counts) for group in groups),
            700,
        )
        self.assertEqual(
            sum(sum(group.selected_counts) for group in groups),
            699,
        )
        self.assertEqual(
            len({group.group_id for group in groups}),
            len(groups),
        )


if __name__ == "__main__":
    unittest.main()
