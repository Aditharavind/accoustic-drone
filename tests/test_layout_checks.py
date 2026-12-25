"""Field stand preset and the plate-facing sanity check."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import array_layout as layout


class LayoutChecks(unittest.TestCase):
    def test_factory_and_field_stand_face_outward(self):
        self.assertEqual(layout.facing_problems(layout.factory()), [])
        stand = layout.field_stand_1217()
        self.assertEqual(layout.facing_problems(stand), [])
        self.assertEqual(layout.decode(layout.values(stand)), stand)

    def test_swapped_names_are_reported(self):
        stand = layout.field_stand_1217()
        stand["A8"]["yaw_deg"], stand["B2"]["yaw_deg"] = stand["B2"]["yaw_deg"], stand["A8"]["yaw_deg"]
        names = [p[0] for p in layout.facing_problems(stand)]
        self.assertEqual(sorted(names), ["A8", "B2"])
        self.assertIn("Check that the plate names", layout.message(stand))

    def test_factory_message_mentions_field_order(self):
        self.assertIn("reverse plate order", layout.message(layout.factory()))


if __name__ == "__main__":
    unittest.main()
