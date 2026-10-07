import unittest
from pathlib import Path

from btc_inventory import ON_DISK_CSV, inventory

ROOT = Path(__file__).resolve().parents[1]


class InventoryTest(unittest.TestCase):
    def test_on_disk_csv(self) -> None:
        facts = inventory(ROOT / ON_DISK_CSV)
        self.assertEqual(facts["rows"], 366)
        self.assertEqual(facts["first_date"], "2022-06-12")
        self.assertEqual(facts["last_date"], "2023-06-12")
        self.assertEqual(facts["historical_script_csv_present"], False)
        self.assertLess(facts["close_min"], facts["close_max"])


if __name__ == "__main__":
    unittest.main()
