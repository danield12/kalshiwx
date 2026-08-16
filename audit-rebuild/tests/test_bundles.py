from datetime import date, datetime, timezone
import unittest

from kalshiwx.bundles import bundle_for
from kalshiwx.locations import get_location


class BundleTests(unittest.TestCase):
    def test_high_cycles_and_window(self):
        bundle = bundle_for(date(2026, 7, 3), "high")
        self.assertEqual([(cycle.model, cycle.initialized_at.hour) for cycle in bundle.cycles], [("gfs", 6), ("rap", 9), ("hrrr", 12)])
        self.assertEqual(bundle.observation_start, datetime(2026, 7, 3, 6, tzinfo=timezone.utc))
        self.assertEqual(bundle.observation_end.hour, 13)

    def test_low_evening_bundle_targets_following_cli_date(self):
        bundle = bundle_for(date(2026, 7, 3), "low")
        self.assertEqual(
            [cycle.initialized_at for cycle in bundle.cycles],
            [
                datetime(2026, 7, 2, 18, tzinfo=timezone.utc),
                datetime(2026, 7, 2, 21, tzinfo=timezone.utc),
                datetime(2026, 7, 3, 0, tzinfo=timezone.utc),
            ],
        )
        self.assertEqual(bundle.observation_start, datetime(2026, 7, 2, 18, tzinfo=timezone.utc))
        self.assertEqual(bundle.observation_end, datetime(2026, 7, 3, 1, tzinfo=timezone.utc))

    def test_location_alias(self):
        self.assertEqual(get_location("KMDW").slug, "chicago")
        self.assertEqual(get_location("new-york").bufkit_station, "KLGA")
