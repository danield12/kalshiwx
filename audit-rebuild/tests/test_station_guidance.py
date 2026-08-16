from datetime import datetime, timezone
import unittest

from kalshiwx.lmp_backfill import parse_lmp_station_bulletins
from kalshiwx.locations import LOCATIONS
from kalshiwx.nbm_text_backfill import parse_nbm_station_text
from kalshiwx.station_guidance import station_site_map


LOCATIONS_ALL = tuple(LOCATIONS.values())
INIT = datetime(2024, 7, 14, 13, tzinfo=timezone.utc)


def settlement_ids() -> list[str]:
    return list(station_site_map(LOCATIONS_ALL, INIT.date()))


def lmp_text(stations: list[str] | None = None) -> str:
    lines = []
    for station in stations or settlement_ids():
        lines.extend([
            f" {station}   GFS LAMP GUIDANCE   7/14/2024  1300 UTC",
            " UTC  14 15",
            " TMP  80 81",
            " WGS  NG 12",
            " P01 999 20",
        ])
    return "\n".join(lines)


def nbm_text(product: str, rows: list[str]) -> str:
    lines = []
    for station in settlement_ids():
        lines.append(
            f" {station} NBM V5.0 {product.upper()} GUIDANCE 7/14/2024 1300 UTC"
        )
        lines.extend(rows)
    return "\n".join(lines)


class LmpStationGuidanceTests(unittest.TestCase):
    def test_all_elements_and_categorical_values_are_retained(self):
        rows, diagnostics = parse_lmp_station_bulletins(
            lmp_text(), year=2024, month=7, cycle_hhmm="1330",
        )
        self.assertEqual(diagnostics["site_count"], 20)
        self.assertEqual(diagnostics["elements"], ["P01", "TMP", "WGS"])
        self.assertEqual(len(rows), 20 * 3 * 2)
        gust = next(row for row in rows if row["raw_value"] == "NG")
        self.assertFalse(gust["is_missing"])
        self.assertIsNone(gust["numeric_value"])
        missing = next(row for row in rows if row["raw_value"] == "999")
        self.assertTrue(missing["is_missing"])
        self.assertEqual(
            rows[0]["available_at_proxy"],
            datetime(2024, 7, 14, 13, 45, tzinfo=timezone.utc),
        )

    def test_partial_station_date_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "missing settlement sites"):
            parse_lmp_station_bulletins(
                lmp_text(settlement_ids()[:-1]),
                year=2024, month=7, cycle_hhmm="1330",
            )


class NbmStationGuidanceTests(unittest.TestCase):
    def test_adjacent_fixed_width_values_and_missing_are_aligned(self):
        rows, diagnostics = parse_nbm_station_text(
            nbm_text("nbh", [
                " UTC  14 15",
                " TMP  80 81",
                " SLV 125126",
                " GST -99 12",
            ]),
            initialized_at=INIT,
            product="nbh",
        )
        self.assertEqual(diagnostics["site_count"], 20)
        self.assertEqual(diagnostics["elements"], ["GST", "SLV", "TMP"])
        atlanta_slv = [
            row["raw_value"] for row in rows
            if row["site"] == "atlanta" and row["element"] == "SLV"
        ]
        self.assertEqual(atlanta_slv, ["125", "126"])
        missing = next(row for row in rows if row["raw_value"] == "-99")
        self.assertTrue(missing["is_missing"])

    def test_probability_rows_keep_sparse_columns_and_skip_weekdays(self):
        rows, diagnostics = parse_nbm_station_text(
            nbm_text("nbp", [
                "    SUN 15| MON 16|",
                " FHR   24| 36  48",
                " TXNMN 80| 81  82",
                " W24P1   |     30",
            ]),
            initialized_at=INIT,
            product="nbp",
        )
        self.assertNotIn("SUN", diagnostics["elements"])
        atlanta = [
            (row["forecast_hour"], row["raw_value"])
            for row in rows
            if row["site"] == "atlanta" and row["element"] == "W24P1"
        ]
        self.assertEqual(atlanta, [(24, ""), (36, ""), (48, "30")])

    def test_partial_site_inventory_fails_closed(self):
        first_station = settlement_ids()[0]
        text = (
            f" {first_station} NBM V5.0 NBH GUIDANCE 7/14/2024 1300 UTC\n UTC  14 15\n TMP  80 81"
        )
        with self.assertRaisesRegex(ValueError, "missing settlement sites"):
            parse_nbm_station_text(
                text, initialized_at=INIT, product="nbh",
            )


if __name__ == "__main__":
    unittest.main()
