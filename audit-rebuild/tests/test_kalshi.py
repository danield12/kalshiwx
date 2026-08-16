import unittest

from kalshiwx.kalshi import (
    SeriesCatalogError,
    _is_daily_extreme,
    parse_temperature_series_catalog,
)


class KalshiCatalogTests(unittest.TestCase):
    def test_accepts_temperature_and_temp_titles(self):
        self.assertTrue(_is_daily_extreme("Atlanta Daily High Temperature", "KXHIGHTATL"))
        self.assertTrue(_is_daily_extreme("Washington DC Daily Max Temp", "KXHIGHTDC"))
        self.assertTrue(_is_daily_extreme("New Orleans Max temp Daily", "KXHIGHTNOLA"))

    def test_excludes_non_daily_temperature_contracts(self):
        self.assertFalse(_is_daily_extreme("NYC hourly temperature", "EXAMPLE"))
        self.assertFalse(_is_daily_extreme("Natural disaster in New Orleans", "EXAMPLE"))

    def test_weather_com_source_uses_exact_current_ticker_registry(self):
        rows = parse_temperature_series_catalog([{
            "ticker": "KXHIGHTATL",
            "title": "Atlanta Max Temperature",
            "settlement_sources": [{
                "name": "The Weather Company",
                "url": "https://weather.com/kalshi",
            }],
        }])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["location"], "atlanta")
        self.assertEqual(rows[0]["kind"], "high")
        self.assertEqual(rows[0]["identity_source"], "ticker_registry")
        self.assertEqual(rows[0]["alias_status"], "current")

    def test_current_alias_suppresses_retired_alias_by_default(self):
        items = [
            {
                "ticker": "KXHIGHAUS",
                "title": "Highest temperature in Austin",
                "settlement_sources": [{"url": "https://weather.com/kalshi"}],
            },
            {
                "ticker": "HIGHAUS",
                "title": "Highest temperature in Austin",
                "settlement_sources": [{
                    "url": "https://forecast.weather.gov/product.php?product=CLI&issuedby=AUS",
                }],
            },
        ]
        self.assertEqual(
            [row["series_ticker"] for row in parse_temperature_series_catalog(items)],
            ["KXHIGHAUS"],
        )
        self.assertEqual(
            {row["series_ticker"] for row in parse_temperature_series_catalog(
                items, include_legacy=True,
            )},
            {"KXHIGHAUS", "HIGHAUS"},
        )

    def test_legacy_cli_fallback_requires_matching_title(self):
        rows = parse_temperature_series_catalog([{
            "ticker": "PREVIOUS-ATL-HIGH",
            "title": "Atlanta Daily High Temperature",
            "settlement_sources": [{
                "url": "https://forecast.weather.gov/product.php?product=CLI&issuedby=ATL",
            }],
        }])
        self.assertEqual(rows[0]["location"], "atlanta")
        self.assertEqual(rows[0]["identity_source"], "legacy_cli_url_and_title")

        # The LAS CLI page was also used by a Death Valley product.  It must not
        # be misidentified as the supported Las Vegas series from the URL alone.
        self.assertEqual(parse_temperature_series_catalog([{
            "ticker": "KXDVHIGH",
            "title": "Death Valley maximum temperature",
            "settlement_sources": [{
                "url": "https://forecast.weather.gov/product.php?product=CLI&issuedby=LAS",
            }],
        }]), [])

    def test_unknown_supported_city_ticker_fails_closed(self):
        with self.assertRaisesRegex(SeriesCatalogError, "NEW-ATL-HIGH"):
            parse_temperature_series_catalog([{
                "ticker": "NEW-ATL-HIGH",
                "title": "Atlanta Daily High Temperature",
                "settlement_sources": [{"url": "https://weather.com/kalshi"}],
            }])

    def test_registered_ticker_validates_title_kind_and_location(self):
        with self.assertRaisesRegex(SeriesCatalogError, "registry says high"):
            parse_temperature_series_catalog([{
                "ticker": "KXHIGHTATL",
                "title": "Atlanta Daily Low Temperature",
                "settlement_sources": [{"url": "https://weather.com/kalshi"}],
            }])
        with self.assertRaisesRegex(SeriesCatalogError, "registered location atlanta"):
            parse_temperature_series_catalog([{
                "ticker": "KXHIGHTATL",
                "title": "Boston Daily High Temperature",
                "settlement_sources": [{"url": "https://weather.com/kalshi"}],
            }])
        with self.assertRaisesRegex(SeriesCatalogError, "not an unambiguous daily"):
            parse_temperature_series_catalog([{
                "ticker": "KXHIGHTATL",
                "title": "Atlanta hourly high temperature",
                "settlement_sources": [{"url": "https://weather.com/kalshi"}],
            }])


if __name__ == "__main__":
    unittest.main()
