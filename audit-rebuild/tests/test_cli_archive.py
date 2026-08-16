import base64
from datetime import date
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings
from urllib.parse import parse_qs, urlparse
from zipfile import ZIP_STORED, ZipFile

from kalshiwx.cli_archive import (
    AFOS_BULK_POLICY,
    AfosBulkClient,
    CliArchiveIdentity,
    archive_identity_for,
    bulk_request,
    index_zip,
    load_products,
    load_selector_products,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.final_cli_labels import (
    CliProductValidationError, identity_for, parse_cli_products,
    select_final_cli_label,
)


def raw_product(
    *, center="KFFC", pil="CLIATL", stamp="201909180816", correction="",
):
    suffix = f" {correction}" if correction else ""
    return (
        f"000 \nCDUS42 {center} {stamp[6:]}{suffix}\n{pil}\n\nCLIMATE REPORT\n"
    ).encode()


def product_zip(entries):
    stream = BytesIO()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Duplicate name:")
        with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
            for name, value in entries:
                archive.writestr(name, value)
    return stream.getvalue()


def real_duplicate_product():
    encoded = (
        Path(__file__).parent / "fixtures" / "afos"
        / "CLIAUS_201902102247.txt.b64"
    ).read_text(encoding="ascii").strip()
    value = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(value).hexdigest() != (
        "c51c0d8808aa18def0fd6a3f18c02fa843405ef87e5d8248920e8b18fd07ba65"
    ):
        raise AssertionError("real CLIAUS duplicate fixture checksum differs")
    return value


class CliArchiveTests(unittest.TestCase):
    def test_future_window_is_never_fetched_or_marked_complete(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        calls = []
        client = AfosBulkClient(transport=lambda url: calls.append(url) or b"")
        with TemporaryDirectory() as temporary, self.assertRaisesRegex(
            RuntimeError, "not checksum-complete",
        ):
            client.cache_year(identity, 2026, Path(temporary))
        self.assertEqual(calls, [])

    def test_dated_new_orleans_pil_transition(self):
        location = LOCATIONS["new-orleans"]
        before = archive_identity_for(location, date(2022, 9, 30))
        after = archive_identity_for(location, date(2022, 10, 1))
        self.assertEqual((before.source_station, before.pil), ("KNEW", "CLINEW"))
        self.assertEqual((after.source_station, after.pil), ("KMSY", "CLIMSY"))
        self.assertEqual(before.center, "KLIX")
        self.assertEqual(after.center, "KLIX")

    def test_request_is_one_exact_year_through_next_january_15(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        request = bulk_request(identity, 2019)
        query = parse_qs(urlparse(request["url"]).query)
        self.assertEqual(query["pil"], ["CLIATL"])
        self.assertEqual(query["center"], ["KFFC"])
        self.assertEqual(query["sdate"], ["2019-01-01T00:00Z"])
        self.assertEqual(query["edate"], ["2020-01-15T00:00Z"])
        self.assertEqual(query["limit"], ["9999"])
        self.assertEqual(query["order"], ["asc"])

    def test_index_validates_product_identity_and_checksums(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        value = product_zip([(
            "CLIATL_201909180816.txt", raw_product(),
        )])
        index = index_zip(value, identity, 2019)
        self.assertEqual(index["entry_count"], 1)
        self.assertEqual(
            index["entries"][0]["product_id"],
            "201909180816-KFFC-CDUS42-CLIATL",
        )
        self.assertEqual(index["entries"][0]["archive_count"], 1)
        self.assertEqual(index["policy"], AFOS_BULK_POLICY)

    def test_index_preserves_optional_bbb_and_etx_revision_count(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        raw = raw_product(correction="RRA") + b"\x03" + raw_product(
            stamp="201909180900", correction="RRB",
        )
        index = index_zip(product_zip([("CLIATL_201909180816.txt", raw)]), identity, 2019)
        entry = index["entries"][0]
        self.assertEqual(
            entry["product_id"], "201909180816-KFFC-CDUS42-CLIATL-RRA",
        )
        self.assertEqual(entry["outer_wmo_bbb"], "RRA")
        self.assertEqual(entry["archive_count"], 2)

    def test_real_duplicate_physical_filename_is_ordinal_indexed_not_collapsed(self):
        identity = CliArchiveIdentity("austin", "KAUS", "CLIAUS", "KEWX")
        name = "CLIAUS_201902102247.txt"
        # Exact bytes from both physical entries at ordinals 163/164 in the
        # retained IEM ZIP that stopped the first authentic all-site pilot.
        raw = real_duplicate_product()
        value = product_zip([(name, raw), (name, raw)])
        calls = []
        client = AfosBulkClient(transport=lambda url: calls.append(url) or value)
        with TemporaryDirectory() as temporary:
            path, _index_path, _provenance_path, index = client.cache_year(
                identity, 2019, Path(temporary),
            )
            client.cache_year(identity, 2019, Path(temporary))
            self.assertEqual(len(calls), 1)
            self.assertEqual(index["entry_count"], 2)
            self.assertEqual(
                [item["zip_ordinal"] for item in index["entries"]], [0, 1],
            )
            self.assertNotEqual(
                index["entries"][0]["physical_entry_id"],
                index["entries"][1]["physical_entry_id"],
            )
            self.assertTrue(all(
                item["duplicate_product_content"] == "identical"
                and item["duplicate_filename_count"] == 2
                and item["byte_count"] == 2565
                and item["sha256"]
                == "c51c0d8808aa18def0fd6a3f18c02fa843405ef87e5d8248920e8b18fd07ba65"
                for item in index["entries"]
            ))
            loaded = load_products(path, index)
            selector_products = load_selector_products(path, index)
            tampered = json.loads(json.dumps(index))
            tampered["entries"][1]["header_offset"] = (
                tampered["entries"][0]["header_offset"]
            )
            tampered["entries_sha256"] = hashlib.sha256(json.dumps(
                tampered["entries"], sort_keys=True, separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")).hexdigest()
            with self.assertRaisesRegex(RuntimeError, "changed after indexing"):
                load_products(path, tampered)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(len(selector_products), 2)
        self.assertNotEqual(
            selector_products[0].physical_entry_id,
            selector_products[1].physical_entry_id,
        )
        self.assertEqual(len(parse_cli_products(selector_products)), 2)
        selection = select_final_cli_label(
            identity_for("austin", date(2019, 2, 10)), selector_products,
        )
        self.assertEqual(len(selection.candidate_audit), 2)
        self.assertEqual(sum(
            item.disposition == "duplicate_non_governing"
            for item in selection.candidate_audit
        ), 1)

    def test_real_boston_outer_id_collision_preserves_internal_wmo_revisions(self):
        identity = CliArchiveIdentity("boston", "KBOS", "CLIBOS", "KBOX")
        # The authentic 2019 ZIP has this same physical filename twice, with
        # internal WMO clocks 21:49/21:53 and different bytes. The outer IEM
        # ID is therefore not a unique revision identity.
        name = "CLIBOS_201911112148.txt"
        earlier = raw_product(
            center="KBOX", pil="CLIBOS", stamp="201911112149",
        )
        later = raw_product(
            center="KBOX", pil="CLIBOS", stamp="201911112153",
        ) + b"SNOW DEPTH MM\n"
        value = product_zip([(name, earlier), (name, later)])
        index = index_zip(value, identity, 2019)
        self.assertTrue(all(
            item["duplicate_product_content"] == "conflicting"
            for item in index["entries"]
        ))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "products.zip"
            path.write_bytes(value)
            selector_products = load_selector_products(path, index)
        parsed = parse_cli_products(selector_products)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(
            [item.available_at.isoformat() for item in parsed],
            ["2019-11-11T21:49:00+00:00", "2019-11-11T21:53:00+00:00"],
        )
        self.assertEqual({item.raw_sha256 for item in parsed}, {
            item["sha256"] for item in index["entries"]
        })
        self.assertEqual(len({item.physical_entry_id for item in parsed}), 2)

    def test_outer_archive_time_need_not_equal_internal_wmo_minute(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        value = product_zip([(
            "CLIATL_201904162210.txt",
            raw_product(stamp="201904162211"),
        )])
        entry = index_zip(value, identity, 2019)["entries"][0]
        self.assertEqual(entry["entered_at"], "2019-04-16T22:10:00Z")
        self.assertEqual(entry["outer_wmo_ddhhmm"], "162211")

    def test_index_accepts_raw_nws_crcrlf_line_endings(self):
        # IEM's 2025 bulk ZIPs can carry products in raw NWS dissemination
        # form with \r\r\n terminators (observed CLIATL_202503190034.txt);
        # heading identity is enforced on content, never on CR count.
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        raw = raw_product().replace(b"\n", b"\r\r\n")
        value = product_zip([("CLIATL_201909180816.txt", raw)])
        entry = index_zip(value, identity, 2019)["entries"][0]
        self.assertEqual(entry["entry_name"], "CLIATL_201909180816.txt")
        self.assertEqual(entry["center"], "KFFC")

    def test_index_rejects_wrong_center_or_pil(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        for label, name, raw in (
            ("center", "CLIATL_201909180816.txt", raw_product(center="KBOX")),
            ("pil", "CLIATL_201909180816.txt", raw_product(pil="CLIBOS")),
            ("filename", "CLIBOS_201909180816.txt", raw_product()),
        ):
            with self.subTest(label=label), self.assertRaises(ValueError):
                index_zip(product_zip([(name, raw)]), identity, 2019)

    def test_cache_is_atomic_checksum_validating_and_resumable(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        value = product_zip([(
            "CLIATL_201909180816.txt", raw_product(),
        )])
        calls = []
        client = AfosBulkClient(transport=lambda url: calls.append(url) or value)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            zip_path, index_path, provenance_path, index = client.cache_year(
                identity, 2019, root,
            )
            self.assertEqual(len(calls), 1)
            client.cache_year(identity, 2019, root)
            self.assertEqual(len(calls), 1)
            products = load_products(zip_path, index)
            self.assertEqual(products[0]["raw"], raw_product())
            selected = load_selector_products(zip_path, index)
            self.assertEqual(selected[0].archive_count, 1)
            self.assertEqual(selected[0].cccc, "KFFC")
            self.assertTrue(index_path.is_file())
            self.assertEqual(
                json.loads(provenance_path.read_text())["zip_sha256"],
                index["zip_sha256"],
            )
            stale = json.loads(provenance_path.read_text())
            stale["fetched_at"] = "2019-12-31T23:59:59Z"
            provenance_path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(RuntimeError, "identity/checksum"):
                client.cache_year(identity, 2019, root)
            stale["fetched_at"] = "2026-08-13T00:00:00Z"
            provenance_path.write_text(json.dumps(stale))
            zip_path.write_bytes(zip_path.read_bytes() + b"tamper")
            with self.assertRaisesRegex(RuntimeError, "identity/checksum"):
                client.cache_year(identity, 2019, root)

    def test_cache_and_index_bind_custom_base_url_and_entry_digest(self):
        identity = CliArchiveIdentity("atlanta", "KATL", "CLIATL", "KFFC")
        value = product_zip([(
            "CLIATL_201909180816.txt", raw_product(),
        )])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = AfosBulkClient(
                "https://archive.example.test",
                transport=lambda _url: value,
            )
            zip_path, index_path, _provenance, index = first.cache_year(
                identity, 2019, root,
            )
            self.assertTrue(str(index["request"]["url"]).startswith(
                "https://archive.example.test/"
            ))
            with self.assertRaisesRegex(RuntimeError, "identity/checksum"):
                AfosBulkClient(
                    "https://different.example.test",
                    transport=lambda _url: value,
                ).cache_year(identity, 2019, root)
            tampered = json.loads(index_path.read_text())
            tampered["entries"][0]["byte_count"] += 1
            with self.assertRaisesRegex(RuntimeError, "index identity/checksum"):
                load_products(zip_path, tampered)


if __name__ == "__main__":
    unittest.main()
