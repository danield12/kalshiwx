from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from kalshiwx.snapshots import (
    LATE_INGESTION_REASON,
    LATE_SOURCE_REASON,
    ForecastSnapshot,
    SnapshotValidationError,
    SourceAsset,
    read_manifest,
    write_manifest,
)


UTC = timezone.utc


def source_asset(
    source: str = "nbm",
    feature_block: str = "surface_patch",
    *,
    available_at: datetime = datetime(2026, 7, 15, 13, 50, tzinfo=UTC),
    ingested_at: datetime | None = None,
) -> SourceAsset:
    return SourceAsset(
        source=source,
        feature_block=feature_block,
        issued_at=datetime(2026, 7, 15, 13, tzinfo=UTC),
        valid_at=datetime(2026, 7, 15, 18, tzinfo=UTC),
        available_at=available_at,
        ingested_at=(
            ingested_at
            if ingested_at is not None
            else max(available_at, datetime(2026, 7, 15, 13, 51, tzinfo=UTC))
        ),
        checksum="a" * 64,
        extractor_version="patches-v1",
        uri=f"s3://weather/{source}.grib2",
    )


def snapshot(*assets: SourceAsset) -> ForecastSnapshot:
    return ForecastSnapshot(
        site="KMDW",
        target_kind="high",
        target_date=date(2026, 7, 15),
        decision_lane="14Z",
        decision_time=datetime(2026, 7, 15, 14, tzinfo=UTC),
        assets=assets,
    )


class SourceAssetTests(unittest.TestCase):
    def test_naive_timestamp_is_rejected(self):
        with self.assertRaisesRegex(SnapshotValidationError, "timezone-aware"):
            SourceAsset(
                source="nbm",
                feature_block="surface_patch",
                issued_at=datetime(2026, 7, 15, 13),
                valid_at=datetime(2026, 7, 15, 18, tzinfo=UTC),
                available_at=datetime(2026, 7, 15, 13, 50, tzinfo=UTC),
                ingested_at=datetime(2026, 7, 15, 13, 51, tzinfo=UTC),
                checksum="a" * 64,
                extractor_version="v1",
            )

    def test_missing_asset_requires_reason_but_not_timestamps(self):
        asset = SourceAsset(
            source="goes",
            feature_block="cloud_patch",
            issued_at=None,
            valid_at=None,
            available_at=None,
            ingested_at=None,
            checksum=None,
            extractor_version="v1",
            missing=True,
            missing_reason="upstream_not_published",
        )
        self.assertFalse(asset.is_usable_at(datetime(2026, 7, 15, 14, tzinfo=UTC)))
        with self.assertRaisesRegex(SnapshotValidationError, "missing_reason"):
            SourceAsset(
                source="goes",
                feature_block="cloud_patch",
                issued_at=None,
                valid_at=None,
                available_at=None,
                ingested_at=None,
                checksum=None,
                extractor_version="v1",
                missing=True,
            )

    def test_available_and_ingested_chronology_is_validated(self):
        with self.assertRaisesRegex(SnapshotValidationError, "ingested_at"):
            SourceAsset(
                source="nbm",
                feature_block="surface_patch",
                issued_at=datetime(2026, 7, 15, 13, tzinfo=UTC),
                valid_at=datetime(2026, 7, 15, 18, tzinfo=UTC),
                available_at=datetime(2026, 7, 15, 13, 50, tzinfo=UTC),
                ingested_at=datetime(2026, 7, 15, 13, 49, tzinfo=UTC),
                checksum="a" * 64,
                extractor_version="v1",
            )

    def test_prospective_mode_requires_local_ingestion_by_cutoff(self):
        asset = source_asset(
            available_at=datetime(2026, 7, 15, 13, 50, tzinfo=UTC),
            ingested_at=datetime(2026, 7, 15, 14, 5, tzinfo=UTC),
        )
        cutoff = datetime(2026, 7, 15, 14, tzinfo=UTC)
        self.assertTrue(asset.is_usable_at(cutoff, mode="historical"))
        self.assertFalse(asset.is_usable_at(cutoff, mode="prospective"))
        with self.assertRaisesRegex(ValueError, "usability mode"):
            asset.is_usable_at(cutoff, mode="future")


class ForecastSnapshotTests(unittest.TestCase):
    def test_cutoff_is_inclusive(self):
        at_cutoff = source_asset(available_at=datetime(2026, 7, 15, 14, tzinfo=UTC))
        manifest = snapshot(at_cutoff)
        manifest.validate()
        self.assertEqual(manifest.usable_assets, (at_cutoff,))

    def test_late_source_is_rejected_until_explicitly_masked(self):
        on_time = source_asset()
        late = source_asset(
            source="hrrr",
            feature_block="fine_patch",
            available_at=datetime(2026, 7, 15, 14, 0, 1, tzinfo=UTC),
        )
        unmasked = snapshot(on_time, late)
        with self.assertRaisesRegex(SnapshotValidationError, "hrrr/fine_patch"):
            unmasked.validate()

        masked = unmasked.mask_late_sources()
        masked.validate()
        self.assertEqual(masked.usable_assets, (on_time,))
        self.assertEqual(len(masked.missing_assets), 1)
        self.assertTrue(masked.missing_assets[0].missing)
        self.assertEqual(masked.missing_assets[0].missing_reason, LATE_SOURCE_REASON)
        # Masking does not erase evidence of when or what was received.
        self.assertEqual(masked.missing_assets[0].available_at, late.available_at)
        self.assertEqual(masked.missing_assets[0].checksum, late.checksum)

    def test_prospective_snapshot_masks_late_local_ingestion(self):
        received_late = source_asset(
            available_at=datetime(2026, 7, 15, 13, 50, tzinfo=UTC),
            ingested_at=datetime(2026, 7, 15, 14, 5, tzinfo=UTC),
        )
        manifest = snapshot(received_late)

        # A historical reconstruction may use a product that was public by
        # cutoff, while a prospective replay may only use bytes it had then.
        manifest.validate()
        with self.assertRaisesRegex(SnapshotValidationError, "prospective"):
            manifest.validate(mode="prospective")
        self.assertEqual(manifest.usable_assets_for("historical"), (received_late,))
        self.assertEqual(manifest.usable_assets_for("prospective"), ())

        masked = manifest.mask_late_sources(mode="prospective")
        masked.validate(mode="prospective")
        self.assertEqual(masked.missing_assets[0].missing_reason, LATE_INGESTION_REASON)

    def test_write_refuses_an_unmasked_late_source(self):
        late = source_asset(available_at=datetime(2026, 7, 15, 14, 1, tzinfo=UTC))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "snapshot.json"
            with self.assertRaises(SnapshotValidationError):
                write_manifest(snapshot(late), destination)
            self.assertFalse(destination.exists())

    def test_canonical_hash_ignores_asset_order_and_offsets(self):
        first = source_asset("nbm", "surface_patch")
        second = source_asset("lamp", "station_guidance")
        ordered = snapshot(first, second)

        central = timezone(timedelta(hours=-5))
        offset_first = SourceAsset(
            source=first.source,
            feature_block=first.feature_block,
            issued_at=first.issued_at.astimezone(central),
            valid_at=first.valid_at.astimezone(central),
            available_at=first.available_at.astimezone(central),
            ingested_at=first.ingested_at.astimezone(central),
            checksum=first.checksum,
            extractor_version=first.extractor_version,
            uri=first.uri,
        )
        reordered = snapshot(second, offset_first)

        self.assertEqual(ordered.canonical_json(), reordered.canonical_json())
        self.assertEqual(ordered.content_hash, reordered.content_hash)
        self.assertEqual(len(ordered.content_hash), 64)

    def test_atomic_write_read_round_trip(self):
        manifest = snapshot(source_asset())
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "snapshot.json"
            returned = write_manifest(manifest, destination)
            self.assertEqual(returned, destination)
            self.assertEqual(destination.read_text(encoding="utf-8"), manifest.canonical_json() + "\n")
            self.assertEqual(read_manifest(destination), manifest)
            self.assertFalse(list(destination.parent.glob("*.tmp")))

    def test_reader_rejects_unknown_schema_version(self):
        payload = snapshot(source_asset()).to_dict()
        payload["schema_version"] = 999
        with self.assertRaisesRegex(SnapshotValidationError, "unsupported"):
            ForecastSnapshot.from_json(json.dumps(payload))

    def test_target_and_lane_validation(self):
        with self.assertRaisesRegex(SnapshotValidationError, "target_kind"):
            ForecastSnapshot(
                site="KMDW",
                target_kind="median",
                target_date=date(2026, 7, 15),
                decision_lane="14Z",
                decision_time=datetime(2026, 7, 15, 14, tzinfo=UTC),
            )
        with self.assertRaisesRegex(SnapshotValidationError, "decision_lane"):
            ForecastSnapshot(
                site="KMDW",
                target_kind="high",
                target_date=date(2026, 7, 15),
                decision_lane=" ",
                decision_time=datetime(2026, 7, 15, 14, tzinfo=UTC),
            )


if __name__ == "__main__":
    unittest.main()
