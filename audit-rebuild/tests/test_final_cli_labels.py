from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path

import pytest

from kalshiwx.final_cli_labels import (
    CliProductInput,
    CliProductValidationError,
    identity_for,
    parse_cli_products,
    product_from_afos,
    select_final_cli_label,
    select_final_cli_labels,
)


UTC = timezone.utc
ROOT = Path(__file__).resolve().parents[1]
AUDIT_ROOT = ROOT / "artifacts/cli-label-settlement-audit"


def _raw(
    *,
    wmo: str,
    cccc: str,
    pil: str,
    heading: str,
    period: str = "YESTERDAY",
    high: str = "70",
    low: str = "50",
    correction: str = "",
    preliminary: bool = False,
    issue_line: str = "1234 AM CST TUE JAN 2 2024",
    site: str = "OKLAHOMA CITY",
) -> bytes:
    valid = "VALID TODAY AS OF 1200 AM LOCAL TIME.\n" if preliminary else ""
    correction_suffix = f" {correction}" if correction else ""
    return (
        f"001\nCDUS44 {cccc} {wmo}{correction_suffix}\n{pil}\n\n"
        f"CLIMATE REPORT\nNATIONAL WEATHER SERVICE TEST\n{issue_line}\n\n"
        f"...THE {site} CLIMATE SUMMARY FOR {heading}...\n{valid}\n"
        "TEMPERATURE (F)\n"
        f" {period}\n"
        f"  MAXIMUM         {high}    300 PM\n"
        f"  MINIMUM         {low}    600 AM\n\n"
        "PRECIPITATION (IN)\n"
    ).encode()


def _product(
    product_id: str,
    raw: bytes,
    *,
    count: int = 1,
    pil: str | None = None,
    cccc: str | None = None,
) -> CliProductInput:
    parts = product_id.split("-")
    return CliProductInput(
        product_id=product_id,
        entered_at=datetime.strptime(parts[0], "%Y%m%d%H%M").replace(tzinfo=UTC),
        cccc=cccc or parts[1],
        pil=pil or parts[3],
        raw_bytes=raw,
        archive_count=count,
        source_url=f"https://example.test/{product_id}",
    )


def test_identity_uses_exact_dated_new_orleans_station_and_reviewed_center():
    old = identity_for("new-orleans", date(2022, 9, 30))
    new = identity_for("new-orleans", date(2022, 10, 1))

    assert (old.station_id, old.pil, old.cccc) == ("KNEW", "CLINEW", "KLIX")
    assert (new.station_id, new.pil, new.cccc) == ("KMSY", "CLIMSY", "KLIX")
    assert old.source_end_date == date(2022, 9, 30)
    assert new.source_start_date == date(2022, 10, 1)


def test_afos_metadata_product_timestamp_and_hashes_fail_closed():
    raw = _raw(
        wmo="020601", cccc="KOUN", pil="CLIOKC", heading="JANUARY 1 2024"
    )
    metadata = {
        "product_id": "202401020600-KOUN-CDUS44-CLIOKC",
        "entered": "2024-01-02T06:00:00Z",
        "pil": "CLIOKC",
        "cccc": "KOUN",
        "count": 1,
    }
    product = product_from_afos(
        metadata,
        raw,
        expected_raw_sha256=hashlib.sha256(raw).hexdigest(),
        expected_byte_count=len(raw),
    )
    assert product.raw_sha256 == hashlib.sha256(raw).hexdigest()

    with pytest.raises(CliProductValidationError, match="timestamp mismatch"):
        product_from_afos({**metadata, "entered": "2024-01-02T06:01:00Z"}, raw)
    with pytest.raises(CliProductValidationError, match="metadata PIL"):
        product_from_afos({**metadata, "pil": "CLITST"}, raw)
    with pytest.raises(CliProductValidationError, match="raw SHA-256"):
        product_from_afos(metadata, raw, expected_raw_sha256="0" * 64)


def test_internal_wmo_correction_is_preserved_when_outer_id_has_no_bbb():
    raw = _raw(
        wmo="020601", cccc="KOUN", pil="CLIOKC",
        heading="JANUARY 1 2024", correction="RRA",
    )
    product = _product("202401020600-KOUN-CDUS44-CLIOKC", raw)

    parsed = parse_cli_products((product,))

    assert len(parsed) == 1
    assert parsed[0].correction == "RRA"
    assert "wmo_correction_mismatch" not in parsed[0].rejection_reasons
    selected = select_final_cli_label(
        identity_for("oklahoma-city", date(2024, 1, 1)), (product,)
    )
    assert selected.selected_segments[0].correction == "RRA"
    assert selected.candidate_audit[0].correction == "RRA"


def test_authenticated_same_outer_id_revisions_use_internal_wmo_availability():
    raw_earlier = _raw(
        wmo="020601", cccc="KOUN", pil="CLIOKC",
        heading="JANUARY 1 2024", high="70", low="50",
        issue_line="1201 AM CST TUE JAN 2 2024",
    )
    raw_later = _raw(
        wmo="020605", cccc="KOUN", pil="CLIOKC",
        heading="JANUARY 1 2024", high="70", low="50",
        issue_line="1205 AM CST TUE JAN 2 2024",
    )
    product_id = "202401020600-KOUN-CDUS44-CLIOKC"

    def physical(raw: bytes, ordinal: int, offset: int) -> CliProductInput:
        raw_sha = hashlib.sha256(raw).hexdigest()
        physical_id = hashlib.sha256(json.dumps({
            "zip_ordinal": ordinal,
            "header_offset": offset,
            "entry_name": "CLIOKC_202401020600.txt",
            "raw_sha256": raw_sha,
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return CliProductInput(
            product_id=product_id, entered_at="2024-01-02T06:00:00Z",
            pil="CLIOKC", cccc="KOUN", raw_bytes=raw,
            archive_count=1, source_url="https://example.test/query",
            expected_raw_sha256=raw_sha, expected_byte_count=len(raw),
            physical_entry_id=physical_id, zip_ordinal=ordinal,
            header_offset=offset, entry_name="CLIOKC_202401020600.txt",
            zip_crc32=ordinal + 1, compressed_byte_count=len(raw),
        )

    earlier = physical(raw_earlier, 10, 500)
    later = physical(raw_later, 11, 900)
    parsed = parse_cli_products((later, earlier))
    assert [item.available_at for item in parsed] == [
        datetime(2024, 1, 2, 6, 1, tzinfo=UTC),
        datetime(2024, 1, 2, 6, 5, tzinfo=UTC),
    ]
    result = select_final_cli_label(
        identity_for("oklahoma-city", date(2024, 1, 1)), (later, earlier)
    )
    assert result.status == "selected"
    assert result.available_at == datetime(2024, 1, 2, 6, 5, tzinfo=UTC)
    assert len(result.candidate_audit) == 2
    assert {item.physical_entry_id for item in result.candidate_audit} == {
        earlier.physical_entry_id, later.physical_entry_id,
    }

    changed = physical(_raw(
        wmo="020605", cccc="KOUN", pil="CLIOKC",
        heading="JANUARY 1 2024", high="71", low="50",
        issue_line="1205 AM CST TUE JAN 2 2024",
    ), 12, 1300)
    conflicted = select_final_cli_label(
        identity_for("oklahoma-city", date(2024, 1, 1)), (earlier, changed)
    )
    assert conflicted.status == "quarantined_revision_conflict"
    assert conflicted.high.status == "revision_conflict"


def test_identical_physical_repeat_is_audited_but_non_governing():
    raw = _raw(
        wmo="020601", cccc="KOUN", pil="CLIOKC",
        heading="JANUARY 1 2024", high="70", low="50",
    )
    raw_sha = hashlib.sha256(raw).hexdigest()

    def physical(ordinal: int, offset: int) -> CliProductInput:
        physical_id = hashlib.sha256(json.dumps({
            "zip_ordinal": ordinal, "header_offset": offset,
            "entry_name": "CLIOKC_202401020600.txt", "raw_sha256": raw_sha,
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return CliProductInput(
            product_id="202401020600-KOUN-CDUS44-CLIOKC",
            entered_at="2024-01-02T06:00:00Z", pil="CLIOKC", cccc="KOUN",
            raw_bytes=raw, archive_count=1, source_url="https://example.test/query",
            expected_raw_sha256=raw_sha, expected_byte_count=len(raw),
            physical_entry_id=physical_id, zip_ordinal=ordinal,
            header_offset=offset, entry_name="CLIOKC_202401020600.txt",
            zip_crc32=ordinal + 1, compressed_byte_count=len(raw),
        )

    result = select_final_cli_label(
        identity_for("oklahoma-city", date(2024, 1, 1)),
        (physical(1, 100), physical(2, 500)),
    )
    assert result.status == "selected"
    assert len(result.candidate_audit) == 2
    duplicates = [
        item for item in result.candidate_audit
        if item.disposition == "duplicate_non_governing"
    ]
    assert len(duplicates) == 1
    assert "authenticated_identical_physical_duplicate_non_governing" in (
        duplicates[0].reasons
    )


def test_parser_requires_exact_raw_identity_heading_yesterday_and_final_form():
    target = date(2024, 1, 1)
    identity = identity_for("oklahoma-city", target)
    wrong_center = _product(
        "202401020601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020601", cccc="KXXX", pil="CLIOKC",
            heading="JANUARY 1 2024",
        ),
    )
    wrong_pil = _product(
        "202401020602-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020602", cccc="KOUN", pil="CLITST",
            heading="JANUARY 1 2024",
        ),
    )
    wrong_date = _product(
        "202401020603-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020603", cccc="KOUN", pil="CLIOKC",
            heading="DECEMBER 31 2023",
        ),
    )
    today = _product(
        "202401020604-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020604", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", period="TODAY", preliminary=True,
        ),
    )
    parsed = parse_cli_products((wrong_center, wrong_pil, wrong_date, today))
    assert "wmo_cccc_mismatch" in parsed[0].rejection_reasons
    assert "awips_id_mismatch" in parsed[1].rejection_reasons
    assert parsed[2].heading_date == date(2023, 12, 31)
    assert {"temperature_period_today", "valid_as_of_preliminary"} <= set(
        parsed[3].rejection_reasons
    )
    result = select_final_cli_label(
        identity, (wrong_center, wrong_pil, wrong_date, today)
    )
    assert result.status == "quarantined_absent"


def test_missing_lane_does_not_discard_numeric_lane_and_hashes_are_returned():
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    raw = _raw(
        wmo="020601", cccc="KOUN", pil="CLIOKC",
        heading="JANUARY 1 2024", high="72R", low="MM",
    )
    product = _product("202401020600-KOUN-CDUS44-CLIOKC", raw)

    result = select_final_cli_label(identity, (product,))

    assert result.status == "partial"
    assert (result.high.status, result.high_f) == ("numeric", 72)
    assert (result.low.status, result.low_f) == ("missing", None)
    assert result.available_at == datetime(2024, 1, 2, 6, 34, tzinfo=UTC)
    assert result.selected_raw_sha256 == (hashlib.sha256(raw).hexdigest(),)
    assert result.selected_segment_sha256 == (hashlib.sha256(raw).hexdigest(),)
    assert result.as_dict()["available_at"] == "2024-01-02T06:34:00Z"


def test_same_available_time_conflict_is_per_lane_and_quarantined():
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    one = _product(
        "202401020601-KOUN-CDUS44-CLIOKC-RRA",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50", correction="RRA",
        ),
    )
    two = _product(
        "202401020601-KOUN-CDUS44-CLIOKC-RRB",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="71", low="50", correction="RRB",
        ),
    )

    result = select_final_cli_label(identity, (one, two))

    assert result.status == "quarantined_conflict"
    assert result.high.status == "conflict"
    assert result.high.observed_numeric_values == (70, 71)
    assert (result.low.status, result.low_f) == ("numeric", 50)


def test_etx_segments_get_distinct_rollover_availability_but_today_stays_rejected():
    path = (
        AUDIT_ROOT / "raw/products/201904162210-KOUN-CDUS44-CLIOKC.txt"
    )
    raw = path.read_bytes()
    product = _product(
        "201904162210-KOUN-CDUS44-CLIOKC", raw, count=2
    )

    segments = parse_cli_products((product,))

    assert [item.wmo_issued_at for item in segments] == [
        datetime(2019, 4, 16, 22, 11, tzinfo=UTC),
        datetime(2019, 4, 17, 6, 37, tzinfo=UTC),
    ]
    assert [item.available_at for item in segments] == [
        datetime(2019, 4, 16, 22, 11, tzinfo=UTC),
        datetime(2019, 4, 17, 6, 37, tzinfo=UTC),
    ]
    assert all("temperature_period_today" in item.rejection_reasons for item in segments)
    assert select_final_cli_label(
        identity_for("oklahoma-city", date(2019, 4, 16)), (product,)
    ).status == "quarantined_absent"

    with pytest.raises(CliProductValidationError, match="archive count mismatch"):
        parse_cli_products((_product(product.product_id, raw, count=1),))


def test_value_changing_sfo_revision_chain_is_not_silently_finalized():
    path = AUDIT_ROOT / "raw/products/201901110834-KMTR-CDUS46-CLISFO.txt"
    product = _product(
        "201901110834-KMTR-CDUS46-CLISFO", path.read_bytes(), count=2
    )

    result = select_final_cli_label(
        identity_for("san-francisco", date(2019, 1, 10)), (product,)
    )

    assert result.available_at == datetime(2019, 1, 11, 12, 47, tzinfo=UTC)
    assert [item.available_at for item in result.revision_timeline] == [
        datetime(2019, 1, 11, 8, 34, tzinfo=UTC),
        datetime(2019, 1, 11, 12, 47, tzinfo=UTC),
    ]
    assert result.status == "quarantined_revision_conflict"
    assert result.high.status == "revision_conflict"
    assert result.high.observed_numeric_values == (61, 66)
    assert (result.low.status, result.low_f) == ("numeric", 50)


def test_stable_revision_chain_selects_latest_segment_and_crosses_year_boundary():
    identity = identity_for("oklahoma-city", date(2023, 12, 31))
    raw = b"\x03".join((
        _raw(
            wmo="010601", cccc="KOUN", pil="CLIOKC",
            heading="DECEMBER 31 2023", high="70", low="-2",
            issue_line="1201 AM CST MON JAN 1 2024",
        ),
        _raw(
            wmo="010900", cccc="KOUN", pil="CLIOKC",
            heading="DECEMBER 31 2023", high="70", low="-2",
            issue_line="300 AM CST MON JAN 1 2024",
        ),
    ))
    product = _product("202401010600-KOUN-CDUS44-CLIOKC", raw, count=2)

    result = select_final_cli_label(identity, (product,))

    assert result.status == "selected"
    assert (result.high_f, result.low_f) == (70, -2)
    assert result.available_at == datetime(2024, 1, 1, 9, 0, tzinfo=UTC)
    assert result.selected_segments[0].segment_index == 1
    assert len(result.revision_timeline) == 2


def test_terminal_missing_withdraws_earlier_numeric_lane():
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    first = _product(
        "202401020601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50",
            issue_line="1201 AM CST TUE JAN 2 2024",
        ),
    )
    terminal = _product(
        "202401020900-KOUN-CDUS44-CLIOKC-RRA",
        _raw(
            wmo="020900", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="MM", low="50", correction="RRA",
            issue_line="300 AM CST TUE JAN 2 2024",
        ),
    )

    result = select_final_cli_label(identity, (first, terminal))

    assert result.status == "partial"
    assert (result.high.status, result.high_f) == ("missing", None)
    assert result.high.available_at == datetime(2024, 1, 2, 9, tzinfo=UTC)
    assert (result.low.status, result.low_f) == ("numeric", 50)


def test_terminal_malformed_exact_target_correction_quarantines_instead_of_resurrection():
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    first = _product(
        "202401020601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50",
            issue_line="1201 AM CST TUE JAN 2 2024",
        ),
    )
    malformed = _product(
        "202401020900-KOUN-CDUS44-CLIOKC-RRA",
        _raw(
            wmo="020900", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="40", low="50", correction="RRA",
            issue_line="300 AM CST TUE JAN 2 2024",
        ),
    )

    result = select_final_cli_label(identity, (first, malformed))

    assert result.status == "quarantined_conflict"
    assert (result.high.status, result.low.status) == ("conflict", "conflict")
    terminal_audit = [
        item for item in result.candidate_audit if item.product_id == malformed.product_id
    ]
    assert len(terminal_audit) == 1
    assert terminal_audit[0].disposition == "rejected"
    assert "temperature_high_below_low" in terminal_audit[0].reasons
    payload = result.as_dict()
    assert payload["candidate_audit"][-1]["segment_sha256"] == hashlib.sha256(
        malformed.raw_bytes
    ).hexdigest()
    assert payload["policy_sha256"] == result.policy_sha256
    assert payload["query_window_sha256"] == result.query_window_sha256


@pytest.mark.parametrize(
    ("heading", "site", "reason"),
    [
        ("JANUARX 1 2024", "OKLAHOMA CITY", "missing_or_invalid_heading_date"),
        ("JANUARY 1 2024", "TULSA", "identity_heading_site_mismatch"),
    ],
)
def test_terminal_unassignable_or_wrong_site_correction_cannot_resurrect_prior_value(
    heading, site, reason,
):
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    first = _product(
        "202401020601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50",
            issue_line="1201 AM CST TUE JAN 2 2024",
        ),
    )
    malformed = _product(
        "202401020900-KOUN-CDUS44-CLIOKC-RRA",
        _raw(
            wmo="020900", cccc="KOUN", pil="CLIOKC",
            heading=heading, site=site, high="70", low="50", correction="RRA",
            issue_line="300 AM CST TUE JAN 2 2024",
        ),
    )

    result = select_final_cli_label(identity, (first, malformed))

    assert result.status == "quarantined_conflict"
    assert result.available_at == datetime(2024, 1, 2, 9, tzinfo=UTC)
    assert len(result.candidate_audit) == 2
    terminal = result.candidate_audit[-1]
    assert terminal.product_id == malformed.product_id
    assert terminal.disposition == "rejected"
    assert reason in terminal.reasons


def test_unassignable_revision_is_bound_to_one_inferred_target_not_adjacent_days():
    jan1 = identity_for("oklahoma-city", date(2024, 1, 1))
    jan2 = identity_for("oklahoma-city", date(2024, 1, 2))
    first = _product(
        "202401020601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50",
            issue_line="1201 AM CST TUE JAN 2 2024",
        ),
    )
    second_day = _product(
        "202401030601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="030601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 2 2024", high="71", low="51",
            issue_line="1201 AM CST WED JAN 3 2024",
        ),
    )
    malformed = _product(
        "202401040900-KOUN-CDUS44-CLIOKC-RRA",
        _raw(
            wmo="040900", cccc="KOUN", pil="CLIOKC",
            heading="JANUARX 1 2024", high="70", low="50", correction="RRA",
            issue_line="300 AM CST TUE JAN 2 2024",
        ),
    )

    result = select_final_cli_labels((jan1, jan2), (first, second_day, malformed))

    assert result[jan1.key].status == "quarantined_conflict"
    assert result[jan2.key].status == "selected"
    assert result[jan2.key].high_f == 71
    assert malformed.product_id not in {
        item.product_id for item in result[jan2.key].candidate_audit
    }


def test_revision_after_contract_cutoff_is_audited_but_non_governing():
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    first = _product(
        "202401020601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50",
            issue_line="1201 AM CST TUE JAN 2 2024",
        ),
    )
    late = _product(
        "202401100900-KOUN-CDUS44-CLIOKC-RRA",
        _raw(
            wmo="100900", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="71", low="50", correction="RRA",
            issue_line="300 AM CST WED JAN 10 2024",
        ),
    )

    result = select_final_cli_label(identity, (first, late))

    assert result.available_at == datetime(2024, 1, 2, 6, 1, tzinfo=UTC)
    assert result.status == "selected"
    assert result.high.status == "numeric"
    assert result.high.value_f == 70
    assert "after_contract_revision_cutoff_non_governing" in (
        result.candidate_audit[-1].reasons
    )


def test_revision_at_contract_cutoff_still_governs():
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    first = _product(
        "202401020601-KOUN-CDUS44-CLIOKC",
        _raw(
            wmo="020601", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50",
            issue_line="1201 AM CST TUE JAN 2 2024",
        ),
    )
    boundary = _product(
        "202401081500-KOUN-CDUS44-CLIOKC-RRA",
        _raw(
            wmo="081500", cccc="KOUN", pil="CLIOKC",
            heading="JANUARY 1 2024", high="70", low="50", correction="RRA",
            issue_line="900 AM CST MON JAN 8 2024",
        ),
    )

    result = select_final_cli_label(identity, (first, boundary))

    assert result.status == "selected"
    assert result.high.status == "numeric"
    assert result.available_at == datetime(2024, 1, 8, 15, tzinfo=UTC)


def test_absent_selection_authenticates_rejected_candidate_and_strict_boundary():
    identity = identity_for("oklahoma-city", date(2024, 1, 1))
    raw = _raw(
        wmo="020601", cccc="KOUN", pil="CLIOKC",
        heading="JANUARY 1 2024", period="TODAY", preliminary=True,
    )
    product = _product("202401020600-KOUN-CDUS44-CLIOKC", raw)
    result = select_final_cli_label(identity, (product,))
    assert result.status == "quarantined_absent"
    assert len(result.candidate_audit) == 1
    assert set(result.candidate_audit[0].reasons) >= {
        "temperature_period_today", "valid_as_of_preliminary"
    }

    metadata = {
        "product_id": product.product_id,
        "entered": "2024-01-02T06:00:00Z",
        "pil": "CLIOKC",
        "cccc": "KOUN",
    }
    from kalshiwx.final_cli_labels import product_from_afos_strict
    with pytest.raises(CliProductValidationError, match="requires count"):
        product_from_afos_strict(
            metadata, raw, source_url="https://example.test/raw",
            expected_raw_sha256=hashlib.sha256(raw).hexdigest(),
            expected_byte_count=len(raw),
        )
    with pytest.raises(CliProductValidationError, match="physical ZIP provenance"):
        product_from_afos_strict(
            {**metadata, "count": 1}, raw,
            source_url="https://example.test/raw",
            expected_raw_sha256=hashlib.sha256(raw).hexdigest(),
            expected_byte_count=len(raw),
        )


def test_frozen_flagged_fixture_replays_17_selected_5_absent_1_missing():
    audit = json.loads((AUDIT_ROOT / "audit.json").read_text())
    identities = []
    products_by_id: dict[str, CliProductInput] = {}
    expected_selected = {}
    for record in audit["records"]:
        target = date.fromisoformat(record["target_date"])
        identity = identity_for(record["location"], target)
        assert (identity.station_id, identity.pil) == (
            record["source_station_id"], record["pil"]
        )
        identities.append(identity)
        first = record.get("first_qualifying")
        if first:
            expected_selected[identity.key] = (
                first["high_f"], first["low_f"], tuple(first["product_ids"])
            )
        for candidate in record["exact_target_candidates"]:
            product_id = candidate["product_id"]
            if product_id in products_by_id:
                continue
            parts = product_id.split("-")
            raw_path = ROOT / candidate["raw_path"]
            products_by_id[product_id] = CliProductInput(
                product_id=product_id,
                entered_at=candidate["entered_at"],
                pil=parts[3],
                cccc=parts[1],
                raw_bytes=raw_path.read_bytes(),
                archive_count=candidate["archive_count"],
                source_url=candidate["product_url"],
                expected_raw_sha256=candidate["raw_file_sha256"],
                expected_byte_count=candidate["raw_file_byte_count"],
            )

    result = select_final_cli_labels(identities, tuple(products_by_id.values()))

    counts = Counter(item.status for item in result.values())
    assert counts == {
        "selected": 17,
        "quarantined_absent": 5,
        "quarantined_missing": 1,
    }
    for key, (high, low, product_ids) in expected_selected.items():
        assert (result[key].high_f, result[key].low_f) == (high, low)
        assert set(result[key].selected_product_ids) <= {
            candidate["product_id"]
            for record in audit["records"] if (record["location"], date.fromisoformat(record["target_date"])) == key
            for candidate in record["exact_target_candidates"]
        }
