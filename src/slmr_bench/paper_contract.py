"""Machine-readable contract for the paper.

The PDF hash is the root of trust.  Routine verification uses the public
contract rather than attempting to parse tables and figures from the PDF on
every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def verify_paper_contract(
    package_root: str | Path,
    *,
    paper_pdf: str | Path | None = None,
) -> dict[str, Any]:
    package = Path(package_root).resolve()
    contract_root = package / "reference" / "paper_contract"
    manifest = _load(contract_root / "manifest.json")
    assets = _load(contract_root / "assets.json")
    claims = _load(contract_root / "claims.json")
    paper_assets = _load(package / "reference" / "paper_asset_contract.json")

    failures: list[str] = []
    claim_rows = claims.get("claims", [])
    claim_ids = [str(row.get("claim_id", "")) for row in claim_rows]
    if not claim_rows:
        failures.append("claim_inventory_empty")
    if "" in claim_ids:
        failures.append("claim_id_missing")
    if len(claim_ids) != len(set(claim_ids)):
        failures.append("claim_id_duplicate")
    for row in claim_rows:
        for field in (
            "claim_id",
            "category",
            "paper_location",
            "expected_display",
            "verification_source",
        ):
            if row.get(field) in (None, ""):
                failures.append(
                    f"claim_field_missing:{row.get('claim_id', '<unknown>')}:{field}"
                )

    # The paper prints 11 tables and four figures.  The release generates
    # seven result tables and three figures that the paper does not print;
    # they are listed separately.
    tables = assets.get("numbered_tables", [])
    unprinted_tables = assets.get("unprinted_tables", [])
    printed_figures = assets.get("figures", [])
    unprinted_figures = assets.get("unprinted_figures", [])
    figures = [*printed_figures, *unprinted_figures]
    headlines = assets.get("headline_audits", [])
    if len(tables) != 11:
        failures.append(f"numbered_table_count:{len(tables)}")
    if len(unprinted_tables) != 7:
        failures.append(f"unprinted_table_count:{len(unprinted_tables)}")
    if len(printed_figures) != 4:
        failures.append(f"figure_count:{len(printed_figures)}")
    if len(unprinted_figures) != 3:
        failures.append(f"unprinted_figure_count:{len(unprinted_figures)}")
    if len(headlines) != 1:
        failures.append(f"headline_audit_count:{len(headlines)}")
    data_figures = [
        row for row in figures if row.get("asset_class") == "data_driven"
    ]
    conceptual_figures = [
        row for row in figures if row.get("asset_class") == "conceptual"
    ]
    if len(data_figures) != 5:
        failures.append(f"data_figure_count:{len(data_figures)}")
    if len(conceptual_figures) != 2:
        failures.append(f"conceptual_figure_count:{len(conceptual_figures)}")

    expected_table_names = {
        str(row["filename"])
        for row in [*tables, *unprinted_tables, *headlines]
    }
    expected_figure_names = {
        str(row["filename"]) for row in data_figures
    }
    if expected_table_names != set(paper_assets.get("tables", {})):
        failures.append("table_asset_contract_inventory_mismatch")
    if expected_figure_names != set(paper_assets.get("figures", {})):
        failures.append("figure_asset_contract_inventory_mismatch")

    conceptual_checks: dict[str, bool] = {}
    for row in conceptual_figures:
        source = contract_root / str(row["source"])
        expected = str(row["source_sha256"])
        passed = source.is_file() and _sha256(source) == expected
        conceptual_checks[str(row["figure_id"])] = passed
        if not passed:
            failures.append(
                f"conceptual_figure_source_mismatch:{row['figure_id']}"
            )

    result_sets = manifest.get("result_sets", {})
    expected_result_rows = {
        "rq1": 7666,
        "rq2": 5920,
        "rq3": 4080,
        "rq4": 4000,
        "end_to_end": 12001,
    }
    if result_sets != expected_result_rows:
        failures.append("submitted_result_inventory_mismatch")

    pdf_check: dict[str, Any] = {
        "provided": paper_pdf is not None,
        "identity_exact": None,
    }
    if paper_pdf is not None:
        pdf_path = Path(paper_pdf).resolve()
        expected = manifest["paper"]
        actual_hash = _sha256(pdf_path) if pdf_path.is_file() else None
        actual_bytes = pdf_path.stat().st_size if pdf_path.is_file() else None
        identity_exact = (
            actual_hash == expected["sha256"]
            and actual_bytes == int(expected["bytes"])
        )
        pdf_check.update(
            {
                "path": str(pdf_path),
                "sha256": actual_hash,
                "bytes": actual_bytes,
                "identity_exact": identity_exact,
            }
        )
        if not identity_exact:
            failures.append("paper_pdf_identity_mismatch")

    return {
        "status": "PASS" if not failures else "FAIL",
        "schema_version": manifest["schema_version"],
        "contract_version": manifest["contract_version"],
        "paper": manifest["paper"],
        "counts": {
            "numbered_tables": len(tables),
            "unprinted_tables": len(unprinted_tables),
            "printed_figures": len(printed_figures),
            "headline_audits": len(headlines),
            "data_driven_figures": len(data_figures),
            "conceptual_figures": len(conceptual_figures),
            "claims": len(claim_rows),
            "submitted_result_rows": sum(result_sets.values()),
        },
        "conceptual_figure_source_checks": conceptual_checks,
        "paper_pdf_check": pdf_check,
        "failures": failures,
    }

