from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


CYLINDER_BANDS_COLUMNS = [
    "timestamp",
    "cylinder_number",
    "customer",
    "job_number",
    "grain_screened",
    "ink_color",
    "proof_on_ctd_ink",
    "blade_mfg",
    "cylinder_division",
    "paper_type",
    "ink_type",
    "direct_steam",
    "solvent_type",
    "type_on_cylinder",
    "press_type",
    "press",
    "unit_number",
    "cylinder_size",
    "paper_mill_location",
    "plating_tank",
    "proof_cut",
    "viscosity",
    "caliper",
    "ink_temperature",
    "humidity",
    "roughness",
    "blade_pressure",
    "varnish_pct",
    "press_speed",
    "ink_pct",
    "solvent_pct",
    "esa_voltage",
    "esa_amperage",
    "wax",
    "hardener",
    "roller_durometer",
    "current_density",
    "anode_space_ratio",
    "chrome_content",
    "band_type",
]

HEART_DISEASE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]


def locate_downloads(task_id: str, source_roots: Iterable[Path]) -> Path:
    payload_suffixes = {".arff", ".csv", ".data", ".xls", ".xlsx", ".zip"}

    def contains_payload(directory: Path) -> bool:
        return directory.is_dir() and any(
            path.is_file() and path.suffix.lower() in payload_suffixes
            for path in directory.iterdir()
        )

    checked: list[str] = []
    for source_root in source_roots:
        task_root = source_root / task_id
        candidates = (task_root / "downloads", task_root)
        for candidate in candidates:
            checked.append(str(candidate))
            if contains_payload(candidate):
                return candidate
    raise FileNotFoundError(
        f"{task_id} source directory not found; checked: {checked}"
    )


def _zip_member_bytes(downloads: Path, zip_name: str, member_name: str) -> bytes:
    archive_path = downloads / zip_name
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing source archive: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        return archive.read(member_name)


def _read_zip_csv(
    downloads: Path,
    zip_name: str,
    member_name: str,
    **kwargs: Any,
) -> pd.DataFrame:
    payload = _zip_member_bytes(downloads, zip_name, member_name)
    return pd.read_csv(io.BytesIO(payload), **kwargs)


def _read_nested_zip_csv(
    downloads: Path,
    outer_zip_name: str,
    inner_zip_name: str,
    member_name: str,
    **kwargs: Any,
) -> pd.DataFrame:
    inner_payload = _zip_member_bytes(downloads, outer_zip_name, inner_zip_name)
    with zipfile.ZipFile(io.BytesIO(inner_payload)) as inner_archive:
        payload = inner_archive.read(member_name)
    return pd.read_csv(io.BytesIO(payload), **kwargs)


def _read_arff_bytes(payload: bytes) -> pd.DataFrame:
    attributes: list[str] = []
    rows: list[list[str | None]] = []
    in_data = False
    for raw_line in payload.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        lower = line.lower()
        if lower.startswith("@attribute"):
            remainder = line[len("@attribute") :].strip()
            if remainder.startswith("'"):
                end = remainder.find("'", 1)
                name = remainder[1:end]
            elif remainder.startswith('"'):
                end = remainder.find('"', 1)
                name = remainder[1:end]
            else:
                name = remainder.split(None, 1)[0]
            attributes.append(name)
        elif lower.startswith("@data"):
            in_data = True
        elif in_data:
            parsed = next(csv.reader([line]))
            rows.append([None if value == "?" else value for value in parsed])
    if not attributes or not rows:
        raise ValueError("ARFF payload has no parsed attributes or rows")
    return pd.DataFrame(rows, columns=attributes)


def _parse_cylinder_bands(downloads: Path) -> pd.DataFrame:
    payload = _zip_member_bytes(downloads, "uci_32_cylinder_bands.zip", "bands.data")
    raw_rows = list(csv.reader(payload.decode("latin1").splitlines()))
    fixed_rows: list[list[str]] = []
    index = 0
    while index < len(raw_rows):
        row = raw_rows[index]
        if not row:
            index += 1
            continue
        if len(row) == len(CYLINDER_BANDS_COLUMNS):
            fixed_rows.append(row)
            index += 1
            continue
        if (
            index + 1 < len(raw_rows)
            and row[-1:] == [""]
            and len(row[:-1]) + len(raw_rows[index + 1]) == len(CYLINDER_BANDS_COLUMNS)
        ):
            fixed_rows.append(row[:-1] + raw_rows[index + 1])
            index += 2
            continue
        raise ValueError(f"Malformed Cylinder Bands source row {index + 1}")
    return pd.DataFrame(fixed_rows, columns=CYLINDER_BANDS_COLUMNS)


def _coerce_missing_and_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.replace({"?": pd.NA, "na": pd.NA, "NA": pd.NA})
    for column in result.columns:
        if column == "row_id":
            continue
        try:
            result[column] = pd.to_numeric(result[column])
        except (TypeError, ValueError):
            pass
    return result


def _finalize(task: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    task_id = str(task["task_id"])
    target = str(task["target"])
    if target not in frame.columns:
        raise ValueError(f"{task_id} parsed frame missing target column {target!r}")
    result = frame.copy()
    result.insert(
        0,
        "row_id",
        [f"{task_id}::row_{index:07d}" for index in range(len(result))],
    )
    expected_rows = int(task["n"])
    if len(result) != expected_rows:
        raise ValueError(f"{task_id} parsed rows {len(result)} != {expected_rows}")
    return _coerce_missing_and_numeric(result)


def parse_task_frame(
    task: dict[str, Any],
    source_roots: Iterable[Path],
) -> pd.DataFrame:
    """Parse one benchmark task from its original downloaded source file(s)."""
    task_id = str(task["task_id"])
    target = str(task["target"])
    positive_class = str(task["positive_class"])
    downloads = locate_downloads(task_id, source_roots)

    if task_id == "M01-T1":
        data = _read_zip_csv(
            downloads,
            "uci_179_secom.zip",
            "secom.data",
            sep=r"\s+",
            header=None,
        )
        data.columns = [f"sensor_{index:03d}" for index in range(data.shape[1])]
        labels = _read_zip_csv(
            downloads,
            "uci_179_secom.zip",
            "secom_labels.data",
            sep=r"\s+",
            header=None,
            names=[target, "Time"],
        )
        parsed_time = pd.to_datetime(
            labels["Time"], dayfirst=True, errors="coerce"
        )
        frame = pd.concat(
            [data, labels, parsed_time.rename("parsed Time")],
            axis=1,
        )
    elif task_id == "M02-T1":
        train = _read_zip_csv(
            downloads,
            "uci_421_aps_failure_at_scania_trucks.zip",
            "aps_failure_training_set.csv",
            skiprows=20,
            na_values=["na"],
        )
        evaluation = _read_zip_csv(
            downloads,
            "uci_421_aps_failure_at_scania_trucks.zip",
            "aps_failure_test_set.csv",
            skiprows=20,
            na_values=["na"],
        )
        train = pd.concat(
            [
                train,
                pd.Series(
                    "train",
                    index=train.index,
                    name="official_partition",
                    dtype="str",
                ),
            ],
            axis=1,
        )
        evaluation = pd.concat(
            [
                evaluation,
                pd.Series(
                    "evaluation",
                    index=evaluation.index,
                    name="official_partition",
                    dtype="str",
                ),
            ],
            axis=1,
        )
        frame = pd.concat([train, evaluation], ignore_index=True)
        frame[target] = frame[target].map(
            {"pos": positive_class, "neg": "negative"}
        )
    elif task_id == "M03-T1":
        frame = _parse_cylinder_bands(downloads)
    elif task_id.startswith("M04-T"):
        arff_path = next(downloads.glob("openml_*.arff"))
        frame = _read_arff_bytes(arff_path.read_bytes())
        frame[target] = (
            frame[target]
            .map({"1": positive_class, "0": "uncontaminated(0)"})
            .fillna(frame[target])
        )
    elif task_id == "M05-T1":
        raw = _read_zip_csv(
            downloads,
            "Resistance Spot Welding Insights A Dataset Integrating Process Parameters, Infrared, and Surface Imaging.zip",
            "Resistance Spot Welding Insights A Dataset Integrating Process Parameters, Infrared, and Surface Imaging/Data_RSW.csv",
            encoding="utf-8-sig",
        )
        first = raw.groupby("Sample ID", sort=True).first().reset_index()
        readings = (
            raw.groupby("Sample ID", sort=True)
            .size()
            .rename("n_readings")
            .reset_index()
        )
        frame = first.merge(readings, on="Sample ID", how="inner", validate="1:1")
    elif task_id == "M06-T1":
        frame = _read_zip_csv(
            downloads,
            "train_numeric.csv.zip",
            "train_numeric.csv",
        )
    elif task_id == "M07-T1":
        frame = _read_zip_csv(
            downloads,
            "uci_186_wine_quality.zip",
            "winequality-red.csv",
            sep=";",
        )
        frame[target] = (pd.to_numeric(frame["quality"], errors="coerce") >= 7).astype(int)
    elif task_id == "M07-T2":
        frame = _read_zip_csv(
            downloads,
            "uci_186_wine_quality.zip",
            "winequality-white.csv",
            sep=";",
        )
        frame[target] = (pd.to_numeric(frame["quality"], errors="coerce") >= 7).astype(int)
    elif task_id.startswith("M08-T"):
        payload = _zip_member_bytes(
            downloads,
            "uci_963_ur3_cobotops.zip",
            "dataset_02052023.xlsx",
        )
        frame = pd.read_excel(io.BytesIO(payload), sheet_name="data", engine="openpyxl")
        if task_id == "M08-T1":
            frame = frame[frame[target].notna()].reset_index(drop=True)
    elif task_id == "M09-T1":
        columns = (
            _zip_member_bytes(
                downloads,
                "uci_198_steel_plates_faults.zip",
                "Faults27x7_var",
            )
            .decode("utf-8")
            .splitlines()
        )
        frame = _read_zip_csv(
            downloads,
            "uci_198_steel_plates_faults.zip",
            "Faults.NNA",
            sep="\t",
            header=None,
            names=columns,
        )
    elif task_id == "M10-T1":
        payload = _zip_member_bytes(
            downloads,
            "uci_266_seismic_bumps.zip",
            "seismic-bumps.arff",
        )
        frame = _read_arff_bytes(payload)
    elif task_id == "A01-T1":
        frame = _read_zip_csv(
            downloads,
            "uci_161_mammographic_mass.zip",
            "mammographic_masses.data",
            header=None,
            names=["BI-RADS", "Age", "Shape", "Margin", "Density", "severity"],
            na_values=["?"],
        )
    elif task_id == "A02-T1":
        frame = _read_zip_csv(
            downloads,
            "uci_383_cervical_cancer_risk_factors.zip",
            "risk_factors_cervical_cancer.csv",
            na_values=["?"],
        )
    elif task_id == "A03-T1":
        frame = _read_zip_csv(
            downloads,
            "uci_45_heart_disease.zip",
            "processed.cleveland.data",
            header=None,
            names=HEART_DISEASE_COLUMNS,
            na_values=["?"],
        )
        frame[target] = (pd.to_numeric(frame["num"], errors="coerce") > 0).astype(int)
    elif task_id == "A04-T1":
        frame = _read_zip_csv(
            downloads,
            "uci_522_south_german_credit.zip",
            "SouthGermanCredit.asc",
            sep=r"\s+",
        )
    elif task_id == "A05-T1":
        frame = _read_nested_zip_csv(
            downloads,
            "uci_222_bank_marketing.zip",
            "bank.zip",
            "bank-full.csv",
            sep=";",
        )
    elif task_id == "A06-T1":
        payload = _zip_member_bytes(
            downloads,
            "uci_350_default_of_credit_card_clients.zip",
            "default of credit card clients.xls",
        )
        frame = pd.read_excel(io.BytesIO(payload), header=1, engine="xlrd")
    else:
        raise ValueError(f"{task_id} has no raw parser")

    return _finalize(task, frame)
