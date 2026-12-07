#!/usr/bin/env python3
"""Lay out the campus dataset (Mendeley Data, DOI 10.17632/dv5htt9gtb.1, CC BY 4.0) where the code reads it.

Usage (from the repository root, standard library only):

    python3 scripts/prepare_campus_data.py <folder with the downloaded Mendeley files> [--datasets datasets]

Reads   circuit_energy_hourly.csv, outdoor_temperature_hourly.csv, academic_calendar_2024_2025.json
Writes  <datasets>/ee-ia-consumo-circuitos/consumo-circuitos.csv
        <datasets>/ee-ia-consumo-circuitos/temperatura-exterior.csv
        <datasets>/ee-ia-consumo-circuitos/calendar-2024-2025.json

Only names change: the column `timestamp_local` (ISO 8601 with "T") becomes `timestamp` / `fecha_hora` with a
space, `temperature_c` and `source` become `temperatura_c` and `fuente` (values `measured_skvp` -> `medida-skvp`,
`era5_fill` -> `era5-relleno`), and the line endings are those of the files the runs read. Every value is copied
as written. The inputs must match the published checksums and the outputs must match the checksums of the
files the declared runs read (also recorded in datasets/campus-measured-hourly-2024-2025/splits.json);
otherwise nothing is written and the script exits with an error.
"""
import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

INPUTS = {  # the SHA256SUMS of the Mendeley deposit, version 1
    "circuit_energy_hourly.csv": "9431b1d88b736d9e45586ea3addc364c12a00a4c82f227690d4ee296af5a27e0",
    "outdoor_temperature_hourly.csv": "49ab5ca3010dc08ecced8c7b95a15b9a59ee5cd687a47e8a53cd93f521bb47bf",
    "academic_calendar_2024_2025.json": "7435413976283d7362c7f98353ea752f33f3f2243cd84dfdb7e9526e77662a7c",
}
OUTPUTS = {  # the files the declared runs read
    "consumo-circuitos.csv": "ba36803358dac81c822fedd1727ef30a435f91f142d1edb01f98bbb8a5e139a4",
    "temperatura-exterior.csv": "5756c0cf6d6f27b76e3bea9dbf2ec13b21819e58a2e3a0842b8593c9f7e31205",
    "calendar-2024-2025.json": "7435413976283d7362c7f98353ea752f33f3f2243cd84dfdb7e9526e77662a7c",
}
SOURCE_VALUES = {"measured_skvp": "medida-skvp", "era5_fill": "era5-relleno"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def rewrite(data, header, line_end, last_column=None):
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
    if rows[0] != header[0]:
        raise SystemExit(f"unexpected header {rows[0]}")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator=line_end)
    writer.writerow(header[1])
    for row in rows[1:]:
        row = [row[0].replace("T", " ", 1), *row[1:]]
        if last_column is not None:
            row[-1] = last_column[row[-1]]
        writer.writerow(row)
    return out.getvalue().encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder holding the downloaded Mendeley files")
    parser.add_argument("--datasets", type=Path, default=Path(__file__).resolve().parents[1] / "datasets")
    args = parser.parse_args(argv)
    raw = {}
    for name, expected in INPUTS.items():
        path = args.source / name
        if not path.is_file():
            raise SystemExit(f"missing {path}: download it from https://doi.org/10.17632/dv5htt9gtb.1")
        raw[name] = path.read_bytes()
        if sha256(raw[name]) != expected:
            raise SystemExit(f"{path} does not match the published checksum {expected}")
    energy = raw["circuit_energy_hourly.csv"]
    energy_header = next(csv.reader(io.StringIO(energy.decode("utf-8"), newline="")))
    written = {
        "consumo-circuitos.csv": rewrite(energy, (energy_header, ["timestamp", *energy_header[1:]]), "\n"),
        "temperatura-exterior.csv": rewrite(
            raw["outdoor_temperature_hourly.csv"],
            (["timestamp_local", "temperature_c", "source"], ["fecha_hora", "temperatura_c", "fuente"]),
            "\r\n", SOURCE_VALUES),
        "calendar-2024-2025.json": raw["academic_calendar_2024_2025.json"],
    }
    for name, data in written.items():
        if sha256(data) != OUTPUTS[name]:
            raise SystemExit(f"{name}: the converted file does not match the checksum of the declared runs")
    target = args.datasets / "ee-ia-consumo-circuitos"
    target.mkdir(parents=True, exist_ok=True)
    for name, data in written.items():
        (target / name).write_bytes(data)
        print(f"wrote {target / name}  sha256 {OUTPUTS[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
