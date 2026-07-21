from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from datetime import date
from pathlib import Path

import pandas as pd

from config import DEFAULT_HEADERS, MISSING_TOKENS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
REPORTS_DIR = PROJECT_ROOT / "reports"


def normalize_header(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.strip())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return text or "columna"


def unique_headers(headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for header in headers:
        base = normalize_header(header)
        count = seen.get(base, 0)
        seen[base] = count + 1
        result.append(base if count == 0 else f"{base}_{count + 1}")
    return result


def parse_headers_text(text: str) -> list[str]:
    raw_lines = text.splitlines()
    headers = []
    for line in raw_lines:
        clean = line.strip()
        if not clean or set(clean) <= {"-"}:
            continue
        if clean.lower().startswith("columnas del archivo"):
            continue
        if "--" in clean:
            clean = clean.split("--", 1)[0].strip()
        headers.append(clean)
    return unique_headers(headers)


def load_headers(path: Path | None) -> list[str]:
    if path is None:
        return DEFAULT_HEADERS

    return parse_headers_text(path.read_text(encoding="utf-8-sig", errors="replace"))


def read_pipe_txt(input_path: Path, headers: list[str]) -> pd.DataFrame:
    rows = []
    bad_width_rows = []
    expected = len(headers)

    with input_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter="|")
        for line_number, row in enumerate(reader, start=1):
            if row and row[-1] == "":
                row = row[:-1]
            if not row:
                continue
            if len(row) != expected:
                bad_width_rows.append((line_number, len(row)))
                continue
            rows.append(row)

    if bad_width_rows:
        preview = ", ".join(f"linea {line}: {width} campos" for line, width in bad_width_rows[:10])
        raise ValueError(
            f"Hay filas con cantidad de columnas distinta a {expected}. Ejemplos: {preview}"
        )

    return pd.DataFrame(rows, columns=headers)


def clean_dataframe(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict[str, object]]:
    before = len(df)
    df = df.map(lambda value: value.strip() if isinstance(value, str) else value)
    df = df.replace(list(MISSING_TOKENS), pd.NA)
    rows_with_null = df.isna().any(axis=1)
    nulls_by_column = df.isna().sum().sort_values(ascending=False)
    clean = df.loc[~rows_with_null].copy()
    duplicate_rows = clean.duplicated(keep="first")
    duplicates_removed = int(duplicate_rows.sum())
    clean = clean.loc[~duplicate_rows].reset_index(drop=True)

    for column in clean.columns:
        if column == target or column == "fecha_nacimiento":
            continue
        numeric = pd.to_numeric(clean[column], errors="coerce")
        if numeric.notna().all():
            clean[column] = numeric

    if "fecha_nacimiento" in clean.columns:
        dates = pd.to_datetime(clean["fecha_nacimiento"], format="%d/%m/%Y", errors="coerce")
        if dates.notna().all():
            clean["fecha_nacimiento"] = dates.dt.strftime("%d/%m/%Y")

    if target not in clean.columns:
        raise ValueError(f"No existe la columna objetivo '{target}'. Columnas: {', '.join(clean.columns)}")

    report = {
        "filas_originales": before,
        "filas_limpias": len(clean),
        "filas_eliminadas_por_nulos": int(rows_with_null.sum()),
        "filas_eliminadas_por_duplicados": duplicates_removed,
        "columnas": len(clean.columns),
        "nulos_por_columna": nulls_by_column,
        "distribucion_objetivo": clean[target].value_counts(dropna=False),
    }
    return clean, report


def arff_quote(value: object) -> str:
    text = str(value)
    escaped = text.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def prepare_weka_dataframe(df: pd.DataFrame, target: str, transform_birth_date: bool = True) -> pd.DataFrame:
    weka_df = df.copy()
    if transform_birth_date and "fecha_nacimiento" in weka_df.columns:
        dates = pd.to_datetime(weka_df["fecha_nacimiento"], format="%d/%m/%Y", errors="coerce")
        if dates.notna().all():
            today = pd.Timestamp(date.today())
            ages = ((today - dates).dt.days / 365.25).round(2)
            insert_at = list(weka_df.columns).index("fecha_nacimiento")
            weka_df = weka_df.drop(columns=["fecha_nacimiento"])
            weka_df.insert(insert_at, "edad_aprox", ages)

    columns = [col for col in weka_df.columns if col != target] + [target]
    return weka_df[columns]


def write_arff(
    df: pd.DataFrame,
    output_path: Path,
    relation: str,
    target: str,
    transform_birth_date: bool = True,
) -> None:
    df = prepare_weka_dataframe(df, target, transform_birth_date)

    lines = [f"@relation {normalize_header(relation)}", ""]
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            lines.append(f"@attribute {column} numeric")
        else:
            values = sorted(series.astype(str).unique())
            values_text = ",".join(arff_quote(value) for value in values)
            lines.append(f"@attribute {column} {{{values_text}}}")

    lines.append("")
    lines.append("@data")
    for _, row in df.iterrows():
        values = []
        for column in df.columns:
            value = row[column]
            if pd.isna(value):
                values.append("?")
            elif pd.api.types.is_numeric_dtype(df[column]):
                values.append(str(value))
            else:
                values.append(arff_quote(value))
        lines.append(",".join(values))

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_reports(report: dict[str, object], target: str) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    nulos = report["nulos_por_columna"]
    distribucion = report["distribucion_objetivo"]

    lines = [
        "REPORTE DE LIMPIEZA",
        "===================",
        f"Filas originales: {report['filas_originales']}",
        f"Filas limpias: {report['filas_limpias']}",
        f"Filas eliminadas por nulos/vacios: {report['filas_eliminadas_por_nulos']}",
        f"Filas eliminadas por duplicados: {report['filas_eliminadas_por_duplicados']}",
        f"Columnas: {report['columnas']}",
        f"Columna objetivo: {target}",
        "",
        "Nulos por columna:",
    ]
    lines.extend(f"- {column}: {int(count)}" for column, count in nulos.items())
    lines.append("")
    lines.append("Distribucion de la variable objetivo despues de limpiar:")
    lines.extend(f"- {label}: {int(count)}" for label, count in distribucion.items())

    (REPORTS_DIR / "reporte_limpieza.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Limpia TXT separado por pipe y exporta CSV, Excel y ARFF.")
    parser.add_argument("--input", required=True, type=Path, help="Ruta del TXT crudo.")
    parser.add_argument("--headers", type=Path, help="TXT opcional con encabezados, uno por linea.")
    parser.add_argument("--target", default="variable_objetivo", help="Columna objetivo/clase.")
    parser.add_argument("--relation", default="estudiantes", help="Nombre de relacion para ARFF.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    headers = load_headers(args.headers)
    df = read_pipe_txt(args.input, headers)
    clean, report = clean_dataframe(df, normalize_header(args.target))

    clean.to_csv(OUTPUT_DIR / "datos_limpios.csv", index=False, encoding="utf-8")
    clean.to_excel(OUTPUT_DIR / "datos_limpios.xlsx", index=False, sheet_name="datos_limpios")
    write_arff(clean, OUTPUT_DIR / "datos_limpios.arff", args.relation, normalize_header(args.target))

    pd.DataFrame(
        {
            "columna": clean.columns,
            "tipo_pandas": [str(clean[col].dtype) for col in clean.columns],
            "valores_unicos": [int(clean[col].nunique()) for col in clean.columns],
        }
    ).to_csv(REPORTS_DIR / "reporte_columnas.csv", index=False, encoding="utf-8")
    write_reports(report, normalize_header(args.target))

    print(f"Filas originales: {report['filas_originales']}")
    print(f"Filas limpias: {report['filas_limpias']}")
    print(f"Filas eliminadas por nulos/vacios: {report['filas_eliminadas_por_nulos']}")
    print(f"Filas eliminadas por duplicados: {report['filas_eliminadas_por_duplicados']}")
    print(f"Excel: {OUTPUT_DIR / 'datos_limpios.xlsx'}")
    print(f"ARFF: {OUTPUT_DIR / 'datos_limpios.arff'}")


if __name__ == "__main__":
    main()
