from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
from pathlib import Path

from config import WEKA_ALGORITHMS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"


def find_weka_jar() -> Path:
    env_jar = os.environ.get("WEKA_JAR")
    candidates = []
    if env_jar:
        candidates.append(Path(env_jar))
    candidates.extend(
        [
            Path(r"C:\Program Files\Weka-3-8-7\weka.jar"),
            Path(r"C:\Program Files\Weka-3-8-6\weka.jar"),
            Path(r"C:\Program Files\Weka-3-8\weka.jar"),
            Path(r"C:\Program Files (x86)\Weka-3-8-7\weka.jar"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No encontre weka.jar. Define la variable de entorno WEKA_JAR con su ruta.")


def find_java() -> str:
    java = shutil.which("java")
    if java:
        return java
    common = Path(r"C:\Program Files\Eclipse Adoptium\jdk-17.0.19.10-hotspot\bin\java.exe")
    if common.exists():
        return str(common)
    raise FileNotFoundError("No encontre Java en PATH.")


def cross_validation_block(text: str) -> str:
    marker = "=== Stratified cross-validation ==="
    if marker in text:
        return text.split(marker, 1)[1]
    return text


def parse_metric(text: str, label: str) -> str:
    block = cross_validation_block(text)
    match = re.search(rf"{re.escape(label)}\s+([0-9.]+)\s+([0-9.]+)\s*%", block)
    if match:
        return match.group(2)
    return ""


def run_algorithm(java: str, weka_jar: Path, arff: Path, algorithm: str, class_index: str, folds: int) -> dict[str, str]:
    classifier = WEKA_ALGORITHMS[algorithm]
    cmd = [
        java,
        "-cp",
        str(weka_jar),
        classifier,
        "-t",
        str(arff),
        "-c",
        class_index,
        "-v",
        "-x",
        str(folds),
    ]
    result = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", capture_output=True)
    output = result.stdout + "\n" + result.stderr
    output_file = REPORTS_DIR / f"weka_{algorithm}.txt"
    output_file.write_text(output, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"Weka fallo con {algorithm}. Revisa {output_file}")

    return {
        "algoritmo": algorithm,
        "clasificador": classifier,
        "validacion": f"{folds}-fold cross-validation",
        "correctamente_clasificadas_pct": parse_metric(output, "Correctly Classified Instances"),
        "incorrectamente_clasificadas_pct": parse_metric(output, "Incorrectly Classified Instances"),
        "archivo_resultado": str(output_file),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta algoritmos de Weka sobre un ARFF.")
    parser.add_argument("--arff", required=True, type=Path, help="Archivo ARFF limpio.")
    parser.add_argument("--algorithms", nargs="+", default=["ZeroR", "J48", "RandomForest"])
    parser.add_argument("--class-index", default="last", help="Indice de clase de Weka. Usa 'last' por defecto.")
    parser.add_argument("--folds", default=10, type=int, help="Folds de validacion cruzada.")
    args = parser.parse_args()

    unknown = [name for name in args.algorithms if name not in WEKA_ALGORITHMS]
    if unknown:
        valid = ", ".join(sorted(WEKA_ALGORITHMS))
        raise ValueError(f"Algoritmos no soportados: {', '.join(unknown)}. Validos: {valid}")

    REPORTS_DIR.mkdir(exist_ok=True)
    java = find_java()
    weka_jar = find_weka_jar()

    rows = []
    for algorithm in args.algorithms:
        print(f"Ejecutando {algorithm}...")
        rows.append(run_algorithm(java, weka_jar, args.arff, algorithm, args.class_index, args.folds))

    summary_path = REPORTS_DIR / "resumen_modelos.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Resumen: {summary_path}")


if __name__ == "__main__":
    main()
