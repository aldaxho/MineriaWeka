from __future__ import annotations

import csv
import html
import json
import mimetypes
import re
import sys
import traceback
import uuid
from datetime import date
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from urllib.parse import unquote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import DEFAULT_HEADERS, WEKA_ALGORITHMS
from pipeline import (
    clean_dataframe,
    load_headers,
    normalize_header,
    parse_headers_text,
    write_arff,
    write_reports,
)
from run_weka import find_java, find_weka_jar, run_algorithm


ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
REPORTS_DIR = ROOT / "reports"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def read_multipart(handler: BaseHTTPRequestHandler) -> dict[str, object]:
    length = int(handler.headers.get("Content-Length", "0"))
    body = handler.rfile.read(length)
    content_type = handler.headers.get("Content-Type", "")
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    )

    fields: dict[str, object] = {}
    for part in message.iter_parts():
        params = dict(part.get_params(header="content-disposition", failobj=[]))
        name = params.get("name")
        if not name:
            continue
        filename = params.get("filename")
        payload = part.get_payload(decode=True) or b""
        if filename:
            value: object = {"filename": filename, "content": payload}
        else:
            charset = part.get_content_charset() or "utf-8"
            value = payload.decode(charset, errors="replace")

        if name in fields:
            current = fields[name]
            if isinstance(current, list):
                current.append(value)
            else:
                fields[name] = [current, value]
        else:
            fields[name] = value
    return fields


def safe_filename(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return clean or "datos.txt"


def default_headers_text() -> str:
    return ""


def save_upload(upload: dict[str, object]) -> Path:
    INPUT_DIR.mkdir(exist_ok=True)
    filename = safe_filename(str(upload.get("filename", "datos.txt")))
    path = INPUT_DIR / f"dashboard_{uuid.uuid4().hex[:8]}_{filename}"
    path.write_bytes(upload.get("content", b""))
    return path


def detect_delimiter(sample: str) -> str:
    """Detecta los separadores tabulares habituales con soporte para comillas CSV."""
    try:
        return csv.Sniffer().sniff(sample, delimiters="|\t,;").delimiter
    except csv.Error:
        counts = {delimiter: sample.count(delimiter) for delimiter in ("|", "\t", ",", ";")}
        return max(counts, key=counts.get)


def detect_headers_from_txt(input_path: Path) -> list[str]:
    """Lee la primera linea del TXT. Solo considera que son encabezados si
    TODAS las celdas contienen texto alfabetico (ninguna es un numero puro)."""
    with input_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        first_line = fh.readline().strip()
    if not first_line:
        return []
    delimiter = detect_delimiter(first_line)
    parts = [part.strip() for part in first_line.split(delimiter) if part.strip()]
    if not parts:
        return []
    all_are_text = all(bool(re.search(r"[A-Za-z]", p)) for p in parts)
    if not all_are_text:
        return []
    from pipeline import unique_headers
    return unique_headers(parts)


def read_dashboard_txt(input_path: Path, headers: list[str]) -> pd.DataFrame:
    """Lee TXT separado por barra o tabulacion y omite su fila de encabezados."""
    rows: list[list[str]] = []
    bad_width_rows: list[tuple[int, int]] = []
    expected = len(headers)
    with input_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        sample = fh.read(16384)
        delimiter = detect_delimiter(sample)
        fh.seek(0)
        reader = csv.reader(fh, delimiter=delimiter)
        for line_number, row in enumerate(reader, start=1):
            if row and row[-1] == "":
                row = row[:-1]
            if not row:
                continue
            normalized_row = [normalize_header(value) for value in row]
            is_regular_header = line_number == 1 and len(row) == expected and normalized_row == headers
            is_joined_header = line_number == 1 and len(row) == 1 and bool(re.search(r"[A-Za-z]", row[0]))
            is_text_header = (
                line_number == 1
                and len(row) == expected
                and all(bool(re.search(r"[A-Za-z]", value)) for value in row)
            )
            if is_regular_header or is_joined_header or is_text_header:
                continue
            if len(row) != expected:
                bad_width_rows.append((line_number, len(row)))
                continue
            rows.append(row)
    if bad_width_rows:
        preview = ", ".join(f"linea {line}: {width} campos" for line, width in bad_width_rows[:10])
        raise ValueError(f"Hay filas con cantidad de columnas distinta a {expected}. Ejemplos: {preview}")
    return pd.DataFrame(rows, columns=headers)


def build_outputs(
    input_path: Path,
    original_headers_text: str,
    selected_headers_text: str,
    target_text: str,
    relation: str,
    date_transform: str = "",
) -> tuple[dict[str, object], pd.DataFrame, Path]:
    headers = None
    if original_headers_text.strip():
        headers = parse_headers_text(original_headers_text)
    else:
        headers = detect_headers_from_txt(input_path)
    if not headers:
        raise ValueError(
            "No se detectaron encabezados automaticamente. "
            "Pega los encabezados en el campo de texto o sube un archivo TXT "
            "con los encabezados (uno por linea) en 'TXT de encabezados opcional'."
        )
    selected_headers = parse_headers_text(selected_headers_text) if selected_headers_text.strip() else headers.copy()
    unknown = [name for name in selected_headers if name not in headers]
    if unknown:
        raise ValueError(f"Hay atributos seleccionados que no existen en el TXT: {', '.join(unknown)}")
    target = normalize_header(target_text) if target_text.strip() else selected_headers[-1]
    if target not in selected_headers:
        raise ValueError(
            f"No puedes eliminar la variable objetivo '{target}', porque Weka la necesita."
        )
    df = read_dashboard_txt(input_path, headers)
    df = df[selected_headers]
    clean, report = clean_dataframe(df, target)
    if date_transform == "edad" and "fecha_nacimiento" in clean.columns:
        dates = pd.to_datetime(clean["fecha_nacimiento"], format="%d/%m/%Y", errors="coerce")
        if dates.isna().any():
            raise ValueError("No se pudo calcular la edad porque hay fechas de nacimiento invalidas.")
        today = pd.Timestamp(date.today())
        ages = today.year - dates.dt.year
        birthday_pending = (dates.dt.month > today.month) | (
            (dates.dt.month == today.month) & (dates.dt.day > today.day)
        )
        ages = ages - birthday_pending.astype(int)
        if (ages < 0).any():
            raise ValueError("No se pudo calcular la edad porque hay fechas de nacimiento futuras.")
        insert_at = clean.columns.get_loc("fecha_nacimiento")
        clean = clean.drop(columns=["fecha_nacimiento"])
        clean.insert(insert_at, "edad", ages.astype(int))

    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    clean.to_csv(OUTPUT_DIR / "datos_limpios.csv", index=False, encoding="utf-8")
    clean.to_excel(OUTPUT_DIR / "datos_limpios.xlsx", index=False, sheet_name="datos_limpios")
    arff_path = OUTPUT_DIR / "datos_limpios.arff"
    write_arff(clean, arff_path, relation or "estudiantes", target, transform_birth_date=False)
    write_reports(report, target)

    pd.DataFrame(
        {
            "columna": clean.columns,
            "tipo_pandas": [str(clean[col].dtype) for col in clean.columns],
            "valores_unicos": [int(clean[col].nunique()) for col in clean.columns],
        }
    ).to_csv(REPORTS_DIR / "reporte_columnas.csv", index=False, encoding="utf-8")
    return report, clean, arff_path


def run_selected_weka(arff_path: Path, algorithms: list[str]) -> list[dict[str, str]]:
    java = find_java()
    weka_jar = find_weka_jar()
    rows = []
    for algorithm in algorithms:
        rows.append(run_algorithm(java, weka_jar, arff_path, algorithm, "last", 10))

    with (REPORTS_DIR / "resumen_modelos.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def layout(content: str) -> bytes:
    page = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dashboard Weka</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f7f8fb;
      --panel: #ffffff;
      --text: #20242c;
      --muted: #667085;
      --line: #d7dce5;
      --accent: #145c9e;
      --accent-2: #0f766e;
      --danger: #b42318;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Segoe UI, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header {{
      padding: 18px 28px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }}
    h1 {{ margin: 0; font-size: 22px; font-weight: 600; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 16px; }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }}
    .span-4 {{ grid-column: span 4; }}
    .span-6 {{ grid-column: span 6; }}
    .span-8 {{ grid-column: span 8; }}
    .span-12 {{ grid-column: span 12; }}
    label {{ display: block; font-weight: 600; margin-bottom: 6px; }}
    input[type="file"], input[type="text"], select {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      font: inherit;
      background: #fff;
      color: var(--text);
    }}
    .hint {{ color: var(--muted); font-size: 13px; margin-top: 6px; }}
    .btn {{
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: #fff;
      font-weight: 600;
      padding: 11px 16px;
      cursor: pointer;
    }}
    .btn-sm {{
      border: 0;
      border-radius: 4px;
      background: transparent;
      color: var(--danger);
      font-size: 16px;
      cursor: pointer;
      padding: 2px 6px;
      line-height: 1;
    }}
    .btn-sm:hover {{
      background: #fee2e2;
    }}
    .checks {{ display: flex; gap: 14px; flex-wrap: wrap; }}
    .checks label {{ font-weight: 400; display: flex; align-items: center; gap: 6px; margin: 0; }}
    .metric {{ font-size: 28px; font-weight: 600; margin-top: 4px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .bar {{ height: 12px; background: #e5e7eb; border-radius: 20px; overflow: hidden; }}
    .bar span {{ display: block; height: 100%; background: var(--accent-2); }}
    .links {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    .links a {{ color: var(--accent); font-weight: 600; }}
    .error {{ border-color: #fecdca; background: #fff4f2; color: var(--danger); }}
    #headers-list {{ list-style: none; padding: 0; margin: 0; max-height: 400px; overflow-y: auto; border: 1px solid var(--line); border-radius: 6px; }}
    #headers-list li {{ display: flex; align-items: center; justify-content: space-between; padding: 6px 10px; border-bottom: 1px solid var(--line); font-size: 14px; }}
    #headers-list li:last-child {{ border-bottom: 0; }}
    #headers-list li .h-name {{ flex: 1; word-break: break-all; }}
    #headers-list li .h-transform {{ width: auto; min-width: 110px; margin-left: 10px; padding: 5px 8px; }}
    #headers-list li .h-del {{ flex-shrink: 0; margin-left: 8px; }}
    #headers-count {{ font-size: 13px; color: var(--muted); margin-top: 4px; }}
    @media (max-width: 820px) {{
      .span-4, .span-6, .span-8 {{ grid-column: span 12; }}
      main {{ padding: 16px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Dashboard de limpieza y Weka</h1>
    <span>TXT -> Excel, CSV, ARFF y modelos</span>
  </header>
  <main>{content}</main>
</body>
</html>"""
    return page.encode("utf-8")


def form_page(error: str = "") -> bytes:
    algorithms = "".join(
        f'<label><input type="checkbox" name="algorithm" value="{esc(name)}" {"checked" if name in {"ZeroR", "J48", "RandomForest"} else ""}> {esc(name)}</label>'
        for name in WEKA_ALGORITHMS
    )
    error_html = f'<section class="card span-12 error"><strong>Error:</strong> {esc(error)}</section>' if error else ""
    default_headers_json = json.dumps(DEFAULT_HEADERS, ensure_ascii=False)
    return layout(
        f"""
<form action="/run" method="post" enctype="multipart/form-data" class="grid" autocomplete="off">
  <script>
var originalHeaders = [];
var currentHeaders = [];
var dateTransform = '';

function renderHeaders() {{
  var list = document.getElementById('headers-list');
  var selectedInput = document.getElementById('headers-input');
  var originalInput = document.getElementById('original-headers-input');
  var transformInput = document.getElementById('date-transform-input');
  var count = document.getElementById('headers-count');
  list.innerHTML = '';
  currentHeaders.forEach(function(h, idx) {{
    var li = document.createElement('li');
    var name = document.createElement('span');
    name.className = 'h-name';
    name.textContent = h;
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'btn-sm';
    button.textContent = String.fromCodePoint(0x1F5D1);
    button.title = 'Eliminar atributo';
    button.addEventListener('click', function() {{ removeHeader(idx); }});
    li.appendChild(name);
    if (h === 'fecha_nacimiento') {{
      var selector = document.createElement('select');
      selector.className = 'h-transform';
      selector.innerHTML = '<option value="">Sin transformar</option><option value="edad">Edad</option>';
      selector.value = dateTransform;
      selector.title = 'Transformar fecha de nacimiento';
      selector.addEventListener('change', function() {{
        dateTransform = selector.value;
        transformInput.value = dateTransform;
      }});
      li.appendChild(selector);
    }}
    li.appendChild(button);
    list.appendChild(li);
  }});
  originalInput.value = originalHeaders.join(String.fromCharCode(10));
  selectedInput.value = currentHeaders.join(String.fromCharCode(10));
  transformInput.value = dateTransform;
  count.textContent = currentHeaders.length + ' atributo(s)';
}}

function removeHeader(idx) {{
  var target = document.getElementById('target').value.trim().toLowerCase();
  if (currentHeaders[idx].toLowerCase() === target) {{
    alert('No puedes eliminar la variable objetivo porque Weka la necesita.');
    return;
  }}
  if (currentHeaders[idx] === 'fecha_nacimiento') {{
    dateTransform = '';
  }}
  currentHeaders.splice(idx, 1);
  renderHeaders();
}}

document.addEventListener('DOMContentLoaded', function() {{
  renderHeaders();

  document.getElementById('datafile').addEventListener('change', function(ev) {{
    var file = ev.target.files[0];
    if (!file) return;
    var reader = new FileReader();
    reader.onload = function(e) {{
      var text = e.target.result;
      var firstLine = text.split('\\n')[0].trim();
      if (!firstLine) return;
      var delimiters = ['|', '\t', ',', ';'];
      var delimiter = delimiters.reduce(function(best, candidate) {{
        return firstLine.split(candidate).length > firstLine.split(best).length ? candidate : best;
      }}, delimiters[0]);
      var parts = firstLine.split(delimiter).map(function(s) {{ return s.trim(); }}).filter(function(s) {{ return s.length > 0; }});
      if (!parts.length) return;
      if (parts.length === 1 || parts.length === {len(DEFAULT_HEADERS)}) {{
        parts = {default_headers_json};
      }}
      // Solo considerar encabezados si TODAS las celdas contienen letras
      var allText = parts.every(function(p) {{ return /[A-Za-z]/.test(p); }});
      if (!allText) {{
        currentHeaders = [];
        renderHeaders();
        return;
      }}
      // Normalizar: snake_case, sin acentos, minusculas, unicos
      var seen = {{}};
      originalHeaders = parts.map(function(p) {{
        var n = p.normalize('NFD').replace(/[\\u0300-\\u036f]/g, '').replace(/[^A-Za-z0-9]+/g, '_').replace(/^_|_$/g, '').toLowerCase() || 'columna';
        var count = seen[n] || 0;
        seen[n] = count + 1;
        return count === 0 ? n : n + '_' + (count + 1);
      }});
      dateTransform = '';
      currentHeaders = originalHeaders.slice();
      renderHeaders();
    }};
    reader.readAsText(file.slice(0, 16384), 'utf-8');
  }});
}});
</script>
  {error_html}
  <section class="card span-6">
    <label for="datafile">Archivo TXT de datos</label>
    <input id="datafile" name="datafile" type="file" accept=".txt,.csv" required>
    <div class="hint">Detecta automaticamente separadores <code>|</code>, tabulaciones, comas o punto y coma.</div>
  </section>
  <section class="card span-6">
    <label for="target">Variable objetivo</label>
    <input id="target" name="target" type="text" value="variable_objetivo">
    <div class="hint">Si lo dejas vacio, se usa la ultima columna de los encabezados.</div>
  </section>
  <section class="card span-8">
    <label>Atributos (encabezados) <span id="headers-count">0 atributo(s)</span></label>
    <ul id="headers-list"></ul>
    <input id="original-headers-input" name="original_headers" type="hidden" value="">
    <input id="headers-input" name="headers" type="hidden" value="">
    <input id="date-transform-input" name="date_transform" type="hidden" value="">
    <div class="hint">Los atributos se detectan al seleccionar el TXT. Haz clic en <strong>&times;</strong> para eliminar un atributo. Los eliminados no apareceran en los archivos de salida (CSV, Excel, ARFF).</div>
  </section>
  <section class="card span-4">
    <label for="relation">Nombre del conjunto</label>
    <input id="relation" name="relation" type="text" value="estudiantes">
    <div style="height: 14px"></div>
    <label for="headersfile">TXT de encabezados opcional</label>
    <input id="headersfile" name="headersfile" type="file" accept=".txt">
    <div style="height: 14px"></div>
    <label>Algoritmos</label>
    <div class="checks">{algorithms}</div>
    <div style="height: 18px"></div>
    <button class="btn" type="submit">Procesar y ejecutar Weka</button>
  </section>
</form>
"""
    )


def result_page(report: dict[str, object], clean: pd.DataFrame, models: list[dict[str, str]]) -> bytes:
    dist = report["distribucion_objetivo"]
    nulls = report["nulos_por_columna"]
    max_dist = max([int(value) for value in dist.values] or [1])
    max_nulls = max([int(value) for value in nulls.values] or [1])

    dist_rows = "".join(
        f"<tr><td>{esc(label)}</td><td>{int(count)}</td><td><div class='bar'><span style='width:{(int(count) / max_dist) * 100:.1f}%'></span></div></td></tr>"
        for label, count in dist.items()
    )
    null_rows = "".join(
        f"<tr><td>{esc(col)}</td><td>{int(count)}</td><td><div class='bar'><span style='width:{(int(count) / max_nulls) * 100 if max_nulls else 0:.1f}%'></span></div></td></tr>"
        for col, count in nulls.head(12).items()
    )
    model_rows = "".join(
        f"<tr><td>{esc(row['algoritmo'])}</td><td>{esc(row.get('validacion', '10-fold cross-validation'))}</td><td>{esc(row['correctamente_clasificadas_pct'])}%</td><td>{esc(row['incorrectamente_clasificadas_pct'])}%</td></tr>"
        for row in models
    )
    preview_rows = "".join(
        "<tr>" + "".join(f"<td>{esc(value)}</td>" for value in row) + "</tr>"
        for row in clean.head(8).astype(str).values.tolist()
    )
    preview_head = "".join(f"<th>{esc(col)}</th>" for col in clean.columns[:8])
    preview_rows_limited = "".join(
        "<tr>" + "".join(f"<td>{esc(value)}</td>" for value in row[:8]) + "</tr>"
        for row in clean.head(8).astype(str).values.tolist()
    )
    removed_nulls = int(report["filas_eliminadas_por_nulos"])
    removed_duplicates = int(report.get("filas_eliminadas_por_duplicados", 0))
    removed_total = removed_nulls + removed_duplicates

    return layout(
        f"""
<div class="grid">
  <section class="card span-4"><div>Filas originales</div><div class="metric">{report['filas_originales']}</div></section>
  <section class="card span-4"><div>Filas limpias</div><div class="metric">{report['filas_limpias']}</div></section>
  <section class="card span-4"><div>Filas eliminadas</div><div class="metric">{removed_total}</div><div class="hint">{removed_nulls} por nulos y {removed_duplicates} duplicadas</div></section>

  <section class="card span-12">
    <div class="links">
      <a href="/file/output/datos_limpios.xlsx">Excel limpio</a>
      <a href="/file/output/datos_limpios.csv">CSV limpio</a>
      <a href="/file/output/datos_limpios.arff">ARFF para Weka</a>
      <a href="/file/reports/reporte_limpieza.txt">Reporte limpieza</a>
      <a href="/file/reports/resumen_modelos.csv">Resumen modelos</a>
      <a href="/">Nuevo procesamiento</a>
    </div>
  </section>

  <section class="card span-6">
    <h2>Variable objetivo</h2>
    <div class="table-wrap"><table><thead><tr><th>Clase</th><th>Filas</th><th>Distribucion</th></tr></thead><tbody>{dist_rows}</tbody></table></div>
  </section>
  <section class="card span-6">
    <h2>Nulos detectados</h2>
    <div class="table-wrap"><table><thead><tr><th>Columna</th><th>Nulos</th><th>Impacto</th></tr></thead><tbody>{null_rows}</tbody></table></div>
  </section>

  <section class="card span-12">
    <h2>Resultados Weka</h2>
    <div class="table-wrap"><table><thead><tr><th>Algoritmo</th><th>Validacion</th><th>Correctas</th><th>Incorrectas</th></tr></thead><tbody>{model_rows}</tbody></table></div>
  </section>

  <section class="card span-12">
    <h2>Vista previa limpia</h2>
    <div class="table-wrap"><table><thead><tr>{preview_head}</tr></thead><tbody>{preview_rows_limited}</tbody></table></div>
  </section>
</div>
"""
    )


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            self.respond(200, form_page())
            return
        if self.path.startswith("/file/"):
            self.serve_file()
            return
        self.respond(404, layout("<section class='card'>Pagina no encontrada.</section>"))

    def do_POST(self) -> None:
        if self.path != "/run":
            self.respond(404, layout("<section class='card'>Pagina no encontrada.</section>"))
            return
        try:
            fields = read_multipart(self)
            upload = fields.get("datafile")
            if not isinstance(upload, dict) or not upload.get("content"):
                raise ValueError("Debes seleccionar un archivo TXT.")
            input_path = save_upload(upload)
            original_headers_text = str(fields.get("original_headers", ""))
            selected_headers_text = str(fields.get("headers", ""))
            headers_upload = fields.get("headersfile")
            if isinstance(headers_upload, dict) and headers_upload.get("content"):
                original_headers_text = headers_upload["content"].decode("utf-8-sig", errors="replace")
                if not selected_headers_text.strip():
                    selected_headers_text = original_headers_text
            target = str(fields.get("target", ""))
            relation = str(fields.get("relation", "estudiantes"))
            date_transform = str(fields.get("date_transform", ""))
            if date_transform not in {"", "edad"}:
                raise ValueError("Transformacion de fecha no valida.")
            algorithms = fields.get("algorithm", [])
            if isinstance(algorithms, str):
                algorithms = [algorithms]
            if not algorithms:
                algorithms = ["ZeroR", "J48", "RandomForest"]

            report, clean, arff_path = build_outputs(
                input_path,
                original_headers_text,
                selected_headers_text,
                target,
                relation,
                date_transform,
            )
            models = run_selected_weka(arff_path, list(algorithms))
            self.respond(200, result_page(report, clean, models))
        except Exception as exc:
            traceback.print_exc()
            self.respond(200, form_page(str(exc)))

    def serve_file(self) -> None:
        rel = unquote(self.path[len("/file/") :])
        path = (ROOT / rel).resolve()
        allowed = [OUTPUT_DIR.resolve(), REPORTS_DIR.resolve()]
        if not any(path == base or base in path.parents for base in allowed) or not path.exists():
            self.respond(404, layout("<section class='card'>Archivo no encontrado.</section>"))
            return
        data = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def respond(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), DashboardHandler)
    print("Dashboard disponible en http://127.0.0.1:8765")
    server.serve_forever()


if __name__ == "__main__":
    main()
