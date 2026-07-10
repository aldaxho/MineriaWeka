from __future__ import annotations

import csv
import html
import mimetypes
import re
import sys
import traceback
import uuid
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
    read_pipe_txt,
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
    return "\n".join(DEFAULT_HEADERS)


def save_upload(upload: dict[str, object]) -> Path:
    INPUT_DIR.mkdir(exist_ok=True)
    filename = safe_filename(str(upload.get("filename", "datos.txt")))
    path = INPUT_DIR / f"dashboard_{uuid.uuid4().hex[:8]}_{filename}"
    path.write_bytes(upload.get("content", b""))
    return path


def build_outputs(input_path: Path, headers_text: str, target_text: str, relation: str) -> tuple[dict[str, object], pd.DataFrame, Path]:
    headers = parse_headers_text(headers_text) if headers_text.strip() else load_headers(None)
    target = normalize_header(target_text) if target_text.strip() else headers[-1]
    df = read_pipe_txt(input_path, headers)
    clean, report = clean_dataframe(df, target)

    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    clean.to_csv(OUTPUT_DIR / "datos_limpios.csv", index=False, encoding="utf-8")
    clean.to_excel(OUTPUT_DIR / "datos_limpios.xlsx", index=False, sheet_name="datos_limpios")
    arff_path = OUTPUT_DIR / "datos_limpios.arff"
    write_arff(clean, arff_path, relation or "estudiantes", target)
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
    input[type="file"], input[type="text"], textarea, select {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      font: inherit;
      background: #fff;
      color: var(--text);
    }}
    textarea {{ min-height: 220px; resize: vertical; }}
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
    return layout(
        f"""
<form action="/run" method="post" enctype="multipart/form-data" class="grid">
  {error_html}
  <section class="card span-6">
    <label for="datafile">Archivo TXT de datos</label>
    <input id="datafile" name="datafile" type="file" accept=".txt,.csv" required>
    <div class="hint">Debe venir separado por <code>|</code>. Si trae una barra final por fila, el sistema la corrige.</div>
  </section>
  <section class="card span-6">
    <label for="target">Variable objetivo</label>
    <input id="target" name="target" type="text" value="variable_objetivo">
    <div class="hint">Si lo dejas vacio, se usa la ultima columna de los encabezados.</div>
  </section>
  <section class="card span-8">
    <label for="headers">Encabezados</label>
    <textarea id="headers" name="headers">{esc(default_headers_text())}</textarea>
    <div class="hint">Puedes pegarlos aqui. Si tambien subes un TXT de encabezados, se usara ese archivo.</div>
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

    return layout(
        f"""
<div class="grid">
  <section class="card span-4"><div>Filas originales</div><div class="metric">{report['filas_originales']}</div></section>
  <section class="card span-4"><div>Filas limpias</div><div class="metric">{report['filas_limpias']}</div></section>
  <section class="card span-4"><div>Filas eliminadas</div><div class="metric">{report['filas_eliminadas_por_nulos']}</div></section>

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
            headers_text = str(fields.get("headers", ""))
            headers_upload = fields.get("headersfile")
            if isinstance(headers_upload, dict) and headers_upload.get("content"):
                headers_text = headers_upload["content"].decode("utf-8-sig", errors="replace")
            target = str(fields.get("target", ""))
            relation = str(fields.get("relation", "estudiantes"))
            algorithms = fields.get("algorithm", [])
            if isinstance(algorithms, str):
                algorithms = [algorithms]
            if not algorithms:
                algorithms = ["ZeroR", "J48", "RandomForest"]

            report, clean, arff_path = build_outputs(input_path, headers_text, target, relation)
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
