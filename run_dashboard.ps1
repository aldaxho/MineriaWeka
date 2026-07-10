$ErrorActionPreference = "Stop"

$Python = "C:\Users\aldo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

& $Python ".\dashboard.py"

