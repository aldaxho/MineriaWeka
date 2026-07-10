$ErrorActionPreference = "Stop"

$Python = "C:\Users\aldo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

& $Python ".\src\pipeline.py" --input ".\input\datosengeneral.txt"
& $Python ".\src\run_weka.py" --arff ".\output\datos_limpios.arff"

Write-Host ""
Write-Host "Listo. Revisa output\ y reports\."

