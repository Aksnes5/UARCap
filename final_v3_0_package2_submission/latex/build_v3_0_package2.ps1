param(
    [string]$TexBin = "D:\Antigravity\UARCap_V2_1_Publication\tools\TinyTeX\bin\windows",
    [switch]$SkipFigures,
    [switch]$SkipCompanions
)

$ErrorActionPreference = "Stop"
$LatexDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir  = Split-Path -Parent $LatexDir

if (Test-Path $TexBin) {
    $env:PATH = "$TexBin;$env:PATH"
}

if (-not $SkipFigures) {
    Write-Host "[1/4] Generating v3.0 vector figures..."
    python (Join-Path $RootDir "scripts\generate_v3_0_figures.py") --root $RootDir
    if ($LASTEXITCODE -ne 0) { throw "generate_v3_0_figures.py failed" }
}

Push-Location $LatexDir
try {
    Write-Host "[2/4] Compiling Main Manuscript (UARCap_Manuscript_v3.0_Package2.tex)..."
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v3.0_Package2.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Main" }
    bibtex UARCap_Manuscript_v3.0_Package2 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed on Main" }
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v3.0_Package2.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Main" }
    pdflatex -interaction=nonstopmode -halt-on-error UARCap_Manuscript_v3.0_Package2.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed on Main" }
    Copy-Item -Force "UARCap_Manuscript_v3.0_Package2.pdf" (Join-Path $RootDir "UARCap_Manuscript_v3.0_Package2_Publication.pdf")

    Write-Host "[3/4] Compiling Supplementary Materials..."
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v3.0_Package2.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Supp" }
    pdflatex -interaction=nonstopmode -halt-on-error Supplementary_Materials_v3.0_Package2.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Supp" }
    Copy-Item -Force "Supplementary_Materials_v3.0_Package2.pdf" (Join-Path $RootDir "Supplementary_Materials_v3.0_Package2.pdf")

    Write-Host "[4/4] Compiling Figure Design Overview..."
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v3.0_Package2.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed on Overview" }
    pdflatex -interaction=nonstopmode -halt-on-error FIGURE_DESIGN_OVERVIEW_v3.0_Package2.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed on Overview" }
    Copy-Item -Force "FIGURE_DESIGN_OVERVIEW_v3.0_Package2.pdf" (Join-Path $RootDir "FIGURE_DESIGN_OVERVIEW_v3.0_Package2.pdf")

    Write-Host "ALL THREE v3.0 PDFs COMPILED SUCCESSFULLY."
} finally {
    Pop-Location
}
