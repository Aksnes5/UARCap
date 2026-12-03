# Reproducible PowerShell build script for UARCap v2.1 (Windows TeX Live / TinyTeX)
param(
    [string]$TexBin = ""
)
$ErrorActionPreference = "Stop"
if ($TexBin -and (Test-Path $TexBin)) {
    $env:PATH = "$TexBin;" + $env:PATH
}
Push-Location $PSScriptRoot
try {
    & pdflatex -interaction=nonstopmode UARCap_Manuscript_v2.1.tex
    & bibtex UARCap_Manuscript_v2.1
    & pdflatex -interaction=nonstopmode UARCap_Manuscript_v2.1.tex
    & pdflatex -interaction=nonstopmode UARCap_Manuscript_v2.1.tex

    & pdflatex -interaction=nonstopmode Supplementary_Materials_v2.1.tex
    & pdflatex -interaction=nonstopmode Supplementary_Materials_v2.1.tex

    & pdflatex -interaction=nonstopmode FIGURE_DESIGN_OVERVIEW.tex
    & pdflatex -interaction=nonstopmode FIGURE_DESIGN_OVERVIEW.tex
    Write-Host "Built UARCap_Manuscript_v2.1.pdf, Supplementary_Materials_v2.1.pdf, and FIGURE_DESIGN_OVERVIEW.pdf"
} finally {
    Pop-Location
}
